"""用户输入请求管理器（第二期方案 3.2、3.3、3.10）。

ask_user 与 start_session(initiation="offer") 共用：
- 未决请求（waiting / deferred）持久化在会话文件的 pending_input 字段
- 重启时 waiting 一律降级为 deferred
- 等待超时、调用方断开或本轮结束不判失败，转为 deferred 留言等待后续送达
- 答案已交给等待方但工具协程被取消无法返回时，自动回退为留言投递，确保不丢答案
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import time
from typing import Any, Literal
import uuid

import src.config as config
from src.core.tool_envelope import tool_failure_content

logger = logging.getLogger(__name__)

DEFERRED_TOOL_MESSAGE = (
    "用户暂时没有回答，问题已保留，回答会作为下一条消息到达。结束本轮，不要替用户做决定。"
)
PENDING_STATUSES = frozenset({"waiting", "deferred"})
CLOSED_STATUSES = frozenset({"answered", "skipped", "cancelled", "superseded"})
WAIT_POLL_INTERVAL = 0.1
DEFAULT_CLI_BRIDGE_TIMEOUT_SECONDS = 60
CLI_BRIDGE_TIMEOUT_MARGIN_SECONDS = 10
_MAX_CLOSED_HISTORY = 2000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class UserInputError(Exception):
    """回答接口与请求校验错误，映射为明确的 HTTP 状态码与错误码。"""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def parse_pending_input(raw: Any) -> dict[str, Any] | None:
    """规范化并校验持久化的 pending_input 字段；非法或已关闭返回 None。"""
    if not isinstance(raw, dict):
        return None
    request_id = raw.get("request_id")
    kind = raw.get("kind")
    status = raw.get("status")
    if (
        not isinstance(request_id, str)
        or not request_id
        or kind not in {"question", "offer"}
        or status not in PENDING_STATUSES
    ):
        return None
    created_at = raw.get("created_at")
    base: dict[str, Any] = {
        "request_id": request_id,
        "kind": kind,
        "status": status,
        "created_at": created_at if isinstance(created_at, str) else "",
    }
    if kind == "question":
        question = raw.get("question")
        raw_options = raw.get("options")
        if not isinstance(question, str) or not isinstance(raw_options, list):
            return None
        options: list[dict[str, str]] = []
        for opt in raw_options:
            if not isinstance(opt, dict):
                continue
            label = opt.get("label")
            if not isinstance(label, str) or not label.strip():
                continue
            desc = opt.get("description")
            options.append({
                "label": label,
                "description": desc if isinstance(desc, str) else "",
            })
        base["question"] = question
        base["options"] = options
        base["multi_select"] = bool(raw.get("multi_select", False))
        return base

    title = raw.get("title")
    if not isinstance(title, str):
        return None
    agent_type = raw.get("agent_type")
    workspace = raw.get("workspace")
    base["title"] = title
    base["agent_type"] = agent_type if isinstance(agent_type, str) and agent_type else None
    base["workspace"] = workspace if workspace in {"shared", "worktree"} else "shared"
    return base


def has_pending_input(source: Any) -> bool:
    """判断会话对象或字典是否存在未决的用户输入请求。"""
    raw = source.get("pending_input") if isinstance(source, dict) else getattr(source, "pending_input", None)
    return parse_pending_input(raw) is not None


def is_awaiting_input(source: Any) -> bool:
    """判断会话是否处于派生状态 awaiting_input（未决请求或 awaiting_reply 为真）。"""
    if isinstance(source, dict):
        awaiting_reply = source.get("awaiting_reply") is True
    else:
        awaiting_reply = getattr(source, "awaiting_reply", False) is True
    return has_pending_input(source) or awaiting_reply


def derived_session_status(session: Any) -> tuple[str, str | None]:
    """计算会话列表/事件推送的派生状态；不写入 session.status。"""
    if is_awaiting_input(session):
        return "awaiting_input", "等待回答"
    return str(getattr(session, "status", "running") or "running"), None


def pending_input_question_text(pending: dict[str, Any]) -> str:
    """返回用于留言前缀和通知展示的问题文本。"""
    if pending.get("kind") == "offer":
        return str(pending.get("title") or "")
    return str(pending.get("question") or "")


def format_human_reply_prefix(pending: dict[str, Any], content: str) -> str:
    """为 deferred 状态下的人工消息添加回答前缀。"""
    question = pending_input_question_text(pending)
    return f"[回答「{question}」] {content}"


def format_deferred_answer_message(pending: dict[str, Any], answer: dict[str, Any]) -> str:
    """将卡片作答的规范化答案拼成留言投递消息。"""
    kind = pending.get("kind")
    if kind == "question":
        selected = answer.get("selected") or []
        text = str(answer.get("text") or "").strip()
        parts: list[str] = []
        if selected:
            parts.append("、".join(str(item) for item in selected))
        if text:
            parts.append(text)
        body = "；".join(parts)
    else:
        choice = answer.get("choice")
        if choice == "new":
            body = "新会话"
        elif choice == "here":
            body = "这里做"
        else:
            body = str(answer.get("text") or "").strip()
    return format_human_reply_prefix(pending, body)


def validate_and_normalize_answer(
    pending: dict[str, Any],
    payload: Any,
) -> tuple[Literal["answered", "skipped"], dict[str, Any] | None]:
    """校验回答接口请求体并转为规范化答案；不合法抛出 UserInputError(422)。"""
    if not isinstance(payload, dict):
        raise UserInputError(422, "invalid_answer", "请求体必须是对象")

    if "skip" in payload and payload["skip"] is not None:
        if not isinstance(payload["skip"], bool):
            raise UserInputError(422, "invalid_answer", "skip 必须是布尔值")
        if payload["skip"] is True:
            return "skipped", None

    kind = pending.get("kind")
    if kind == "question":
        options = pending.get("options") or []
        multi_select = bool(pending.get("multi_select", False))
        raw_selected = payload.get("selected", [])
        if raw_selected is None:
            raw_selected = []
        if not isinstance(raw_selected, list):
            raise UserInputError(422, "invalid_answer", "selected 必须是选项下标列表")
        indices: list[int] = []
        seen: set[int] = set()
        for item in raw_selected:
            if not isinstance(item, int) or isinstance(item, bool):
                raise UserInputError(422, "invalid_answer", "selected 下标必须是整数")
            if item < 0 or item >= len(options):
                raise UserInputError(422, "invalid_answer", f"选项下标越界: {item}")
            if item not in seen:
                seen.add(item)
                indices.append(item)
        if not multi_select and len(indices) > 1:
            raise UserInputError(422, "invalid_answer", "单选问题最多选择一个选项")

        raw_text = payload.get("text", "")
        if raw_text is None:
            raw_text = ""
        if not isinstance(raw_text, str):
            raise UserInputError(422, "invalid_answer", "text 必须是字符串")
        text = raw_text.strip()
        if not indices and not text:
            raise UserInputError(422, "invalid_answer", "selected 和 text 至少提供一项")
        labels = [str(options[idx]["label"]) for idx in indices]
        return "answered", {"selected": labels, "text": text}

    if kind == "offer":
        choice = payload.get("choice")
        raw_text = payload.get("text")
        if choice is not None:
            if choice not in {"new", "here"}:
                raise UserInputError(422, "invalid_answer", "choice 必须是 'new' 或 'here'")
            if raw_text is not None:
                if not isinstance(raw_text, str) or raw_text.strip():
                    raise UserInputError(422, "invalid_answer", "choice 与非空 text 不能同时提交")
            return "answered", {"choice": choice}
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise UserInputError(422, "invalid_answer", "offer 必须提供 choice 或非空 text")
        return "answered", {"text": raw_text.strip()}

    raise UserInputError(422, "invalid_answer", f"不支持的请求类型: {kind!r}")


def _is_session_aborted(session: Any) -> bool:
    """DF 中止判定：原生和 CLI 会话都检查 _abort_requested 与 termination_requested。"""
    return bool(
        getattr(session, "_abort_requested", False)
        or getattr(session, "termination_requested", False)
    )


def _is_turn_ended(session: Any) -> bool:
    """判断本轮是否已结束（invocation_active 为假）。"""
    if hasattr(session, "invocation_active"):
        return not bool(session.invocation_active)
    return False


def resolve_wait_timeout(session: Any, session_manager: Any = None) -> float:
    """按运行时声明计算等待上限（原生 600s；CLI 取 min(600, 声明值 - 10)，无声明按 60s 算）。"""
    max_wait = max(0.0, float(config.USER_INPUT_WAIT_SECONDS))
    runtime_kind = getattr(session, "runtime_kind", "native")
    if runtime_kind == "native":
        return max_wait

    registry = getattr(getattr(session, "_delegate_host", None), "_runtime_registry", None)
    if registry is None:
        manager = session_manager or getattr(session, "_checkpoint_manager", None)
        if manager is not None:
            from src.session_runtime.availability import registry_for_manager

            registry = registry_for_manager(manager)
    declared: int | None = None
    if registry is not None:
        entry = registry.get(runtime_kind)
        if entry is not None:
            raw = getattr(entry.declaration, "bridge_tool_timeout_seconds", None)
            if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
                declared = raw
    bridge_timeout = declared if declared is not None else DEFAULT_CLI_BRIDGE_TIMEOUT_SECONDS
    cli_limit = max(0.0, float(bridge_timeout - CLI_BRIDGE_TIMEOUT_MARGIN_SECONDS))
    return min(max_wait, cli_limit)


@dataclass
class UserInputRequest:
    """内存中的等待请求句柄。"""

    request_id: str
    session_id: str
    kind: Literal["question", "offer"]
    status: str = "waiting"
    created_at: str = ""
    question: str = ""
    options: list[dict[str, str]] = field(default_factory=list)
    multi_select: bool = False
    title: str = ""
    agent_type: str | None = None
    workspace: str = "shared"
    call_id: str = ""
    _event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _answer: dict[str, Any] | None = field(default=None, repr=False)
    _deferred_delivery_done: bool = field(default=False, repr=False)

    def to_pending_dict(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "request_id": self.request_id,
            "kind": self.kind,
            "status": self.status,
            "created_at": self.created_at,
        }
        if self.kind == "question":
            base["question"] = self.question
            base["options"] = [
                {"label": opt["label"], "description": opt.get("description", "")}
                for opt in self.options
            ]
            base["multi_select"] = bool(self.multi_select)
        else:
            base["title"] = self.title
            base["agent_type"] = self.agent_type
            base["workspace"] = self.workspace
        return base

    def question_display_text(self) -> str:
        return self.title if self.kind == "offer" else self.question


class UserInputManager:
    """管理用户输入请求（ask_user / offer）的创建、等待、持久化、作答与留言投递。"""

    def __init__(self, session_manager: Any = None) -> None:
        self._session_manager = session_manager
        self._waiting_by_session: dict[str, UserInputRequest] = {}
        self._active_requests: dict[str, UserInputRequest] = {}
        self._closed_requests: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._recently_answered_by_call_id: dict[str, tuple[Any, UserInputRequest]] = {}
        self._background_tasks: set[asyncio.Task] = set()

    def bind_session_manager(self, session_manager: Any) -> None:
        self._session_manager = session_manager

    def _record_closed(self, session_id: str, request_id: str, status: str) -> None:
        key = (session_id, request_id)
        self._closed_requests[key] = status
        self._closed_requests.move_to_end(key)
        while len(self._closed_requests) > _MAX_CLOSED_HISTORY:
            self._closed_requests.popitem(last=False)

    def normalize_session_on_load(self, session: Any) -> bool:
        """重启或冷加载会话时，将 waiting 状态的未决请求降级为 deferred。"""
        pending = parse_pending_input(getattr(session, "pending_input", None))
        if pending is None:
            if getattr(session, "pending_input", None) is not None:
                session.pending_input = None
            return False
        if pending["status"] == "waiting" and pending["request_id"] not in self._active_requests:
            pending["status"] = "deferred"
            session.pending_input = pending
            if hasattr(session, "_save_dirty"):
                session._save_dirty = True
            return True
        session.pending_input = pending
        return False

    async def request_and_wait(
        self,
        session: Any,
        *,
        kind: Literal["question", "offer"],
        question: str = "",
        options: list[dict[str, str]] | None = None,
        multi_select: bool = False,
        title: str = "",
        agent_type: str | None = None,
        workspace: str = "shared",
        call_id: str = "",
        timeout: float | None = None,
    ) -> str:
        """创建用户输入请求并等待回答，返回工具结果 JSON 字符串。"""
        session_id = str(session.session_id)
        existing_waiter = self._waiting_by_session.get(session_id)
        existing_pending = parse_pending_input(getattr(session, "pending_input", None))

        if existing_waiter is not None and existing_waiter.status == "waiting":
            return tool_failure_content(
                "already_exists",
                "pending_input_waiting",
                "当前会话已有等待中的用户输入请求，请等待用户回答后再提问",
                "stop",
            )
        if existing_pending is not None and existing_pending["status"] == "waiting":
            return tool_failure_content(
                "already_exists",
                "pending_input_waiting",
                "当前会话已有等待中的用户输入请求，请等待用户回答后再提问",
                "stop",
            )

        # 已有 deferred 请求时，新请求顶替旧请求（旧请求记为 superseded）
        if existing_pending is not None and existing_pending["status"] == "deferred":
            old_id = existing_pending["request_id"]
            self._record_closed(session_id, old_id, "superseded")
            await self._emit_user_input_resolved(session_id, old_id, "superseded")

        req = UserInputRequest(
            request_id=uuid.uuid4().hex[:12],
            session_id=session_id,
            kind=kind,
            status="waiting",
            created_at=_now(),
            question=question,
            options=deepcopy(options or []),
            multi_select=bool(multi_select),
            title=title,
            agent_type=agent_type,
            workspace=workspace,
            call_id=call_id,
        )
        self._waiting_by_session[session_id] = req
        self._active_requests[req.request_id] = req
        session.pending_input = req.to_pending_dict()
        try:
            # 存盘和通知期间调用方也可能断开，同样要走下面的取消处理。
            await self._persist_session(session)
            await self._emit_user_input_request(session_id, req.to_pending_dict())
            await self._emit_session_status_update(session)

            wait_timeout = (
                resolve_wait_timeout(session, self._session_manager)
                if timeout is None
                else max(0.0, float(timeout))
            )
            deadline = time.monotonic() + wait_timeout

            if _is_session_aborted(session):
                await self._cancel_request(session, req)
                return tool_failure_content(
                    "cancelled",
                    "session_aborted",
                    "会话已中止，用户输入请求已取消",
                    "stop",
                )
            if _is_turn_ended(session):
                await self._defer_request(session, req)
                return json.dumps(
                    {"status": "deferred", "message": DEFERRED_TOOL_MESSAGE},
                    ensure_ascii=False,
                )

            while not req._event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    await self._defer_request(session, req)
                    return json.dumps(
                        {"status": "deferred", "message": DEFERRED_TOOL_MESSAGE},
                        ensure_ascii=False,
                    )
                step = min(WAIT_POLL_INTERVAL, remaining)
                try:
                    await asyncio.wait_for(req._event.wait(), timeout=step)
                except asyncio.TimeoutError:
                    pass
                if req._event.is_set():
                    break
                if _is_session_aborted(session):
                    await self._cancel_request(session, req)
                    return tool_failure_content(
                        "cancelled",
                        "session_aborted",
                        "会话已中止，用户输入请求已取消",
                        "stop",
                    )
                if _is_turn_ended(session):
                    await self._defer_request(session, req)
                    return json.dumps(
                        {"status": "deferred", "message": DEFERRED_TOOL_MESSAGE},
                        ensure_ascii=False,
                    )

            if req.status == "answered":
                if call_id:
                    self._recently_answered_by_call_id[call_id] = (session, req)
                return json.dumps({"answer": req._answer}, ensure_ascii=False)
            if req.status == "skipped":
                return json.dumps({"skipped": True}, ensure_ascii=False)
            if req.status == "cancelled":
                return tool_failure_content(
                    "cancelled",
                    "session_aborted",
                    "会话已中止，用户输入请求已取消",
                    "stop",
                )
            return json.dumps(
                {"status": "deferred", "message": DEFERRED_TOOL_MESSAGE},
                ensure_ascii=False,
            )
        except asyncio.CancelledError:
            if req.status == "answered":
                if not req._deferred_delivery_done:
                    await asyncio.shield(self._fallback_deliver_answered_request(session, req))
            elif req.status == "waiting":
                if _is_session_aborted(session):
                    await asyncio.shield(self._cancel_request(session, req))
                else:
                    await asyncio.shield(self._defer_request(session, req))
            raise
        finally:
            if self._waiting_by_session.get(session_id) is req:
                self._waiting_by_session.pop(session_id, None)
            if self._active_requests.get(req.request_id) is req and req.status != "waiting":
                self._active_requests.pop(req.request_id, None)

    def mark_call_delivered(self, call_id: str) -> None:
        """桥接入口确认工具结果已成功准备返回给客户端，释放补投句柄。"""
        if call_id:
            self._recently_answered_by_call_id.pop(call_id, None)

    async def fallback_deliver_for_call(self, call_id: str) -> bool:
        """桥接断开时兜底检查：若答案刚交给等待方但未能送出响应，则改为留言投递。"""
        if not call_id:
            return False
        entry = self._recently_answered_by_call_id.pop(call_id, None)
        if entry is None:
            return False
        session, req = entry
        if req.status == "answered" and not req._deferred_delivery_done:
            await self._fallback_deliver_answered_request(session, req)
            return True
        return False

    async def _fallback_deliver_answered_request(
        self,
        session: Any,
        req: UserInputRequest,
    ) -> None:
        if req._deferred_delivery_done or req._answer is None:
            return
        req._deferred_delivery_done = True
        formatted = format_deferred_answer_message(req.to_pending_dict(), req._answer)
        self._spawn_background(self._deliver_deferred_message(session, formatted))

    async def _cancel_request(self, session: Any, req: UserInputRequest) -> None:
        if req.status != "waiting":
            return
        session_id = req.session_id
        req.status = "cancelled"
        req._event.set()
        if self._waiting_by_session.get(session_id) is req:
            self._waiting_by_session.pop(session_id, None)
        self._active_requests.pop(req.request_id, None)
        self._record_closed(session_id, req.request_id, "cancelled")
        if (
            isinstance(getattr(session, "pending_input", None), dict)
            and session.pending_input.get("request_id") == req.request_id
        ):
            session.pending_input = None
        await self._persist_session(session)
        await self._emit_user_input_resolved(session_id, req.request_id, "cancelled")
        await self._emit_session_status_update(session)

    async def _defer_request(self, session: Any, req: UserInputRequest) -> None:
        if req.status != "waiting":
            return
        session_id = req.session_id
        req.status = "deferred"
        req._event.set()
        if self._waiting_by_session.get(session_id) is req:
            self._waiting_by_session.pop(session_id, None)
        self._active_requests.pop(req.request_id, None)
        pending_dict = req.to_pending_dict()
        session.pending_input = pending_dict
        session._turn_deferred_input_question = req.question_display_text()
        await self._persist_session(session)
        await self._emit_user_input_request(session_id, pending_dict)
        await self._emit_session_status_update(session)

    async def submit_input(
        self,
        session: Any,
        request_id: str,
        payload: Any,
    ) -> dict[str, Any]:
        """处理卡片或输入框提交的回答 / 跳过请求。"""
        if session is None:
            raise UserInputError(404, "request_not_found", f"未找到用户输入请求 {request_id}")

        session_id = str(session.session_id)
        pending = parse_pending_input(getattr(session, "pending_input", None))
        active_req = self._active_requests.get(request_id)
        if active_req is not None and active_req.session_id != session_id:
            active_req = None

        if pending is None or pending["request_id"] != request_id:
            if (session_id, request_id) in self._closed_requests:
                raise UserInputError(409, "request_closed", "该用户输入请求已关闭或已被顶替")
            raise UserInputError(404, "request_not_found", f"未找到用户输入请求 {request_id}")

        action, normalized_answer = validate_and_normalize_answer(pending, payload)

        # 情况 1：waiting 且内存仍有活跃等待协程 -> 唤醒工具，答案直接作为工具结果返回
        if (
            pending["status"] == "waiting"
            and active_req is not None
            and active_req.status == "waiting"
        ):
            active_req.status = action
            active_req._answer = normalized_answer
            self._waiting_by_session.pop(session_id, None)
            self._active_requests.pop(request_id, None)
            self._record_closed(session_id, request_id, action)
            session.pending_input = None
            active_req._event.set()
            await self._persist_session(session)
            await self._emit_user_input_resolved(session_id, request_id, action)
            await self._emit_session_status_update(session)
            return {"ok": True, "status": action}

        # 情况 2：deferred（或重启/无活跃等待者）
        self._record_closed(session_id, request_id, action)
        session.pending_input = None
        if action == "answered" and getattr(session, "awaiting_reply", False):
            session.awaiting_reply = False
        await self._persist_session(session)
        await self._emit_user_input_resolved(session_id, request_id, action)
        await self._emit_session_status_update(session)

        if action == "answered" and normalized_answer is not None:
            formatted = format_deferred_answer_message(pending, normalized_answer)
            self._spawn_background(self._deliver_deferred_message(session, formatted))

        return {"ok": True, "status": action}

    async def consume_human_message(
        self,
        session: Any,
        content: str,
        *,
        source: str = "human",
    ) -> str:
        """在会话接受人工消息时了结 deferred 请求（加前缀）并清除 awaiting_reply。"""
        if isinstance(source, str) and source.startswith("agent:"):
            return content

        resolved_deferred: dict[str, Any] | None = None
        cleared_awaiting_reply = False

        pending = parse_pending_input(getattr(session, "pending_input", None))
        if pending is not None and pending["status"] == "deferred":
            resolved_deferred = pending
            content = format_human_reply_prefix(pending, content)
            session.pending_input = None

        if getattr(session, "awaiting_reply", False) is True:
            session.awaiting_reply = False
            cleared_awaiting_reply = True

        if resolved_deferred is not None or cleared_awaiting_reply:
            await self.notify_human_message_consumed(
                session,
                resolved_deferred=resolved_deferred,
                cleared_awaiting_reply=cleared_awaiting_reply,
                persist=True,
            )
        return content

    async def notify_human_message_consumed(
        self,
        session: Any,
        *,
        resolved_deferred: dict[str, Any] | None = None,
        cleared_awaiting_reply: bool = False,
        persist: bool = False,
    ) -> None:
        """在同步锁内改完会话状态后，异步登记关闭、持久化并推送通知。"""
        session_id = str(session.session_id)
        if resolved_deferred is not None:
            req_id = resolved_deferred["request_id"]
            self._record_closed(session_id, req_id, "answered")
        if persist:
            await self._persist_session(session)
        else:
            self._sync_catalog(session)
        if resolved_deferred is not None:
            await self._emit_user_input_resolved(
                session_id,
                resolved_deferred["request_id"],
                "answered",
            )
        if resolved_deferred is not None or cleared_awaiting_reply:
            await self._emit_session_status_update(session)

    async def notify_rewind_cleanup(
        self,
        session: Any,
        *,
        cancelled_pending: dict[str, Any] | None = None,
        cleared_awaiting_reply: bool = False,
    ) -> None:
        """原生会话回退或编辑重发落盘成功后，关闭被取消的未决请求并推送事件。"""
        session_id = str(session.session_id)
        if cancelled_pending is not None:
            req_id = cancelled_pending.get("request_id")
            if isinstance(req_id, str) and req_id:
                active = self._active_requests.pop(req_id, None)
                if active is not None and active.session_id == session_id:
                    active.status = "cancelled"
                    active._event.set()
                if self._waiting_by_session.get(session_id) is active:
                    self._waiting_by_session.pop(session_id, None)
                self._record_closed(session_id, req_id, "cancelled")
                await self._emit_user_input_resolved(session_id, req_id, "cancelled")
        if cancelled_pending is not None or cleared_awaiting_reply:
            self._sync_catalog(session)
            await self._emit_session_status_update(session)

    async def _deliver_deferred_message(self, session: Any, formatted_content: str) -> None:
        """deferred 卡片作答的后台投递（不走 REST send_message_to_session）。"""
        session_id = str(session.session_id)
        try:
            manager = self._session_manager or getattr(session, "_checkpoint_manager", None)
            if getattr(session, "runtime_kind", "native") == "native":
                if getattr(session, "compiled_graph", None) is None and manager is not None:
                    activate = getattr(manager, "activate_main_session", None)
                    if callable(activate):
                        await activate(session_id)
                        session = manager.sessions.get(session_id) or session
                from src.agent.session_follow_ups import follow_ups_available

                if follow_ups_available(session):
                    result = await session.apply_follow_up_command(
                        "message",
                        {"content": formatted_content},
                    )
                    outcome = result.get("outcome") if isinstance(result, dict) else None
                    if outcome not in {"started", "queue", "steer"}:
                        logger.warning(
                            "原生会话 %s 留言投递未入队: outcome=%s",
                            session_id,
                            outcome,
                        )
                else:
                    await session.enqueue(
                        formatted_content,
                        priority=0,
                        source="human",
                        wait_reply=False,
                    )
            else:
                await session.enqueue(
                    formatted_content,
                    priority=0,
                    source="human",
                    wait_reply=False,
                )
        except Exception:
            logger.exception("后台投递 deferred 用户回答失败: session=%s", session_id)

    def _spawn_background(self, coro: Any) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    def _sync_catalog(self, session: Any) -> None:
        manager = self._session_manager or getattr(session, "_checkpoint_manager", None)
        catalog = getattr(manager, "_session_catalog", None) if manager is not None else None
        if catalog is not None and hasattr(catalog, "upsert_session"):
            try:
                catalog.upsert_session(session)
            except Exception:
                logger.debug("同步会话目录失败: %s", getattr(session, "session_id", ""), exc_info=True)

    async def _persist_session(self, session: Any) -> None:
        self._sync_catalog(session)
        async_save = getattr(session, "async_save", None)
        if callable(async_save):
            try:
                await async_save(force=True)
            except Exception:
                logger.warning(
                    "持久化会话 %s pending_input 失败",
                    getattr(session, "session_id", ""),
                    exc_info=True,
                )

    async def _emit_user_input_request(self, session_id: str, pending_input: dict[str, Any]) -> None:
        event = {
            "type": "user_input_request",
            "session_id": session_id,
            "pending_input": deepcopy(pending_input),
        }
        await self._emit_dual(event)

    async def _emit_user_input_resolved(self, session_id: str, request_id: str, status: str) -> None:
        event = {
            "type": "user_input_resolved",
            "session_id": session_id,
            "request_id": request_id,
            "status": status,
        }
        await self._emit_dual(event)

    async def _emit_session_status_update(self, session: Any) -> None:
        session_id = str(session.session_id)
        status, status_label = derived_session_status(session)
        payload: dict[str, Any] = {
            "type": "session_update",
            "action": "status_changed",
            "session_id": session_id,
            "status": status,
        }
        if status_label is not None:
            payload["status_label"] = status_label
        await self._emit_event_only(payload)
        manager = self._session_manager or getattr(session, "_checkpoint_manager", None)
        signal = getattr(manager, "_signal_session_update", None) if manager is not None else None
        if callable(signal):
            signal(session_id)

    @staticmethod
    async def _emit_event_only(event: dict[str, Any]) -> None:
        try:
            from src.web.event_bus import event_bus

            await event_bus.emit_event(event)
        except Exception:
            logger.debug("推送 events 通道事件失败: %s", event.get("type"), exc_info=True)

    @staticmethod
    async def _emit_dual(event: dict[str, Any]) -> None:
        try:
            from src.web.event_bus import event_bus

            await event_bus.emit_event(event)
            await event_bus.emit_chat(event)
        except Exception:
            logger.debug("推送用户输入事件失败: %s", event.get("type"), exc_info=True)


_default_user_input_manager = UserInputManager()


def get_default_user_input_manager() -> UserInputManager:
    return _default_user_input_manager


def resolve_user_input_manager(
    session: Any = None,
    session_manager: Any = None,
) -> UserInputManager:
    """按优先级解析当前会话所属的 UserInputManager 实例。"""
    explicit = getattr(session, "_user_input_manager", None)
    if explicit is not None:
        return explicit
    if session_manager is not None:
        mgr = getattr(session_manager, "user_input_manager", None) or getattr(
            session_manager, "_user_input_manager", None
        )
        if mgr is not None:
            return mgr
    session_mgr = getattr(session, "_checkpoint_manager", None)
    if session_mgr is not None:
        mgr = getattr(session_mgr, "user_input_manager", None) or getattr(
            session_mgr, "_user_input_manager", None
        )
        if mgr is not None:
            return mgr
    return _default_user_input_manager
