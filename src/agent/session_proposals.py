"""第二期会话建议（proposals）、任务清单（task_plan）与回报框（wrap_up）核心实现（方案 3.4-3.6、3.10）。"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import logging
import re
from typing import Any
import uuid

import src.config as config
from src.core.tool_envelope import ERROR_CODES, tool_failure_content
from src.core.user_input_manager import derived_session_status

logger = logging.getLogger(__name__)

MAX_PROPOSALS_PER_TURN = 3
MAX_PLAN_ITEMS = 12
WRAP_UP_RECAP_MAX_CHARS = 300
WRAP_UP_ASK_MAX_CHARS = 100
WRAP_UP_MAX_ACTIONS = 2
WRAP_UP_ACTION_MAX_CHARS = 24
PLAN_STATUSES = frozenset({"pending", "in_progress", "completed"})
PROPOSAL_STATUSES = frozenset({"open", "started", "withdrawn", "ignored", "expired"})
_REASON_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_iso(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _sanitize_reason(raw: Any, default: str = "invalid_request") -> str:
    if isinstance(raw, str):
        candidate = re.sub(r"[^a-z0-9_]+", "_", raw.strip().lower()).strip("_")[:64]
        if candidate and _REASON_PATTERN.match(candidate):
            return candidate
    return default


def summarize_prompt(prompt: str) -> str:
    """将 prompt 空白压成单个空格并截取前 200 字。"""
    return re.sub(r"\s+", " ", prompt or "").strip()[:200]


class ProposalError(Exception):
    """建议接口与操作错误，映射 HTTP 状态码及错误码。"""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def parse_task_plan(raw: Any) -> list[dict[str, Any]]:
    """解析持久化的 task_plan 列表，过滤非法条目。"""
    if not isinstance(raw, list):
        return []
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        status = item.get("status")
        if not isinstance(content, str) or not content.strip() or status not in PLAN_STATUSES:
            continue
        entry: dict[str, Any] = {"content": content.strip(), "status": status}
        sid = item.get("session_id")
        if isinstance(sid, str) and sid.strip():
            entry["session_id"] = sid.strip()
        result.append(entry)
    return result[:MAX_PLAN_ITEMS]


def parse_proposals(raw: Any) -> list[dict[str, Any]]:
    """解析持久化的 proposals 列表，保留内部 _record_index 供回退使用。"""
    if not isinstance(raw, list):
        return []
    result: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        pid = item.get("proposal_id")
        title = item.get("title")
        prompt = item.get("prompt")
        status = item.get("status")
        if (
            not isinstance(pid, str) or not pid
            or not isinstance(title, str) or not title
            or not isinstance(prompt, str)
            or status not in PROPOSAL_STATUSES
        ):
            continue
        summary = item.get("summary")
        entry: dict[str, Any] = {
            "proposal_id": pid,
            "title": title,
            "summary": summary if isinstance(summary, str) else summarize_prompt(prompt),
            "prompt": prompt,
            "agent_type": item.get("agent_type") if isinstance(item.get("agent_type"), str) else None,
            "model": item.get("model") if isinstance(item.get("model"), str) else None,
            "reasoning_effort": (
                item.get("reasoning_effort") if isinstance(item.get("reasoning_effort"), str) else None
            ),
            "workspace": item.get("workspace") if item.get("workspace") in {"shared", "worktree"} else "shared",
            "branch_hint": item.get("branch_hint") if isinstance(item.get("branch_hint"), str) else None,
            "created_at": item.get("created_at") if isinstance(item.get("created_at"), str) else "",
            "expires_at": item.get("expires_at") if isinstance(item.get("expires_at"), str) else "",
            "status": status,
        }
        if isinstance(item.get("session_id"), str) and item["session_id"]:
            entry["session_id"] = item["session_id"]
        if isinstance(item.get("reason"), str) and item["reason"]:
            entry["reason"] = item["reason"]
        rec_idx = item.get("_record_index")
        if isinstance(rec_idx, int) and not isinstance(rec_idx, bool) and rec_idx >= 0:
            entry["_record_index"] = rec_idx
        result.append(entry)
    return result


def effective_proposal_status(proposal: dict[str, Any], *, now: datetime | None = None) -> str:
    """读取时计算建议有效状态：open 且已过 expires_at 视为 expired。"""
    status = str(proposal.get("status") or "open")
    if status != "open":
        return status
    expires_at = _parse_iso(proposal.get("expires_at"))
    if expires_at is not None and expires_at <= (now or _now()):
        return "expired"
    return "open"


def to_public_proposal(proposal: dict[str, Any], *, now: datetime | None = None) -> dict[str, Any]:
    """返回对外暴露的建议字典（含动态计算的 expired 状态，剥离内部 _record_index）。"""
    public = {k: deepcopy(v) for k, v in proposal.items() if not k.startswith("_")}
    public["status"] = effective_proposal_status(proposal, now=now)
    return public


def effective_proposals(session: Any, *, now: datetime | None = None) -> list[dict[str, Any]]:
    """读取会话的全部建议（动态计算过期状态）。"""
    current = now or _now()
    raw = getattr(session, "proposals", None)
    if not isinstance(raw, list):
        return []
    return [to_public_proposal(item, now=current) for item in raw if isinstance(item, dict)]


async def _emit_dual(event: dict[str, Any]) -> None:
    try:
        from src.web.event_bus import event_bus

        await event_bus.emit_event(event)
        await event_bus.emit_chat(event)
    except Exception:
        logger.debug("推送事件失败: %s", event.get("type"), exc_info=True)


async def _emit_event_only(event: dict[str, Any]) -> None:
    try:
        from src.web.event_bus import event_bus

        await event_bus.emit_event(event)
    except Exception:
        logger.debug("推送 events 通道事件失败: %s", event.get("type"), exc_info=True)


async def emit_proposal_updated(session_id: str, proposal: dict[str, Any]) -> None:
    await _emit_dual({
        "type": "proposal_updated",
        "session_id": session_id,
        "proposal": to_public_proposal(proposal),
    })


async def emit_task_plan_updated(session_id: str, task_plan: list[dict[str, Any]]) -> None:
    await _emit_dual({
        "type": "task_plan_updated",
        "session_id": session_id,
        "task_plan": deepcopy(task_plan),
    })


async def _persist_session(manager: Any, session: Any) -> None:
    catalog = getattr(manager, "_session_catalog", None) if manager is not None else None
    if catalog is not None and hasattr(catalog, "upsert_session"):
        try:
            catalog.upsert_session(session)
        except Exception:
            logger.debug("同步会话目录失败: %s", getattr(session, "session_id", ""), exc_info=True)
    async_save = getattr(session, "async_save", None)
    if callable(async_save):
        await async_save(force=True)


def _is_session_archived(
    manager: Any,
    session_id: str,
    session: Any,
    *,
    storage_retention: Any = None,
) -> bool:
    """判断提出建议的会话是否已归档。"""
    if session_id in (getattr(manager, "_storage_hold", None) or ()):
        return True
    if session is not None:
        if getattr(session, "archived", False) is True:
            return True
        if getattr(session, "status", None) == "archived":
            return True
        if getattr(session, "archived_at", None):
            return True
        return False

    # session 不在活跃目录/内存中：检查归档包是否包含该 session_id
    archive_dir = getattr(storage_retention, "_archive_dir", None)
    if archive_dir is None:
        from src.agent import session_lifecycle

        archive_dir = session_lifecycle.SESSIONS_DIR.parent / "archive"
    try:
        from src.storage_retention.archive import list_archives

        for entry in list_archives(archive_dir):
            sids = entry.get("session_ids") or ()
            if session_id in sids or entry.get("root_session_id") == session_id:
                return True
    except Exception:
        logger.debug("查询归档记录失败: %s", session_id, exc_info=True)
    return False


async def create_session_proposal(
    manager: Any,
    caller: Any,
    *,
    title: str,
    prompt: str,
    agent_type: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    workspace: str = "shared",
    branch_hint: str | None = None,
) -> str:
    """处理 start_session(initiation='own_initiative')：校验后记录一条建议，不建会话。"""
    from src.agent.session_orchestration import validate_originated_session_request

    cleaned_title = (title or "").strip()
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_title or not cleaned_prompt:
        return tool_failure_content(
            "invalid_argument",
            "missing_required_fields",
            "own_initiative 模式必须同时提供 title 和 prompt",
            "fix_arguments",
        )

    if int(getattr(caller, "_turn_proposal_count", 0) or 0) >= MAX_PROPOSALS_PER_TURN:
        return tool_failure_content(
            "resource_exhausted",
            "proposal_turn_limit_exceeded",
            f"同一轮最多提出 {MAX_PROPOSALS_PER_TURN} 条会话建议",
            "stop",
        )

    now = _now()
    existing_proposals = getattr(caller, "proposals", None)
    if not isinstance(existing_proposals, list):
        caller.proposals = []
        existing_proposals = caller.proposals
    for existing in existing_proposals:
        if (
            isinstance(existing, dict)
            and effective_proposal_status(existing, now=now) == "open"
            and str(existing.get("title") or "").strip() == cleaned_title
        ):
            return tool_failure_content(
                "already_exists",
                "duplicate_open_proposal",
                f"当前会话已存在同名的待处理建议：{cleaned_title}",
                "stop",
            )

    validation_err, _ = await validate_originated_session_request(
        manager,
        caller_session_id=caller.session_id,
        title=cleaned_title,
        prompt=cleaned_prompt,
        agent_type=agent_type,
        model=model,
        reasoning_effort=reasoning_effort,
        workspace=workspace,
        check_limits=False,
    )
    if validation_err is not None:
        raw_code = validation_err.get("code") or "invalid_argument"
        envelope_code = raw_code if raw_code in ERROR_CODES else "invalid_argument"
        if raw_code in {"worktree_unavailable", "worktree_overlap", "worktree_create_failed", "session_not_found"}:
            envelope_code = "failed_precondition"
        return tool_failure_content(
            envelope_code,
            _sanitize_reason(raw_code, "proposal_validation_failed"),
            str(validation_err.get("message") or "建议参数校验失败"),
            "fix_arguments",
        )

    ttl_seconds = max(1, int(getattr(config, "SESSION_PROPOSAL_TTL_SECONDS", 7 * 24 * 3600)))
    proposal_id = uuid.uuid4().hex[:12]
    proposal: dict[str, Any] = {
        "proposal_id": proposal_id,
        "title": cleaned_title,
        "summary": summarize_prompt(cleaned_prompt),
        "prompt": cleaned_prompt,
        "agent_type": agent_type,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "workspace": workspace,
        "branch_hint": branch_hint,
        "created_at": now.isoformat(),
        "expires_at": (now + timedelta(seconds=ttl_seconds)).isoformat(),
        "status": "open",
        "_record_index": len(getattr(caller, "record", []) or []),
    }
    caller.proposals = [*existing_proposals, proposal]
    caller._turn_proposal_count = int(getattr(caller, "_turn_proposal_count", 0) or 0) + 1
    await _persist_session(manager, caller)
    await emit_proposal_updated(caller.session_id, proposal)
    return json.dumps({"proposal_id": proposal_id, "status": "open"}, ensure_ascii=False)


async def start_session_proposal(
    manager: Any,
    session_id: str,
    proposal_id: str,
    *,
    storage_retention: Any = None,
) -> dict[str, Any]:
    """开始一条建议（REST 接口与 start_session(proposal_id=...) 共用）。"""
    from src.agent.session_orchestration import start_originated_session

    session = manager.get_session(session_id) if manager is not None else None
    if _is_session_archived(manager, session_id, session, storage_retention=storage_retention):
        raise ProposalError(422, "session_archived", "提出建议的会话已归档，不能开始")
    if session is None:
        raise ProposalError(404, "proposal_not_found", f"未找到会话 {session_id}")

    proposals = getattr(session, "proposals", None)
    if not isinstance(proposals, list):
        raise ProposalError(404, "proposal_not_found", f"未找到建议 {proposal_id}")
    proposal = next(
        (item for item in proposals if isinstance(item, dict) and item.get("proposal_id") == proposal_id),
        None,
    )
    if proposal is None:
        raise ProposalError(404, "proposal_not_found", f"未找到建议 {proposal_id}")

    if effective_proposal_status(proposal) != "open":
        raise ProposalError(409, "proposal_closed", "该建议已开始、撤回、忽略或过期")

    # 先激活提出建议的会话（它可能已从内存卸载或位于冷缓存）
    is_cold = (
        session_id not in getattr(manager, "sessions", {})
        or session_id in getattr(manager, "_cold_session_lru", {})
        or (getattr(session, "runtime_kind", "native") == "native" and getattr(session, "compiled_graph", None) is None)
    )
    if is_cold:
        from src.agent import session_lifecycle

        disk_file = session_lifecycle.SESSIONS_DIR / f"{session_id}.json"
        activate = getattr(manager, "activate_main_session", None)
        if callable(activate) and disk_file.exists():
            activated = await activate(session_id)
            if not activated and session_id not in manager.sessions:
                raise ProposalError(422, "session_activation_failed", f"无法激活提出建议的会话 {session_id}")
            session = manager.sessions.get(session_id) or session
            proposals = getattr(session, "proposals", None) or []
            proposal = next(
                (item for item in proposals if isinstance(item, dict) and item.get("proposal_id") == proposal_id),
                None,
            )
            if proposal is None:
                raise ProposalError(404, "proposal_not_found", f"未找到建议 {proposal_id}")
            if effective_proposal_status(proposal) != "open":
                raise ProposalError(409, "proposal_closed", "该建议已开始、撤回、忽略或过期")
        elif session_id not in manager.sessions:
            manager.sessions[session_id] = session

    result = await start_originated_session(
        manager,
        caller_session_id=session.session_id,
        title=proposal["title"],
        prompt=proposal["prompt"],
        agent_type=proposal.get("agent_type"),
        model=proposal.get("model"),
        reasoning_effort=proposal.get("reasoning_effort"),
        workspace=proposal.get("workspace") or "shared",
        branch_hint=proposal.get("branch_hint"),
    )
    if not result.get("success"):
        # 校验或上限不过时，建议保持 open
        raise ProposalError(
            422,
            str(result.get("code") or "proposal_start_failed"),
            str(result.get("message") or "无法开始该建议"),
        )

    new_session_id = str(result["session_id"])
    proposal["status"] = "started"
    proposal["session_id"] = new_session_id
    await _persist_session(manager, session)
    await emit_proposal_updated(session.session_id, proposal)
    return {"ok": True, "session_id": new_session_id}


async def ignore_session_proposal(
    manager: Any,
    session_id: str,
    proposal_id: str,
) -> dict[str, Any]:
    """用户点忽略建议。"""
    session = manager.get_session(session_id) if manager is not None else None
    if session is None:
        raise ProposalError(404, "proposal_not_found", f"未找到会话 {session_id}")
    proposals = getattr(session, "proposals", None)
    if not isinstance(proposals, list):
        raise ProposalError(404, "proposal_not_found", f"未找到建议 {proposal_id}")
    proposal = next(
        (item for item in proposals if isinstance(item, dict) and item.get("proposal_id") == proposal_id),
        None,
    )
    if proposal is None:
        raise ProposalError(404, "proposal_not_found", f"未找到建议 {proposal_id}")
    if effective_proposal_status(proposal) != "open":
        raise ProposalError(409, "proposal_closed", "该建议已开始、撤回、忽略或过期")

    proposal["status"] = "ignored"
    await _persist_session(manager, session)
    await emit_proposal_updated(session.session_id, proposal)
    return {"ok": True}


async def dismiss_session_proposal(
    manager: Any,
    caller: Any,
    *,
    proposal_id: str,
    reason: str | None = None,
) -> str:
    """agent 用 dismiss_proposal 撤回当前会话里 open 状态的建议。"""
    cleaned_id = (proposal_id or "").strip()
    if not cleaned_id:
        return tool_failure_content(
            "invalid_argument",
            "invalid_proposal_id",
            "proposal_id 不能为空",
            "fix_arguments",
        )
    proposals = getattr(caller, "proposals", None)
    if not isinstance(proposals, list):
        return tool_failure_content(
            "not_found",
            "proposal_not_found",
            f"未找到建议 {cleaned_id}",
            "stop",
        )
    proposal = next(
        (item for item in proposals if isinstance(item, dict) and item.get("proposal_id") == cleaned_id),
        None,
    )
    if proposal is None:
        return tool_failure_content(
            "not_found",
            "proposal_not_found",
            f"未找到建议 {cleaned_id}",
            "stop",
        )
    if effective_proposal_status(proposal) != "open":
        return tool_failure_content(
            "failed_precondition",
            "proposal_closed",
            "只能撤回 open 状态的建议",
            "stop",
        )

    proposal["status"] = "withdrawn"
    cleaned_reason = reason.strip() if isinstance(reason, str) and reason.strip() else ""
    if cleaned_reason:
        proposal["reason"] = cleaned_reason
    await _persist_session(manager, caller)
    await emit_proposal_updated(caller.session_id, proposal)
    out: dict[str, Any] = {"ok": True, "proposal_id": cleaned_id, "status": "withdrawn"}
    if cleaned_reason:
        out["reason"] = cleaned_reason
    return json.dumps(out, ensure_ascii=False)


def _is_owned_child_or_originated(manager: Any, caller_id: str, target_id: str) -> bool:
    """检查 target_id 是否是 caller_id 自己的子代理或直接发起的会话。"""
    if not target_id or target_id == caller_id or manager is None:
        return False
    target = manager.sessions.get(target_id)
    if target is None and hasattr(manager, "_get_session_metadata"):
        target = manager._get_session_metadata(target_id)
    if target is None and hasattr(manager, "get_session"):
        target = manager.get_session(target_id)
    if target is None:
        return False
    session_type = getattr(target, "session_type", None)
    parent_id = getattr(target, "parent_id", None)
    origin_id = getattr(target, "origin_session_id", None)
    return (session_type == "sub" and parent_id == caller_id) or origin_id == caller_id


async def update_session_task_plan(
    manager: Any,
    caller: Any,
    *,
    items: Any,
) -> str:
    """update_plan：整体替换任务清单，0-12 项，校验 session_id 归属。"""
    if not isinstance(items, list):
        return tool_failure_content(
            "invalid_argument",
            "invalid_plan_items",
            "items 必须是列表",
            "fix_arguments",
        )
    if len(items) > MAX_PLAN_ITEMS:
        return tool_failure_content(
            "invalid_argument",
            "too_many_plan_items",
            f"任务清单最多 {MAX_PLAN_ITEMS} 项",
            "fix_arguments",
        )

    normalized: list[dict[str, Any]] = []
    for item in items:
        if hasattr(item, "model_dump"):
            raw = item.model_dump()
        elif isinstance(item, dict):
            raw = item
        else:
            return tool_failure_content(
                "invalid_argument",
                "invalid_plan_item",
                "任务项格式无效",
                "fix_arguments",
            )
        content = raw.get("content")
        status = raw.get("status")
        if not isinstance(content, str) or not content.strip():
            return tool_failure_content(
                "invalid_argument",
                "empty_plan_content",
                "任务项 content 不能为空",
                "fix_arguments",
            )
        if status not in PLAN_STATUSES:
            return tool_failure_content(
                "invalid_argument",
                "invalid_plan_status",
                f"任务项 status 必须是 pending / in_progress / completed，当前为 {status!r}",
                "fix_arguments",
            )
        entry: dict[str, Any] = {"content": content.strip(), "status": status}
        raw_sid = raw.get("session_id")
        if raw_sid is not None and raw_sid != "":
            if not isinstance(raw_sid, str) or not raw_sid.strip():
                return tool_failure_content(
                    "invalid_argument",
                    "invalid_plan_session_id",
                    "session_id 必须是非空字符串",
                    "fix_arguments",
                )
            sid = raw_sid.strip()
            if not _is_owned_child_or_originated(manager, caller.session_id, sid):
                return tool_failure_content(
                    "permission_denied",
                    "invalid_plan_session_id",
                    f"session_id 只能填写本会话自己的子代理或直接发起的会话: {sid}",
                    "fix_arguments",
                )
            entry["session_id"] = sid
        normalized.append(entry)

    caller.task_plan = normalized
    await _persist_session(manager, caller)
    await emit_task_plan_updated(caller.session_id, normalized)
    return json.dumps({"ok": True, "task_plan": normalized}, ensure_ascii=False)


async def record_session_wrap_up(
    manager: Any,
    caller: Any,
    *,
    recap: Any,
    ask: Any = None,
    actions: Any = None,
    blocked: bool = False,
) -> str:
    """wrap_up：校验参数上限、记录本轮摘要，blocked=True 时置 awaiting_reply 并推送状态更新。"""
    if not isinstance(recap, str) or not recap.strip():
        return tool_failure_content(
            "invalid_argument",
            "invalid_recap",
            "recap 不能为空",
            "fix_arguments",
        )
    cleaned_recap = recap.strip()
    if len(cleaned_recap) > WRAP_UP_RECAP_MAX_CHARS:
        return tool_failure_content(
            "invalid_argument",
            "recap_too_long",
            f"recap 最多 {WRAP_UP_RECAP_MAX_CHARS} 字",
            "fix_arguments",
        )

    cleaned_ask: str | None = None
    if ask is not None:
        if not isinstance(ask, str):
            return tool_failure_content(
                "invalid_argument",
                "invalid_ask",
                "ask 必须是字符串",
                "fix_arguments",
            )
        if ask.strip():
            cleaned_ask = ask.strip()
            if len(cleaned_ask) > WRAP_UP_ASK_MAX_CHARS:
                return tool_failure_content(
                    "invalid_argument",
                    "ask_too_long",
                    f"ask 最多 {WRAP_UP_ASK_MAX_CHARS} 字",
                    "fix_arguments",
                )

    cleaned_actions: list[str] = []
    if actions is not None:
        if not isinstance(actions, list):
            return tool_failure_content(
                "invalid_argument",
                "invalid_actions",
                "actions 必须是字符串列表",
                "fix_arguments",
            )
        if len(actions) > WRAP_UP_MAX_ACTIONS:
            return tool_failure_content(
                "invalid_argument",
                "too_many_actions",
                f"actions 最多 {WRAP_UP_MAX_ACTIONS} 个按钮",
                "fix_arguments",
            )
        for btn in actions:
            if not isinstance(btn, str) or not btn.strip():
                return tool_failure_content(
                    "invalid_argument",
                    "invalid_action_label",
                    "actions 中的每个按钮文字都不能为空",
                    "fix_arguments",
                )
            label = btn.strip()
            if len(label) > WRAP_UP_ACTION_MAX_CHARS:
                return tool_failure_content(
                    "invalid_argument",
                    "action_too_long",
                    f"actions 每个按钮最多 {WRAP_UP_ACTION_MAX_CHARS} 字",
                    "fix_arguments",
                )
            cleaned_actions.append(label)

    if cleaned_actions and not cleaned_ask:
        return tool_failure_content(
            "invalid_argument",
            "actions_require_ask",
            "提供 actions 时必须同时提供 ask",
            "fix_arguments",
        )

    if not isinstance(blocked, bool):
        return tool_failure_content(
            "invalid_argument",
            "invalid_blocked",
            "blocked 必须是布尔值",
            "fix_arguments",
        )

    caller._turn_wrap_up_recap = cleaned_recap
    if blocked:
        caller.awaiting_reply = True
        await _persist_session(manager, caller)
        status, status_label = derived_session_status(caller)
        payload: dict[str, Any] = {
            "type": "session_update",
            "action": "status_changed",
            "session_id": caller.session_id,
            "status": status,
        }
        if status_label is not None:
            payload["status_label"] = status_label
        await _emit_event_only(payload)
        signal = getattr(manager, "_signal_session_update", None) if manager is not None else None
        if callable(signal):
            signal(caller.session_id)

    result: dict[str, Any] = {
        "ok": True,
        "recap": cleaned_recap,
        "blocked": blocked,
    }
    if cleaned_ask is not None:
        result["ask"] = cleaned_ask
    if cleaned_actions:
        result["actions"] = cleaned_actions
    return json.dumps(result, ensure_ascii=False)


def _extract_proposal_ids_from_entries(entries: list[dict[str, Any]]) -> set[str]:
    found: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        content = entry.get("content")
        if not isinstance(content, str) or "proposal_id" not in content:
            continue
        try:
            parsed = json.loads(content)
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("proposal_id"), str):
            found.add(parsed["proposal_id"])
    return found


def _earliest_timestamp(entries: list[dict[str, Any]]) -> datetime | None:
    times: list[datetime] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        for key in ("timestamp", "created_at"):
            dt = _parse_iso(entry.get(key))
            if dt is not None:
                times.append(dt)
    return min(times) if times else None


def withdraw_proposals_after_rewind(
    proposals: list[dict[str, Any]] | None,
    *,
    rewind_index: int,
    removed_entries: list[dict[str, Any]],
    kept_entries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """回退时将回退点之后创建的 open 建议不可变地改为 withdrawn（原因：对话已回退）。

    返回 (new_proposals, withdrawn_proposals)。
    """
    if not isinstance(proposals, list) or not proposals:
        return [], []

    now = _now()
    removed_ids = _extract_proposal_ids_from_entries(removed_entries)
    kept_ids = _extract_proposal_ids_from_entries(kept_entries)
    removed_earliest = _earliest_timestamp(removed_entries)

    new_list: list[dict[str, Any]] = []
    withdrawn: list[dict[str, Any]] = []

    for item in proposals:
        if not isinstance(item, dict):
            continue
        copied = deepcopy(item)
        if effective_proposal_status(copied, now=now) != "open":
            new_list.append(copied)
            continue

        pid = copied.get("proposal_id")
        rec_idx = copied.get("_record_index")
        after_cut = False
        if isinstance(pid, str) and pid in removed_ids:
            after_cut = True
        elif isinstance(pid, str) and pid in kept_ids:
            after_cut = False
        elif isinstance(rec_idx, int) and not isinstance(rec_idx, bool):
            after_cut = rec_idx >= rewind_index
        elif removed_earliest is not None:
            created = _parse_iso(copied.get("created_at"))
            if created is not None:
                after_cut = created >= removed_earliest
        elif rewind_index == 0:
            after_cut = True

        if after_cut:
            copied["status"] = "withdrawn"
            copied["reason"] = "对话已回退"
            withdrawn.append(copied)
        new_list.append(copied)

    return new_list, withdrawn
