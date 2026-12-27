"""把扩展宿主契约接到 Core 会话，统一委托轮次和进程生命周期。"""
from __future__ import annotations

import asyncio
import logging
from copy import deepcopy
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, ToolMessage

from src import config
from src.core.message_attachments import retain_message_attachments
from src.core.tool_envelope import result_outcome
from src.core.tool_images import parse_tool_image_ref
from src.extension_api import SessionRuntimeHost, SubscriptionQuota
from src.session_runtime.availability import check_attachment
from src.session_runtime.deactivation import reject_pending_turns, settle_pending_turns
from src.session_runtime.errors import RuntimeUnavailableError, subscription_quota_fields
from src.session_runtime.registry import SessionRuntimeRegistry
from src.session_runtime.launch import (
    issue_bridge_launch,
    prepare_launch_directory,
    revoke_bridge_launch,
    write_private_file,
)

if TYPE_CHECKING:
    from src.agent.session import AgentSession

logger = logging.getLogger(__name__)

_REPORTING_TOOLS = frozenset({"complete_task", "send_message"})
_RUNTIME_EVENTS = frozenset({
    "token",
    "reasoning_token",
    "tool_call_delta",
    "tool_start",
    "tool_end",
    "model_retry",
})
_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "reasoning_tokens")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def provider_turn_metadata(*entries: dict[str, Any] | None) -> dict[str, str]:
    """重试未拿到新 ID 时，沿用失败轮中最后一个有效的厂商轮次 ID。"""
    for entry in entries:
        turn_id = (entry or {}).get("provider_turn_id")
        if isinstance(turn_id, str) and turn_id:
            return {"provider_turn_id": turn_id}
    return {}


class SessionHost(SessionRuntimeHost):
    def __init__(
        self,
        session: AgentSession,
        *,
        append_prompt: str,
        workspace_path: str,
        session_manager: Any = None,
        interruptible: bool = False,
        cli_provider: dict[str, str] | None = None,
        runtime_registry: SessionRuntimeRegistry | None = None,
    ) -> None:
        self._session = session
        self._session_manager = session_manager
        self._workspace_path = workspace_path
        self._interruptible = interruptible
        self._runtime_registry = runtime_registry
        self._active_turn_task: asyncio.Task | None = None
        self._closed_reason: str | None = None
        self._closed = False
        self._deactivated = False
        self._close_requests = 0
        self.cli_provider = dict(cli_provider or {})
        self._directory = prepare_launch_directory(session.session_id)
        self._idle_seconds = config.CLI_AGENT_IDLE_UNLOAD_SECONDS
        self._idle_task: asyncio.Task | None = None
        self._process_lock = asyncio.Lock()
        self._user_message: dict[str, Any] | None = None
        self._turn_quota: dict[str, Any] = {}
        self._image_results: list[tuple[str, str]] = []
        self._settled_tool_texts: dict[str, str | None] = {}
        session.delegate_append_prompt = append_prompt

    @property
    def interruptible(self) -> bool:
        return self._interruptible

    @property
    def supported_events(self) -> frozenset[str]:
        """宿主允许委托运行时通过 emit() 发布的事件类型集合，供插件做能力探测。"""
        return _RUNTIME_EVENTS

    def system_prompt(self) -> dict[str, str]:
        return {"mode": "append", "text": self._session.delegate_append_prompt or ""}

    def declares(self, capability: str) -> bool:
        """本会话的运行时是否声明了某项能力。"""
        entry = self._runtime_registry.get(self._session.runtime_kind) if self._runtime_registry is not None else None
        return entry is not None and capability in entry.declaration.capabilities

    def check_provider(self) -> None:
        reason = self._closed_reason or self._session.runtime_deactivated_reason
        if self._session.termination_requested:
            reason = "会话已终止，无法继续投递"
        if reason is None and self._runtime_registry is not None:
            reason = self._runtime_registry.unavailable_reason(self._session.runtime_kind)
        if reason:
            raise RuntimeUnavailableError(reason)

    def check_available(self) -> None:
        self.check_provider()
        if self._runtime_registry is not None:
            check_attachment(self._session, self._runtime_registry)

    def deactivate(self, reason: str | None = None) -> None:
        """封住投递、吊销桥令牌并取消适配器执行。"""
        self._deactivated = True
        self._seal(reason or self._session.runtime_deactivated_reason or "会话运行时已关闭")

    def _seal(self, reason: str) -> None:
        if self._closed_reason is not None:
            return
        self._closed_reason = reason
        self.report_connected(False)
        self._cancel_idle_timer()
        task = self._active_turn_task
        if task is not None and task is not asyncio.current_task() and not task.done():
            task.cancel()

    def bridge_launch(self) -> dict[str, Any]:
        self.check_provider()
        self._session.delegate_connected = False
        return issue_bridge_launch(self._session.session_id, self._directory)

    def report_connected(self, connected: bool) -> None:
        connected = connected and not (
            self._closed_reason or self._session.runtime_deactivated_reason or self._session.termination_requested
        )
        self._session.delegate_connected = connected
        if not connected:
            try:
                revoke_bridge_launch(self._session.session_id, self._directory)
            except OSError:
                # 内存令牌已吊销，文件清理失败也不能阻断子进程关闭。
                logger.warning("删除会话 %s 的桥令牌文件失败", self._session.session_id, exc_info=True)

    def write_private_file(self, name: str, content: str) -> str:
        return str(write_private_file(self._directory, name, content))

    async def run_turn(
        self,
        content: str,
        *,
        source: str,
        source_name: str,
        attachments: list[dict[str, str]] | None,
    ) -> str:
        self.check_available()
        # 等空闲卸载完成即可。执行期间不持进程锁，关停才能并行结束子进程。
        async with self._process_lock:
            self._cancel_idle_timer()
            self.check_available()
        session = self._session
        self._turn_quota = {}
        self._forget_image_results()
        from src.agent.session_turn_notice import reset_turn_notice_state
        # 工具停止会在本轮开始后同时置上中止标记。空闲时清队列留下的标记不能带到这一轮。
        stopped_by_tool = bool(getattr(session, "_turn_stopped_by_tool", False) and session._abort_requested)
        reset_turn_notice_state(session)
        if stopped_by_tool:
            session._turn_stopped_by_tool = True
        session._turn_source = source or "human"
        session.delegate_bridge_calls.clear()
        session.delegate_bridge_send_targets.clear()
        session._active_turn_tool_started = False
        session._turn_deferred_input_question = None
        session._turn_proposal_count = 0
        session._turn_wrap_up_recap = None
        extra: dict[str, Any] = {}
        if source_name:
            extra["name"] = source_name
        if source != "human":
            extra["source"] = source
        retained = retain_message_attachments(attachments, content)
        if retained:
            extra["attachments"] = retained
        try:
            self._user_message = await session.add_message("user", content, **extra)
            session.last_error = None
            session.status = "streaming"
            await self._emit({
                "type": "stream_start",
                "baseline_record_length": len(session.record),
                "user_message": deepcopy(self._user_message),
            })
            self.check_available()
            try:
                final_text = await self._run_adapter(content)
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if (
                    session._abort_requested
                    and not session.termination_requested
                    and not self._closed_reason
                    and (current is None or not current.cancelling())
                ):
                    final_text = ""
                else:
                    raise
            except Exception:
                if (
                    session._abort_requested
                    and not session.termination_requested
                    and not self._closed_reason
                ):
                    final_text = ""
                else:
                    raise
            session.status = "running" if session.session_type == "main" else "completed"
            session.updated_at = _now()
            await session.async_save()
            if session._abort_requested:
                from src.agent.session_turn_notice import notify_turn_stopped
                await notify_turn_stopped(session, source=source, manager=self._session_manager)
            else:
                await self._route_unreported_text(final_text, source=source)
            return final_text
        finally:
            self._user_message = None
            self._forget_image_results()
            if not session.delegate_connected:
                # 启动中途抛错时，确保尚未握手的进程不能继续用桥。
                self.report_connected(False)
            elif self._idle_seconds > 0:
                self._idle_task = asyncio.create_task(self._unload_when_idle())

    async def _run_adapter(self, content: str) -> str:
        async def execute() -> str:
            result = await self._session.delegate_runtime.run_turn(content)
            self.check_provider()
            return result

        # 只取消厂商执行，Core 已开始的状态保存、结果路由和结束回调继续结清。
        self._closed = False
        task = asyncio.create_task(execute())
        self._active_turn_task = task
        try:
            return await task
        except (Exception, asyncio.CancelledError) as error:
            if self._closed_reason and not isinstance(error, RuntimeUnavailableError):
                raise RuntimeUnavailableError(self._closed_reason) from error
            raise
        finally:
            self._active_turn_task = None

    async def interrupt(self) -> None:
        if self._interruptible:
            try:
                await self._session.delegate_runtime.interrupt()
            except Exception:
                logger.warning("委托会话 %s 打断失败", self._session.session_id, exc_info=True)

    async def close(self) -> None:
        reason = self._closed_reason or (
            "会话已终止，无法继续投递" if self._session.termination_requested else "会话运行时已关闭"
        )
        self._close_requests += 1
        self._seal(reason)
        session = self._session
        try:
            pending = reject_pending_turns(session, reason)
            try:
                # 适配器的取消清理可能等子进程退出，先关闭进程才能等待本轮。
                async with self._process_lock:
                    if not self._closed:
                        await self._close_process()
                        self._closed = True
            finally:
                await settle_pending_turns(session, pending, reason)
            current = asyncio.current_task()
            if current not in (session._invocation_task, self._active_turn_task, session._consumer_task):
                await session.wait_invocation_complete()
                # 已出队的消息可能还在等调用锁，必须等回复和结束回调都结清。
                await session.inbox.join()
        finally:
            self._close_requests -= 1
            if not self._deactivated and not self._close_requests:
                self._closed_reason = None

    async def _close_process(self) -> None:
        self.report_connected(False)
        runtime = self._session.delegate_runtime
        if runtime is not None:
            await runtime.close()

    def _cancel_idle_timer(self) -> None:
        if self._idle_task is not None:
            self._idle_task.cancel()
            self._idle_task = None

    async def _unload_when_idle(self) -> None:
        # 从本轮收尾后开始计时；后续轮次进来时会取消这次计时。
        await self._session.wait_invocation_complete()
        await asyncio.sleep(self._idle_seconds)
        while True:
            await self._session.wait_invocation_complete()
            async with self._process_lock:
                if self._session.invocation_active:
                    continue
                self._idle_task = None
                try:
                    await self._close_process()
                except Exception:
                    logger.warning("空闲卸载会话 %s 失败", self._session.session_id, exc_info=True)
                return

    async def _route_unreported_text(self, final_text: str, *, source: str = "human") -> None:
        if self._session_manager is None:
            return
        from src.agent.session_turn_notice import route_turn_handoff
        await route_turn_handoff(self._session_manager, self._session, final_text, source=source)

    def remember_image_result(self, name: str, content: str) -> None:
        """记住工具桥本轮交给 CLI 的带图片引用的结果。有的 CLI 收到图片后不再回报文字。"""
        self._image_results.append((name, content))

    def _forget_image_results(self) -> None:
        self._image_results.clear()
        self._settled_tool_texts.clear()

    def _tool_text(self, call_id: str, name: str, status: str, text: str) -> str:
        """CLI 回报的结果缺少图片引用时，换成工具桥交出的同名结果。事件和记录按调用标识取同一份。"""
        if call_id not in self._settled_tool_texts:
            ref = parse_tool_image_ref(text)
            if ref is not None:
                match = next((item for item in self._image_results if parse_tool_image_ref(item[1]) == ref), None)
            elif status == "completed" and result_outcome(text) is None:
                match = next((item for item in self._image_results if item[0] == name), None)
            else:
                match = None  # 失败的调用不占用别的调用的截图。
            if match is not None:
                self._image_results.remove(match)
            self._settled_tool_texts[call_id] = match[1] if match is not None and ref is None else None
        replacement = self._settled_tool_texts[call_id]
        return text if replacement is None else replacement

    async def _emit(self, event: dict[str, Any]) -> None:
        await self._session._emit_event({**event, "session_id": self._session.session_id})

    async def emit(self, event: dict[str, Any]) -> None:
        event_type = event["type"]
        if event_type not in _RUNTIME_EVENTS:
            raise ValueError(f"委托运行时不能发出 {event_type} 事件")
        if event_type == "tool_start":
            self._session._active_turn_tool_started = True
        elif event_type == "tool_end" and "result" in event:
            event = {**event, "result": self._tool_text(
                event["run_id"], event["name"], event["status"], event["result"],
            )}
        await self._emit(event)

    async def append_projection(self, message: dict[str, Any]) -> None:
        session = self._session
        if message["type"] == "assistant":
            reasoning = message.get("reasoning_content")
            projected = AIMessage(
                content=message["content"],
                tool_calls=message.get("tool_calls", []),
                additional_kwargs={"reasoning_content": reasoning} if reasoning else {},
            )
        elif message["type"] == "tool":
            status = message["tool_status"]
            projected = ToolMessage(
                content=self._tool_text(message["tool_call_id"], message["name"], status, message["content"]),
                name=message["name"],
                tool_call_id=message["tool_call_id"],
                status="error" if status == "failed" else "success",
                additional_kwargs={"tool_status": status},
            )
        else:
            raise ValueError("委托运行时只能追加助手和工具消息")
        await session._append_to_record(projected)
        session.updated_at = _now()
        await session.async_save()

    async def remember_provider_turn_id(self, turn_id: str) -> None:
        if self._user_message is not None and isinstance(turn_id, str) and turn_id:
            self._user_message["provider_turn_id"] = turn_id
            await self._session.async_save()

    async def record_usage(self, tokens: dict[str, int], *, quota: SubscriptionQuota | None = None) -> None:
        """复用会话的用量字段和累计统计，委托用量不进入计费账本。"""
        from src.core.model_manager import DEFAULT_MAX_CONTEXT_TOKENS, get_model_manager

        session = self._session
        has_usage = bool(tokens) or quota is None
        if quota is not None:
            quota_fields = subscription_quota_fields(quota)
            if quota_fields:
                self._turn_quota = quota_fields
            elif not has_usage:
                return
            if not has_usage and session.token_usage:
                session.token_usage = {
                    **session.token_usage, "quota": self._turn_quota, "updated_at": _now(),
                }
                await self._publish_usage()
                return
        api = {key: tokens.get(key, 0) for key in _TOKEN_FIELDS}
        api["total_tokens"] = api["prompt_tokens"] + api["completion_tokens"]
        api.update(
            usage_status="complete" if has_usage else "missing",
            missing_usage_fields=[] if has_usage else list(_TOKEN_FIELDS),
            usage_errors=[],
        )
        if has_usage:
            session._llm_call_count += 1
        max_context_tokens = DEFAULT_MAX_CONTEXT_TOKENS
        if session.model_id:
            try:
                max_context_tokens = get_model_manager().get_model_info(session.model_id).get(
                    "maxContextTokens", DEFAULT_MAX_CONTEXT_TOKENS,
                )
            except Exception:
                pass
        session.token_usage = {
            "api": api,
            "estimated": {"system_prompt_tokens": 0, "tool_result_tokens": 0, "total_tokens": 0},
            "max_context_tokens": max_context_tokens,
            "model_id": session.model_id or "",
            "llm_call_count": session._llm_call_count,
            "updated_at": _now(),
            "usage_accounting": "subscription",
            **({"quota": self._turn_quota} if self._turn_quota else {}),
        }
        if has_usage:
            cumulative = session._token_usage_cumulative.setdefault(
                session.model_id or "unknown", dict.fromkeys((*_TOKEN_FIELDS, "call_count"), 0),
            )
            for key in _TOKEN_FIELDS:
                cumulative[key] = cumulative.get(key, 0) + api[key]
            cumulative["call_count"] += 1
        await self._publish_usage()

    async def _publish_usage(self) -> None:
        await self._session.async_save()
        await self._emit({"type": "llm_usage", "data": self._session.token_usage})

    async def remember_external_session_id(self, external_id: str) -> None:
        session = self._session
        if not external_id or external_id == session.external_session_id:
            return
        session.external_session_id = external_id
        session.updated_at = _now()
        await session.async_save()
        catalog = getattr(self._session_manager, "_session_catalog", None)
        if catalog is not None:
            catalog.upsert_session(session)

    async def report_title(self, title: str) -> None:
        from src.agent.session_title import save_auto_title

        await save_auto_title(self._session, title, self._session_manager)

    async def request_approval(self, tool_name: str, summary: str) -> dict[str, str]:
        session = self._session
        manager = getattr(self._session_manager, "_approval_manager", None)
        if manager is None:
            return {"status": "rejected", "reason": "DeterminFlow 未配置审批管理器，已拒绝该工具调用"}
        request = manager.request_approval(
            command=summary, session_id=session.session_id,
            tool_name=tool_name, workspace=self._workspace_path,
        )
        status = await manager.wait_for_approval(request.request_id)
        if status == "approved":
            return {"status": status, "reason": ""}
        reason = request.reason or ("等待审批超时" if status == "timeout" else "用户拒绝")
        return {"status": status, "reason": f"DeterminFlow 审批未通过：{reason}"}

    def abort_requested(self) -> bool:
        return self._session._abort_requested
