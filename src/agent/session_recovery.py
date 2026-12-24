"""从 session.py 移出的轮次失败记录、回滚和未回报文本转交。"""
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable
from uuid import uuid4

from langchain_core.messages import AIMessage
from openai import ContentFilterFinishReasonError

from src.agent.session_checkpoint import checkpoint_enabled
from src.agent.session_errors import workflow_interrupt_public_message
from src.core.turn_inputs import is_turn_start_entry, is_turn_start_message
from src.core.utils import _sanitize_tool_pairs, is_visible_to_frontend, message_content_text

_NATIVE_FALLBACK_MAX_CHARS = 400


class SessionRecoveryMixin:
    async def _route_unreported_native_text(
        self,
        final_text: str,
        *,
        reported_to_parent: bool,
        reported_to_origin: bool = False,
        source: str = "human",
    ) -> None:
        """原生子代理与被发起主会话每轮结束兜底转交：未显式回报时转交最终回复前 400 字。"""
        if self.runtime_kind != "native":
            return
        deferred_question = getattr(self, "_turn_deferred_input_question", None)
        wrap_up_recap = getattr(self, "_turn_wrap_up_recap", None)
        if not final_text.strip() and not deferred_question and not wrap_up_recap:
            return
        manager = getattr(self, "_checkpoint_manager", None)
        if manager is None:
            return
        if (
            self.session_type == "sub"
            and self.parent_id
            and self.runtime_scope == "interactive"
            and not self.workflow_id
            and self._on_node_complete is None
        ):
            if reported_to_parent or not final_text.strip():
                return
            try:
                await manager.route_message(
                    from_session_id=self.session_id,
                    to_session_id=self.parent_id,
                    content=f"[子Agent 本轮结束] {final_text[:_NATIVE_FALLBACK_MAX_CHARS]}",
                )
            except Exception:
                self._logger.warning("子会话 %s 的结束轮次兜底路由失败", self.session_id, exc_info=True)
            return

        if (
            self.session_type == "main"
            and self.origin_session_id
            and source == f"agent:{self.origin_session_id}"
        ):
            if reported_to_origin:
                return
            if deferred_question:
                title_part = f"「{self.display_title[:60]}」" if self.display_title else " "
                notify_content = f"[会话 {self.session_id}{title_part}等待用户回答] {deferred_question}"
            elif wrap_up_recap:
                title_part = f"「{self.display_title[:60]}」" if self.display_title else " "
                tail = final_text.strip()
                body = f"{wrap_up_recap} {tail[:_NATIVE_FALLBACK_MAX_CHARS]}" if tail else wrap_up_recap
                notify_content = f"[会话 {self.session_id}{title_part}本轮结束] {body}"
            else:
                if not final_text.strip():
                    return
                title_part = f"「{self.display_title[:60]}」" if self.display_title else ""
                notify_content = f"[会话 {self.session_id}{title_part} 本轮结束] {final_text[:_NATIVE_FALLBACK_MAX_CHARS]}"
            try:
                await manager.route_message(
                    from_session_id=self.session_id,
                    to_session_id=self.origin_session_id,
                    content=notify_content,
                )
            except Exception:
                self._logger.warning("被发起会话 %s 的结束轮次通知失败", self.session_id, exc_info=True)

    async def _fail_closed_on_recoverable_interrupt(
        self,
        error: Exception,
        event_callback: Callable[[dict], Awaitable[None]] | None,
    ) -> None:
        """Mark a workflow sub-session as error so completion callbacks keep the cause."""
        reason = workflow_interrupt_public_message(error)
        self._record_terminal_error(error)
        if self.last_error is not None:
            self.last_error["message"] = reason
        self.status = "error"
        await self._rollback_on_error(sanitize_pairs=True)
        if event_callback:
            try:
                await event_callback(self._terminal_error_event(reason))
            except Exception:
                pass

    def _note_moderation_failure(
        self,
        error: BaseException,
        streamed_model_parts: list[str],
    ) -> None:
        """记住结构化审查结果，并丢掉这次中断产生的半截助手输出。"""
        from src.core.moderation_recovery import (
            is_moderation_transport_error,
            observe_moderation_recovery,
        )

        observed = observe_moderation_recovery(error)
        if observed is not None:
            self.moderation_recovery = observed
        if observed is None and not is_moderation_transport_error(error):
            if not isinstance(error, ContentFilterFinishReasonError):
                return
        self._discard_streamed_partial(streamed_model_parts)

    def _discard_streamed_partial(self, streamed_model_parts: list[str]) -> None:
        """删除与本次中断流完全相同、且尚未形成工具调用的助手消息。"""
        partial = "".join(streamed_model_parts)
        if not partial:
            return
        if self.record:
            last = self.record[-1]
            if (
                isinstance(last, dict)
                and last.get("type") == "assistant"
                and last.get("content") == partial
                and not last.get("tool_calls")
            ):
                self.record.pop()
        if self.lc_messages and isinstance(self.lc_messages[-1], AIMessage):
            last_message = self.lc_messages[-1]
            if (
                not getattr(last_message, "tool_calls", None)
                and message_content_text(last_message.content) == partial
            ):
                self.lc_messages.pop()

    def _record_terminal_error(self, error: Exception) -> str:
        """Persist one user-safe terminal error and return its display message."""
        from src.extension_api import CliRuntimeError

        if not isinstance(error, CliRuntimeError) and getattr(error, "code", None) in {
            "tool_timeout", "input_not_received", "context_window_exceeded",
        }:
            message = (str(error) if error.code != "tool_timeout" else
                       "同步工具等待超时，等待实际执行退出后才能继续")
            self.last_error = {"code": error.code, "message": message,
                               "occurred_at": datetime.now(timezone.utc).isoformat()}
            return message
        from src.core.model_manager import get_model_manager
        from src.core.provider_errors import present_session_error
        from src.session_runtime.errors import quota_reset_fields

        provider_config = None
        if self.model_id and ":" in self.model_id:
            provider_id = self.model_id.split(":", 1)[0]
            try:
                provider_config = get_model_manager().get_provider(provider_id)
            except (OSError, TypeError, ValueError):
                provider_config = None

        presented = present_session_error(error, provider_config)
        self.last_error = {
            "code": presented.code,
            "message": presented.message,
            "occurred_at": datetime.now(timezone.utc).isoformat(),
        }
        self.last_error.update(quota_reset_fields(error))
        if presented.provider_error_code:
            self.last_error["provider_error_code"] = presented.provider_error_code
        return presented.message

    def _turn_failures_apply(self) -> bool:
        """Native turns get markers, except interactive Main without checkpoints."""
        if self.runtime_kind != "native":
            return False
        return not (
            self._supports_interactive_main_recovery()
            and not (checkpoint_enabled(self) and self._checkpoint_graph_builder is not None)
        )

    def _turn_failure_event_fields(self) -> dict[str, Any]:
        """Marker list for a terminal error event; absent where markers do not apply."""
        if not self._turn_failures_apply():
            return {}
        return {"turn_failures": deepcopy(self.turn_failures)}

    def _checkpoint_turn_message_id(self, turn_id: str | None) -> str | None:
        """The visible user message whose input receipt started this checkpoint turn."""
        if not isinstance(turn_id, str) or not turn_id:
            return None
        from src.agent.input_receipt import parse_input_receipt

        for entry in reversed(self.record):
            if (isinstance(entry, dict) and is_turn_start_entry(entry) and is_visible_to_frontend(entry)
                    and (parse_input_receipt(entry.get("input_receipt")) or {}).get("turn_id") == turn_id):
                message_id = entry.get("id")
                return message_id if isinstance(message_id, str) and message_id else None
        return None

    def _turn_failure_message_id(self) -> str | None:
        entry = getattr(self, "_invocation_input_entry", None)
        if isinstance(entry, dict):
            message_id = entry.get("id")
            return message_id if isinstance(message_id, str) and message_id else None
        # A checkpoint resume appends no input; its turn is found by turn_id.
        return self._checkpoint_turn_message_id(self._resumed_checkpoint_turn_id)

    def _turn_failure_error(self) -> dict[str, str | None] | None:
        last_error = self.last_error if isinstance(self.last_error, dict) else {}
        message = last_error.get("message") if isinstance(last_error.get("message"), str) else None
        code = last_error.get("code")
        if not isinstance(code, str) or not code:
            return None
        return {"code": code, "message": message}

    async def _record_turn_failure(self, error: BaseException) -> None:
        """Mark this turn's user message after a terminal failure; the only writer of markers.

        Call once per failure, after rollback or checkpoint projection and before
        the terminal error event, so that event, chain_end and snapshots all read
        the updated list. Nothing is recorded when the user stopped the turn, the
        input was not received, or the user message is no longer visible.
        """
        from src.agent.input_receipt import InputNotReceivedError, unaccepted_input
        from src.agent.session_state import MAX_TURN_FAILURES

        if not self._turn_failures_apply() or self._abort_requested:
            return
        if isinstance(error, InputNotReceivedError):
            return
        message_id = self._turn_failure_message_id()
        if message_id is None:
            return
        index = next((position for position, entry in enumerate(self.record)
                      if isinstance(entry, dict) and entry.get("id") == message_id
                      and is_turn_start_entry(entry) and is_visible_to_frontend(entry)), None)
        if index is None or unaccepted_input(self.record[index]):
            return
        tool_started = self._turn_failure_tool_started
        for entry in self.record[index + 1:]:
            if not isinstance(entry, dict) or is_turn_start_entry(entry):
                break
            if entry.get("type") == "tool":
                tool_started = True
                break
        marker = {
            "failure_id": uuid4().hex,
            "message_id": message_id,
            "error": self._turn_failure_error(),
            "tool_started": tool_started,
            "failed_at": datetime.now(timezone.utc).isoformat(),
        }
        kept = [item for item in self.turn_failures if item.get("message_id") != message_id]
        self.turn_failures = [*kept, marker][-MAX_TURN_FAILURES:]
        self.updated_at = marker["failed_at"]
        await self.async_save(force=True)

    async def _clear_resumed_turn_failure(self) -> None:
        """Drop the resumed turn's marker after the same checkpoint resume completed."""
        message_id = self._checkpoint_turn_message_id(self._resumed_checkpoint_turn_id)
        if message_id is None:
            return
        kept = [item for item in self.turn_failures if item.get("message_id") != message_id]
        if len(kept) == len(self.turn_failures):
            return
        self.turn_failures = kept
        self.updated_at = datetime.now(timezone.utc).isoformat()
        await self.async_save(force=True)

    async def _clear_completed_resumed_turn_failure(self) -> None:
        """After a resumed graph run returns, clear the marker only if the turn completed."""
        # A stop, an early interruption or a new tool wait leaves the turn unfinished.
        if self._abort_requested or self._turn_interrupted or self.pending_tool_resolutions:
            return
        await self._clear_resumed_turn_failure()

    def _terminal_error_event(self, error_message: str, **extra: Any) -> dict[str, Any]:
        """Build a public terminal error event without raw provider payloads."""
        event: dict[str, Any] = {
            "type": "error",
            "session_id": self.session_id,
            "message": error_message,
            "terminal": True,
            "messages": self._visible_record(),
        }
        provider_error_code = None
        if isinstance(self.last_error, dict):
            provider_error_code = self.last_error.get("provider_error_code")
            event["code"] = self.last_error.get("code", "session_failed")
            if "resets_at" in self.last_error:
                event["resets_at"] = self.last_error["resets_at"]
        if isinstance(provider_error_code, str) and provider_error_code:
            event["provider_error_code"] = provider_error_code
        event.update(extra)
        return event

    async def _rollback_on_error(
        self,
        *,
        rollback_record: bool = True,
        sanitize_pairs: bool = False,
        sync_snapshot: bool = True,
    ) -> None:
        """
        统一的错误路径清理方法。

        Args:
            rollback_record: 是否同步回滚 self.record 中的末尾用户消息
            sanitize_pairs: 是否清理悬空的 tool_calls/tool 配对
            sync_snapshot: 是否同步上下文快照
        """
        if self._starting_follow_up is not None:
            await self._settle_starting_follow_up()
            return
        if checkpoint_enabled(self) and self.session_checkpoint and not self._abort_requested:
            await self.refresh_checkpoint_projection(allow_active=True)
            return
        if self._abort_requested:
            await self.abandon_checkpoint()
            if self.follow_ups_taken:
                return  # Preserve the exact history until storage can be read.
        if self.lc_messages and is_turn_start_message(self.lc_messages[-1]):
            self.lc_messages.pop()
        if rollback_record and self.record and is_turn_start_entry(self.record[-1]):
            self.record.pop()
        if sanitize_pairs:
            self.lc_messages = _sanitize_tool_pairs(self.lc_messages)
        if sync_snapshot:
            self._sync_context_snapshot()
        self.updated_at = datetime.now(timezone.utc).isoformat()
        await self.async_save()
