"""Invocation-local stream closure; no persisted state or delivery retry."""
from __future__ import annotations

from copy import deepcopy
import logging

from src.core.provider_errors import PROVIDER_ERROR_CODES, PUBLIC_PROVIDER_ERROR_CODES
from src.core.tool_failures import TOOL_FAILURE_MESSAGES, tool_failure_code
from src.core.utils import is_visible_to_frontend
from src.session_runtime.errors import RUNTIME_ERROR_MESSAGES, quota_message, quota_reset_fields, runtime_error_fields

logger = logging.getLogger(__name__)
OUTCOMES = frozenset({"completed", "failed", "cancelled", "pending"})
SESSION_STATUSES = frozenset({
    "running", "streaming", "completed", "error", "cancelled", "stopped",
    "waiting", "awaiting_tool_resolution",
})
ERROR_MESSAGES = {
    **TOOL_FAILURE_MESSAGES,
    **RUNTIME_ERROR_MESSAGES,
    "event_callback_failed": "会话事件传递失败，请稍后再试",
    "tool_timeout": "同步工具等待超时，等待实际执行退出后才能继续",
    "input_not_received": "本次输入未被接收，需要重新发送",
    "checkpoint_unavailable": "会话检查点存储暂不可用",
    "content_filter": "生成内容被安全审查拦截",
    "content_safety": "模型请求被安全审查拦截",
    "quota_exhausted": "模型额度或余额不足",
    "rate_limited": "模型请求过于频繁，请稍后再试",
    "authentication_failed": "模型服务凭据无效",
    "model_unavailable": "当前账号不能使用该模型，换一个模型后再发送",
    "bad_request": "模型请求被拒绝",
    "service_unavailable": "模型服务暂时不可用，请稍后再试",
    "unknown": "模型调用失败，请稍后再试",
    "provider_quota_exhausted": "模型额度或余额不足",
    "provider_model_unavailable": "当前账号不能使用该模型，换一个模型后再发送",
    "provider_auth_failed": "模型服务凭据无效",
    "provider_permission_denied": "模型服务拒绝访问",
    "provider_bad_request": "模型请求被拒绝",
}
# 这些代码的文字由 present_session_error 写好，可以直接给用户看；其余代码只用上面的固定句子。
_CARRIED_MESSAGE_CODES = PROVIDER_ERROR_CODES | PUBLIC_PROVIDER_ERROR_CODES
_CARRIED_MESSAGE_MAX_CHARS = 400


def _carried_message(code: str, metadata: dict) -> str | None:
    message = metadata.get("message")
    if (code in _CARRIED_MESSAGE_CODES and isinstance(message, str)
            and message.strip() and len(message) <= _CARRIED_MESSAGE_MAX_CHARS):
        return message
    return None


def public_stream_error(code: str | None = None, *, metadata: dict | None = None) -> dict:
    code = code if isinstance(code, str) and code in ERROR_MESSAGES else "session_failed"
    metadata = metadata or {}
    message = ERROR_MESSAGES[code]
    if code == "runtime_unavailable" and isinstance(metadata.get("message"), str) and metadata["message"]:
        message = metadata["message"]
    quota = quota_reset_fields({**metadata, "code": code})
    carried = _carried_message(code, metadata)
    if code == "quota_exhausted":
        provider_fields = {"provider_error_code": "provider_quota_exhausted"} if (
            metadata.get("provider_error_code") == "provider_quota_exhausted"
            or metadata.get("code") == "provider_quota_exhausted"
        ) else {}
        return {"code": code, "message": carried or quota_message(message, quota), **provider_fields, **quota}
    return {"code": code, "message": carried or message}


def stream_end_fields(event: dict) -> dict:
    """Only approved optional fields cross a terminal adapter."""
    result = {}
    if event.get("outcome") in OUTCOMES:
        result["outcome"] = event["outcome"]
    if event.get("session_status") in SESSION_STATUSES:
        result["session_status"] = event["session_status"]
    error = event.get("error")
    if isinstance(error, dict):
        result["error"] = public_stream_error(error.get("code"), metadata=error)
    return result


class EventCallbackError(RuntimeError):
    """An event sink failed before invocation cleanup."""


class InvocationEvents:
    """One object per acquired invocation lock, discarded on scope exit."""

    def __init__(self, callback, *, delegated=False):
        self.callback = callback
        self.delegated = delegated
        self.outcome = None
        self.error = None
        self.callback_failed = False
        self.end_attempted = False
        self.retrying_failure_id: str | None = None

    def _public_error(self, metadata: dict) -> dict:
        code = metadata.get("provider_error_code") or metadata.get("code")
        # 委托轮次沿用 Session API 的额度码，原生流保留 Provider 错误码。
        if self.delegated and code == "provider_quota_exhausted":
            code = "quota_exhausted"
        # 非供应商异常也可能带 provider_error_code，它的文字说的是会话失败，不能放到供应商代码名下。
        category = metadata.get("code")
        is_provider_failure = isinstance(category, str) and category in PROVIDER_ERROR_CODES
        if code != "runtime_unavailable" and not is_provider_failure:
            metadata = {key: value for key, value in metadata.items() if key != "message"}
        return public_stream_error(code, metadata=metadata)

    def fail(self, error: BaseException) -> None:
        """Retain known pre-graph failures without changing the session state."""
        self.outcome = "failed"
        runtime_error = runtime_error_fields(error)
        if runtime_error is not None:
            if self.error is None or runtime_error["code"] == "runtime_unavailable":
                self.error = runtime_error
            return
        code = tool_failure_code(error)
        if code is not None:
            self.error = self.error or public_stream_error(code)

    async def __call__(self, event: dict) -> None:
        event_type = event.get("type")
        if (
            event_type == "stream_start"
            and self.retrying_failure_id is not None
            and "retrying_failure_id" not in event
        ):
            event = {**event, "retrying_failure_id": self.retrying_failure_id}
        if event_type == "stream_end":
            fields = stream_end_fields(event)
            if fields.get("outcome") in {"failed", "cancelled"}:
                self.outcome = fields["outcome"]
            self.error = fields.get("error") or self.error
            return
        if event_type == "error" and event.get("terminal") is not False:
            self.outcome = "failed"
            self.error = self.error or self._public_error(event)
        try:
            await self.callback(event)
        except Exception as exc:
            already_failed = self.callback_failed
            self.callback_failed = True
            self.outcome = "failed"
            self.error = self.error or public_stream_error("event_callback_failed")
            logger.warning("Invocation callback failed type=%s", type(exc).__name__)
            # Error/tool settlement must not interrupt rollback or tool pairing.
            if not already_failed and event_type not in {"error", "tool_end"}:
                raise EventCallbackError("Invocation callback failed") from exc

    async def finish(self, session) -> None:
        if self.end_attempted:
            return
        self.end_attempted = True
        outcome = self.outcome
        if session._abort_requested and (self.error or {}).get("code") != "runtime_unavailable":
            outcome = "cancelled"
        if outcome is None:
            outcome = ("failed" if session.status == "error" else
                       "pending" if session.pending_tool_resolutions else "completed")
        event = {"type": "stream_end", "session_id": session.session_id,
                 "outcome": outcome, "session_status": session.status}
        if outcome == "failed":
            last_error = session.last_error or {}
            event["error"] = self.error or self._public_error(last_error)
        try:
            await self.callback(event)
        except Exception as exc:
            # A sink may publish and then raise. Never retry a terminal delivery.
            logger.warning("Invocation end callback failed type=%s", type(exc).__name__)


async def forward_stream_end(bus, session_id: str, session, event: dict) -> None:
    """Each chat terminal is attempted once even if another channel fails."""
    fields = stream_end_fields(event)
    outcome = fields.get("outcome")
    if outcome is None:
        if getattr(session, "_abort_requested", False):
            outcome = "cancelled"
        elif getattr(session, "status", None) == "error":
            outcome = "failed"
        elif getattr(session, "pending_tool_resolutions", None):
            outcome = "pending"
        else:
            outcome = "completed"
    retrying_failure_id = getattr(session, "_retrying_failure_id", None)
    retry_baseline = getattr(session, "_retry_record_baseline", None)
    if (
        isinstance(retrying_failure_id, str)
        and retrying_failure_id
        and outcome == "completed"
        and isinstance(retry_baseline, int)
        and not isinstance(retry_baseline, bool)
        and len(getattr(session, "record", ()) or ()) > retry_baseline
    ):
        failed_turns = getattr(session, "failed_turns", None)
        if isinstance(failed_turns, list):
            session.failed_turns = [
                item for item in failed_turns
                if not (isinstance(item, dict) and item.get("failure_id") == retrying_failure_id)
            ]
    chain_end = {"type": "chain_end", "session_id": session_id,
                 "messages": [m for m in session.record if is_visible_to_frontend(m)],
                 "failed_turns": deepcopy(getattr(session, "failed_turns", []) or []),
                 "turn_failures": deepcopy(getattr(session, "turn_failures", []) or []),
                 **fields}
    if session.token_usage:
        chain_end["token_usage"] = session.token_usage
    try:
        await bus.emit_chat({"type": "stream_end", "session_id": session_id, **fields})
    finally:
        try:
            await bus.emit_chat(chain_end)
        finally:
            from src.core.user_input_manager import derived_session_status
            derived_status, derived_label = derived_session_status(session)
            status_event = {
                "type": "session_update",
                "action": "status_changed",
                "session_id": session_id,
                "status": derived_status,
            }
            if derived_label is not None:
                status_event["status_label"] = derived_label
            await bus.emit_event(status_event)
