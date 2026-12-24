"""委托运行时在会话 API、流式事件和持久化中的公开错误。"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, get_args

from src.extension_api import CliProviderError, CliQuotaExhausted, CliRuntimeError
from src.extension_api.session_runtime import SubscriptionQuotaStatus, SubscriptionQuotaWindow

RUNTIME_ERROR_MESSAGES = {
    "session_failed": "会话运行失败，请稍后再试",
    "execution_limit": "会话已达到执行轮次上限",
    "runtime_unavailable": "会话运行时暂不可用",
}
_QUOTA_STATUSES = frozenset(get_args(SubscriptionQuotaStatus))
_QUOTA_WINDOWS = frozenset(get_args(SubscriptionQuotaWindow))


class RuntimeUnavailableError(CliRuntimeError):
    """由 Core 提供面向用户的不可用原因。"""

    code = "runtime_unavailable"


def runtime_error_fields(error: BaseException) -> dict[str, str] | None:
    if not isinstance(error, CliRuntimeError) or isinstance(error, CliProviderError):
        return None
    code = error.code if isinstance(error.code, str) and error.code in RUNTIME_ERROR_MESSAGES else "session_failed"
    message = str(error) if isinstance(error, RuntimeUnavailableError) else RUNTIME_ERROR_MESSAGES[code]
    return {"code": code, "message": message}


def quota_reset_fields(value: Any) -> dict[str, Any]:
    """只透传额度窗口时间，避免把厂商文本当成额度状态。"""
    if isinstance(value, CliQuotaExhausted):
        resets_at = value.resets_at
    elif isinstance(value, dict) and value.get("code") in ("quota_exhausted", "provider_quota_exhausted"):
        resets_at = value.get("resets_at")
    else:
        return {}
    return {"resets_at": resets_at} if _reset_time(resets_at) is not None else {}


def _reset_time(value: Any) -> datetime | None:
    try:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return datetime.fromtimestamp(value, tz=timezone.utc)
        if isinstance(value, str) and len(value) <= 64:
            return datetime.fromisoformat(value)
    except (ValueError, OverflowError, OSError):
        pass
    return None


def quota_message(message: str, metadata: dict) -> str:
    resets_at = _reset_time(metadata.get("resets_at"))
    return f"{message}，窗口重置时间 {resets_at.isoformat()}" if resets_at is not None else message


def subscription_quota_fields(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    fields = quota_reset_fields({"code": "quota_exhausted", "resets_at": value.get("resets_at")})
    status = value.get("status")
    if isinstance(status, str) and status in _QUOTA_STATUSES:
        fields["status"] = status
    window = value.get("rate_limit_type")
    if isinstance(window, str) and window in _QUOTA_WINDOWS:
        fields["rate_limit_type"] = window
    return fields


def session_runtime_failure(error: CliRuntimeError, *, creating: bool = False) -> dict[str, Any]:
    from src.core.provider_errors import present_session_error

    presented = present_session_error(error)
    return {
        "success": False, **({"session_id": ""} if creating else {}), "error": presented.code,
        "code": presented.code, "message": presented.message, **quota_reset_fields(error),
        **({"provider_error_code": presented.provider_error_code} if presented.provider_error_code else {}),
    }
