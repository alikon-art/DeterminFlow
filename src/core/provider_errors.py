"""User-safe presentation for model Provider failures."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

from src.core.tool_failures import TOOL_FAILURE_MESSAGES, tool_failure_code
from src.session_runtime.errors import quota_message, quota_reset_fields, runtime_error_fields


PROVIDER_ERROR_CODES = frozenset(
    {
        "quota_exhausted",
        "rate_limited",
        "authentication_failed",
        "model_unavailable",
        "bad_request",
        "service_unavailable",
        "unknown",
    }
)
PUBLIC_PROVIDER_ERROR_CODES = frozenset(
    {
        "provider_quota_exhausted",
        "provider_model_unavailable",
        "provider_auth_failed",
        "provider_permission_denied",
        "provider_bad_request",
    }
)

_DEFAULT_PROVIDER_MESSAGES = {
    "quota_exhausted": "模型额度或余额不足",
    "rate_limited": "模型请求过于频繁，请稍后再试",
    "authentication_failed": "模型服务凭据无效",
    "model_unavailable": "当前账号不能使用该模型，换一个模型后再发送",
    "bad_request": "模型请求被拒绝",
    "service_unavailable": "模型服务暂时不可用，请稍后再试",
    "unknown": "模型调用失败，请稍后再试",
}
# 403 与 401 同属 authentication_failed，但凭据本身可能有效，默认句要分开。
_PERMISSION_DENIED_MESSAGE = "模型服务拒绝访问"

_QUOTA_CODES = {
    "balance_insufficient",
    "billing_hard_limit_reached",
    "credit_balance_too_low",
    "insufficient_balance",
    "insufficient_quota",
    "insufficient_user_quota",
    "pre_consume_token_quota_failed",
    "public_credential_quota_exceeded",
    "quota_exhausted",
}
_RATE_LIMIT_CODES = {
    "rate_limit_exceeded",
    "rate_limited",
    "too_many_requests",
}
_AUTHENTICATION_CODES = {
    "authentication_error",
    "authentication_failed",
    "invalid_api_key",
    "permission_denied",
    "unauthorized",
}
_AUTH_ONLY_CODES = {
    "authentication_error",
    "authentication_failed",
    "invalid_api_key",
    "unauthorized",
}
_PERMISSION_CODES = {
    "permission_denied",
    "forbidden",
}
_MODEL_UNAVAILABLE_CODES = {
    "invalid_model",
    "invalidmodel",
    "model_does_not_exist",
    "modeldoesnotexist",
    "model_not_available",
    "modelnotavailable",
    "model_not_found",
    "modelnotfound",
    "model_not_supported",
    "modelnotsupported",
    "model_unavailable",
    "provider_model_unavailable",
    "unknown_model",
    "unknownmodel",
    "unsupported_model",
    "unsupportedmodel",
    "usage_not_included",
    "usagenotincluded",
}
_MODEL_UNAVAILABLE_PHRASES = (
    "model_not_found",
    "model not found",
    "model_not_supported",
    "model is not supported",
    "unsupported model",
    "unsupported_model",
    "model_not_available",
    "model not available",
    "model is not available",
    "unknown model",
    "unknown_model",
    "model does not exist",
    "model_does_not_exist",
    "模型不存在",
    "不支持该模型",
    "不支持此模型",
    "模型不可用",
    "不能使用该模型",
)
# New API 令牌的模型名单不含所请求的模型；句中不带“任何”，不会匹配整个令牌都没有模型的情况。
_TOKEN_MODEL_ACCESS_PHRASES = (
    "该令牌无权访问模型",
    "this token has no access to model",
    "該令牌無權存取模型",
)
_MODEL_WORD_PATTERN = re.compile(r"\bmodel\b")
_MODEL_UNAVAILABLE_PATTERN = re.compile(
    r"\bmodel\b.{0,80}\b(does not exist|not found|not supported|not available|unavailable|unsupported)\b"
)
_BAD_REQUEST_CODES = {
    "bad_request",
    "invalid_request",
    "invalid_request_error",
}
_SERVICE_CODES = {
    "api_connection_error",
    "internal_server_error",
    "overloaded_error",
    "request_timeout",
    "service_unavailable",
    "timeout",
}
_TRANSIENT_EXCEPTION_NAMES = frozenset(
    {
        "apiconnectionerror",
        "apitimeouterror",
        "internalservererror",
        "modelinvocationtimeout",
        "ratelimiterror",
        "serviceunavailable",
        "serviceunavailableerror",
    }
)

_PROVIDER_EXCEPTION_NAMES = {
    "apiconnectionerror",
    "apistatuserror",
    "apitimeouterror",
    "authenticationerror",
    "badrequesterror",
    "internalservererror",
    "modelconfigurationnotavailableerror",
    "modelcredentialnotconfigurederror",
    "modelinvocationtimeout",
    "notfounderror",
    "permissiondeniederror",
    "ratelimiterror",
}


@dataclass(frozen=True)
class PresentedError:
    code: str
    message: str
    provider_error_code: str | None = None


def normalize_provider_error_messages(value: Any) -> dict[str, str]:
    """Validate the optional Provider-owned error presentation mapping."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("error_messages must be an object")

    normalized: dict[str, str] = {}
    for raw_code, raw_message in value.items():
        code = str(raw_code or "").strip()
        if code not in PROVIDER_ERROR_CODES:
            raise ValueError(f"Unsupported provider error message code: {raw_code}")
        if not isinstance(raw_message, str):
            raise ValueError(f"Provider error message {code} must be a string")
        message = raw_message.strip()
        if not message or len(message) > 200:
            raise ValueError(
                f"Provider error message {code} must contain 1-200 characters"
            )
        normalized[code] = message
    return normalized


_MAX_UPSTREAM_MESSAGES = 32
_MAX_UPSTREAM_CODE_CHARS = 64


def _normalize_upstream_code(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def normalize_upstream_error_messages(value: Any) -> dict[str, str]:
    """Validate Provider-owned copy keyed by the relay's own error code."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("upstream_error_messages must be an object")
    if len(value) > _MAX_UPSTREAM_MESSAGES:
        raise ValueError(
            f"upstream_error_messages must contain at most {_MAX_UPSTREAM_MESSAGES} entries"
        )

    normalized: dict[str, str] = {}
    for raw_code, raw_message in value.items():
        code = _normalize_upstream_code(raw_code) if isinstance(raw_code, str) else ""
        if not code or len(code) > _MAX_UPSTREAM_CODE_CHARS:
            raise ValueError(
                f"Upstream error code must contain 1-{_MAX_UPSTREAM_CODE_CHARS} characters"
            )
        if not isinstance(raw_message, str):
            raise ValueError(f"Upstream error message {code} must be a string")
        message = raw_message.strip()
        if not message or len(message) > 200:
            raise ValueError(
                f"Upstream error message {code} must contain 1-200 characters"
            )
        normalized[code] = message
    return normalized


_TRANSIENT_PRESENTED_CODES = frozenset(
    {
        "rate_limited",
        "service_unavailable",
        "unknown",
        "session_failed",
    }
)


def _positive_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        return None
    return result


def _format_retry_elapsed(seconds: float) -> str:
    rounded = max(1, round(seconds))
    if rounded < 60:
        return f"{rounded} 秒"
    return f"{max(1, round(rounded / 60))} 分钟"


def _format_retry_after(seconds: float) -> str:
    ceiled = max(1, math.ceil(seconds))
    if ceiled < 60:
        return f"{ceiled} 秒"
    return f"{max(1, math.ceil(ceiled / 60))} 分钟"


def _apply_retry_presentation(message: str, code: str, error: Exception) -> str:
    """对临时类展示码附带自动重试时长或可再试时间；永久错误保持不变。"""
    if code not in _TRANSIENT_PRESENTED_CODES:
        return message
    elapsed = _positive_finite_float(getattr(error, "model_retry_elapsed_seconds", None))
    retry_after = _positive_finite_float(getattr(error, "retry_after", None))
    if elapsed is None and retry_after is None:
        return message
    stem = message[:-len("，请稍后再试")] if message.endswith("，请稍后再试") else message
    parts = [stem] if stem else []
    if elapsed is not None:
        parts.append(f"已自动重试 {_format_retry_elapsed(elapsed)}")
    if retry_after is not None:
        parts.append(f"约 {_format_retry_after(retry_after)}后可再试")
    return "，".join(parts)


def present_session_error(
    error: Exception,
    provider_config: dict[str, Any] | None = None,
) -> PresentedError:
    """Return a safe error for persistence and user-facing session surfaces."""
    runtime_error = runtime_error_fields(error)
    if runtime_error is not None:
        return PresentedError(**runtime_error)
    tool_code = tool_failure_code(error)
    if tool_code is not None:
        return PresentedError(code=tool_code, message=TOOL_FAILURE_MESSAGES[tool_code])
    provider_error_code = classify_provider_error_code(error)
    code = classify_provider_error(error)
    if code is None:
        return PresentedError(
            code="session_failed",
            message=_apply_retry_presentation("会话运行失败，请稍后再试", "session_failed", error),
            provider_error_code=provider_error_code,
        )

    messages: dict[str, str] = {}
    upstream_messages: dict[str, str] = {}
    if provider_config:
        try:
            messages = normalize_provider_error_messages(
                provider_config.get("error_messages")
            )
        except ValueError:
            messages = {}
        try:
            upstream_messages = normalize_upstream_error_messages(
                provider_config.get("upstream_error_messages")
            )
        except ValueError:
            upstream_messages = {}
    default_message = _DEFAULT_PROVIDER_MESSAGES[code]
    if code == "authentication_failed" and provider_error_code == "provider_permission_denied":
        default_message = _PERMISSION_DENIED_MESSAGE
    base_message = quota_message(
        upstream_messages.get(_extract_error_code(error))
        or messages.get(code)
        or default_message,
        quota_reset_fields(error),
    )
    return PresentedError(
        code=code,
        message=_apply_retry_presentation(base_message, code, error),
        provider_error_code=provider_error_code,
    )


def classify_provider_error_code(error: Exception) -> str | None:
    """Return a public provider failure code without raw upstream messages."""
    raw_code = _extract_error_code(error)
    status_code = _extract_status_code(error)
    exception_name = type(error).__name__.lower()
    message = str(error).lower()

    if raw_code in _QUOTA_CODES or _contains_any(
        message,
        (
            "insufficient balance",
            "insufficient quota",
            "insufficient_user_quota",
            "public credential quota exceeded",
            "subscription quota insufficient",
            "余额不足",
            "额度不足",
        ),
    ):
        return "provider_quota_exhausted"
    if _is_model_unavailable_error(
        error,
        raw_code=raw_code,
        status_code=status_code,
        exception_name=exception_name,
        message=message,
    ):
        return "provider_model_unavailable"
    if (
        exception_name == "badrequesterror"
        or status_code == 400
        or raw_code in _BAD_REQUEST_CODES
    ):
        return "provider_bad_request"
    if (
        exception_name
        in {
            "authenticationerror",
            "modelcredentialnotconfigurederror",
        }
        or status_code == 401
        or raw_code in _AUTH_ONLY_CODES
    ):
        return "provider_auth_failed"
    if (
        exception_name == "permissiondeniederror"
        or status_code == 403
        or raw_code in _PERMISSION_CODES
    ):
        return "provider_permission_denied"
    return None


def is_permanent_provider_error(error: Exception) -> bool:
    """Quota, auth, permission, bad-request, and task budget failures must not be retried."""
    from src.core.task_execution_budget import (
        is_task_execution_budget_non_retryable_error,
    )

    if is_task_execution_budget_non_retryable_error(error):
        return True
    return classify_provider_error_code(error) in PUBLIC_PROVIDER_ERROR_CODES


def classify_provider_error(error: Exception) -> str | None:
    """Normalize SDK and relay signals without exposing their raw messages."""
    if not _is_provider_error(error):
        return None

    raw_code = _extract_error_code(error)
    status_code = _extract_status_code(error)
    exception_name = type(error).__name__.lower()
    message = str(error).lower()

    if raw_code in _QUOTA_CODES or _contains_any(
        message,
        (
            "insufficient balance",
            "insufficient quota",
            "public credential quota exceeded",
            "subscription quota insufficient",
            "余额不足",
            "额度不足",
        ),
    ):
        return "quota_exhausted"
    if _is_model_unavailable_error(
        error,
        raw_code=raw_code,
        status_code=status_code,
        exception_name=exception_name,
        message=message,
    ):
        return "model_unavailable"
    if (
        exception_name == "badrequesterror"
        or status_code == 400
        or raw_code in _BAD_REQUEST_CODES
    ):
        return "bad_request"
    if (
        raw_code in _RATE_LIMIT_CODES
        or exception_name == "ratelimiterror"
        or status_code == 429
        or _contains_any(message, ("rate limit", "too many requests", "请求过于频繁"))
    ):
        return "rate_limited"
    # 只改展示类别：下游产品按公开代码映射自己的文案，所以 classify_provider_error_code
    # 对这种失败仍返回 provider_permission_denied。
    if (
        status_code == 403 or exception_name == "permissiondeniederror"
    ) and _contains_any(_error_text(error, message), _TOKEN_MODEL_ACCESS_PHRASES):
        return "model_unavailable"
    if (
        raw_code in _AUTHENTICATION_CODES
        or exception_name
        in {
            "authenticationerror",
            "modelcredentialnotconfigurederror",
            "permissiondeniederror",
        }
        or status_code in {401, 403}
        or _contains_any(message, ("invalid api key", "authentication failed", "unauthorized"))
    ):
        return "authentication_failed"
    if (
        raw_code in _SERVICE_CODES
        or exception_name
        in {
            "apiconnectionerror",
            "apitimeouterror",
            "internalservererror",
            "modelinvocationtimeout",
        }
        or (status_code is not None and status_code >= 500)
        or _contains_any(
            message,
            ("service unavailable", "connection error", "timed out", "timeout"),
        )
    ):
        return "service_unavailable"
    return "unknown"


def _is_provider_error(error: Exception) -> bool:
    if getattr(error, "llm_provider_usage_status", None):
        return True
    if getattr(error, "provider_error", False) is True:
        # 委托运行时把厂商失败按 code/status_code 归一化后自报为 Provider 错误。
        return True
    exception_type = type(error)
    module = exception_type.__module__.lower()
    name = exception_type.__name__.lower()
    return (
        module.startswith(
            ("openai", "anthropic", "langchain_openai", "langchain_anthropic")
        )
        or module == "src.core.llm_client"
        or name in _PROVIDER_EXCEPTION_NAMES
    )


def _extract_error_code(error: Exception) -> str:
    candidates: list[Any] = [getattr(error, "code", None)]
    for body in _error_bodies(error):
        candidates.append(body.get("code"))
        nested = body.get("error")
        if isinstance(nested, dict):
            candidates.append(nested.get("code"))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return _normalize_upstream_code(candidate)
    return ""


def _extract_status_code(error: Exception) -> int | None:
    candidates = [
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ]
    for body in _error_bodies(error):
        candidates.append(body.get("status"))
        nested = body.get("error")
        if isinstance(nested, dict):
            candidates.append(nested.get("status"))
    for candidate in candidates:
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            return candidate
    return None


def _error_bodies(error: Exception) -> list[dict[str, Any]]:
    bodies: list[dict[str, Any]] = []
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        bodies.append(body)
    response = getattr(error, "response", None)
    if response is not None:
        try:
            response_body = response.json()
        except (AttributeError, TypeError, ValueError):
            response_body = None
        if isinstance(response_body, dict):
            bodies.append(response_body)
    return bodies


def _is_transient_provider_signal(
    *,
    raw_code: str,
    status_code: int | None,
    exception_name: str,
) -> bool:
    return (
        status_code == 429
        or (status_code is not None and status_code >= 500)
        or raw_code in _RATE_LIMIT_CODES
        or raw_code in _SERVICE_CODES
        or exception_name in _TRANSIENT_EXCEPTION_NAMES
    )


def _is_model_unavailable_error(
    error: Exception,
    *,
    raw_code: str,
    status_code: int | None,
    exception_name: str,
    message: str,
) -> bool:
    if _is_transient_provider_signal(
        raw_code=raw_code,
        status_code=status_code,
        exception_name=exception_name,
    ):
        return False
    if raw_code in _MODEL_UNAVAILABLE_CODES:
        return True
    if status_code == 404 or exception_name == "notfounderror":
        return _has_model_reference(error, _error_text(error, message))
    if status_code == 400 or exception_name == "badrequesterror":
        text = _error_text(error, message)
        return _contains_any(text, _MODEL_UNAVAILABLE_PHRASES) or bool(
            _MODEL_UNAVAILABLE_PATTERN.search(text)
        )
    return False


def _error_text(error: Exception, message: str) -> str:
    parts = [message]
    for body in _error_bodies(error):
        top_msg = body.get("message")
        if isinstance(top_msg, str) and top_msg.strip():
            parts.append(top_msg.lower())
        nested = body.get("error")
        if isinstance(nested, dict):
            nested_msg = nested.get("message")
            if isinstance(nested_msg, str) and nested_msg.strip():
                parts.append(nested_msg.lower())
    return " ".join(parts)


def _has_model_reference(error: Exception, text: str) -> bool:
    for body in _error_bodies(error):
        if body.get("param") == "model":
            return True
        nested = body.get("error")
        if isinstance(nested, dict) and nested.get("param") == "model":
            return True
    return bool(_MODEL_WORD_PATTERN.search(text)) or "模型" in text


def _contains_any(value: str, needles: tuple[str, ...]) -> bool:
    return any(needle in value for needle in needles)
