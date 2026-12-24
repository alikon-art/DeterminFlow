"""Fixed public categories for known tool transport and resolution failures."""
from __future__ import annotations


TOOL_FAILURE_MESSAGES = {
    "tool_authorization_failed": "工具调用授权失败",
    "tool_request_timeout": "工具请求超时，执行结果尚未确认",
    "tool_resolution_conflict": "工具结果与当前待处理批次不一致",
}


class ToolAuthorizationFailed(RuntimeError):
    code = "tool_authorization_failed"


class ToolRequestTimeout(RuntimeError):
    code = "tool_request_timeout"


class ToolResolutionConflict(ValueError):
    code = "tool_resolution_conflict"


def _iter_failure_code(error: BaseException, seen: set[int]) -> str | None:
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ToolAuthorizationFailed, ToolRequestTimeout, ToolResolutionConflict)):
            return current.code
        if isinstance(current, BaseExceptionGroup):
            for member in current.exceptions:
                code = _iter_failure_code(member, seen)
                if code is not None:
                    return code
        current = current.__cause__ or current.__context__
    return None


def tool_failure_code(error: BaseException) -> str | None:
    """Recognize typed failures, without reading upstream text or HTTP payloads."""
    return _iter_failure_code(error, set())
