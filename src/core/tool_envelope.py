"""Model-visible tool result envelope; see docs/tool-results.md."""
from __future__ import annotations

import json
import re
from typing import Any

ERROR_CODES = frozenset({
    "invalid_argument", "not_found", "already_exists", "failed_precondition", "aborted",
    "permission_denied", "resource_exhausted", "deadline_exceeded", "unavailable",
    "cancelled", "internal",
})
RETRY_ACTIONS = frozenset({"fix_arguments", "refresh_first", "retry_later", "ask_user", "stop"})
USER_DECISION_STATUSES = frozenset({"declined", "revision_requested", "expired"})
_REASON = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def tool_failure(
    code: str,
    reason: str,
    message: str,
    retry: str,
    *,
    fix: dict[str, Any] | None = None,
    state: dict[str, Any] | None = None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    if code not in ERROR_CODES or retry not in RETRY_ACTIONS or not _REASON.match(reason):
        raise ValueError(f"invalid tool failure: {code}/{reason}/{retry}")
    error: dict[str, Any] = {"code": code, "reason": reason, "message": message, "retry": retry}
    if fix:
        error["fix"] = fix
    if state:
        error["state"] = state
    if trace_id:
        error["trace_id"] = trace_id
    return {"ok": False, "error": error}


def tool_failure_content(code: str, reason: str, message: str, retry: str, **extra: Any) -> str:
    return json.dumps(tool_failure(code, reason, message, retry, **extra), ensure_ascii=False)


def result_object(value: Any) -> dict[str, Any] | None:
    """Decode a tool result into its JSON object."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    return value if isinstance(value, dict) else None


def result_outcome(value: Any) -> str | None:
    """Return failed/cancelled for envelope outcomes, or None when the native status decides."""
    result = result_object(value)
    if result is None:
        return None
    error = result.get("error")
    if result.get("ok") is False:
        return "cancelled" if isinstance(error, dict) and error.get("code") == "cancelled" else "failed"
    if result.get("ok") is True:
        return "cancelled" if result.get("status") in USER_DECISION_STATUSES else None
    # Results outside the envelope (text, or tools not yet migrated): an error object is a failure.
    return "failed" if "ok" not in result and isinstance(error, dict) and error else None


def failure_identity(value: Any) -> tuple[str, str] | None:
    """(code, reason) of a failure envelope."""
    result = result_object(value)
    if result is None or result.get("ok") is not False or not isinstance(result.get("error"), dict):
        return None
    code, reason = result["error"].get("code"), result["error"].get("reason")
    return (code, reason) if isinstance(code, str) and isinstance(reason, str) else None
