"""Workflow-node handling for one gateway moderation recovery.

The gateway owns eligibility, channel choice, and keyword fallback. Core only
stores the minimal one-time source and, on the next automatic node retry,
sends it as request headers beside the existing workflow fingerprint.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

RECOVERY_SOURCE_HEADER = "X-Newapi-Recovery-Source"
RECOVERY_REASON_HEADER = "X-Newapi-Recovery-Reason"
RECOVERY_REASON = "upstream_moderation"
UPSTREAM_MODERATION_CODE = "upstream_moderation"
MODERATION_RECOVERY_DENIED = "moderation_recovery_denied"
UPSTREAM_PUBLIC_MESSAGE = "AI 生成遇到内容审查错误（upstream_moderation）"
DENIED_PUBLIC_MESSAGE = "内容审查恢复请求被拒绝（moderation_recovery_denied）"

_SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MODERATION_CODES = frozenset({UPSTREAM_MODERATION_CODE, MODERATION_RECOVERY_DENIED})
_PHASES = frozenset({"pending", "submitted", "completed"})
_HOOK_FLAG = "_determinflow_moderation_retry_suppression"
_MAX_ERROR_BODY_BYTES = 65_536


def is_moderation_transport_error(error: BaseException | None) -> bool:
    """Structured moderation responses and recovery denials are not transport-retried."""
    if error is None:
        return False
    code = getattr(error, "code", None)
    if isinstance(code, str) and code.strip() in _MODERATION_CODES:
        return True
    return any(_payload_has_moderation_code(payload) for payload in _error_payloads(error))


def public_moderation_message(error: BaseException | None) -> str | None:
    """Return a stable failure sentence that does not include recovery metadata."""
    if error is None or not is_moderation_transport_error(error):
        return None
    if _has_denial_code(error):
        return DENIED_PUBLIC_MESSAGE
    return UPSTREAM_PUBLIC_MESSAGE


def observe_moderation_recovery(error: BaseException | None) -> dict[str, Any] | None:
    """Return minimal recovery state, or None when metadata must not change routing.

    A denial is terminal even without a source id. An upstream moderation record
    is kept only when version, source id, and both flags are well formed.
    Malformed metadata does not authorize a recovery request.
    """
    if error is None:
        return None
    if _has_denial_code(error):
        return _denial_record()
    for payload in _error_payloads(error):
        observed = _upstream_record(payload)
        if observed is not None:
            return observed
    return None


def normalize_persisted_recovery(value: Any) -> dict[str, Any]:
    """Keep only a valid minimal record. Anything else becomes an empty mapping."""
    if not isinstance(value, dict):
        return {}
    reason = value.get("reason")
    phase = value.get("phase")
    version = value.get("version")
    eligible = value.get("eligible")
    fallback_used = value.get("fallback_used")
    terminal = value.get("terminal")
    source = value.get("source_request_id")
    if type(version) is not int or version != 1:
        return {}
    if reason not in {UPSTREAM_MODERATION_CODE, MODERATION_RECOVERY_DENIED}:
        return {}
    if phase not in _PHASES:
        return {}
    if type(eligible) is not bool or type(fallback_used) is not bool or type(terminal) is not bool:
        return {}
    if not isinstance(source, str):
        return {}
    if source == "":
        if reason != MODERATION_RECOVERY_DENIED:
            return {}
    elif _SOURCE_ID_RE.fullmatch(source) is None:
        return {}
    return {
        "version": 1,
        "reason": reason,
        "source_request_id": source,
        "eligible": eligible,
        "fallback_used": fallback_used,
        "terminal": terminal,
        "phase": phase,
    }


def recovery_blocks_automatic_retry(recovery: Any) -> bool:
    """Stop ordinary automatic retries after an ineligible, used, or submitted recovery."""
    normalized = normalize_persisted_recovery(recovery)
    if not normalized:
        return False
    return bool(
        normalized["terminal"]
        or normalized["eligible"] is False
        or normalized["fallback_used"] is True
        or normalized["phase"] == "submitted"
    )


def automatic_retry_blocked_by_moderation(state: Any) -> bool:
    """The node and any nested child attempt can forbid another ordinary retry."""
    if recovery_blocks_automatic_retry(getattr(state, "moderation_recovery", None)):
        return True
    children = getattr(state, "child_states", None)
    if not isinstance(children, dict):
        return False
    return any(automatic_retry_blocked_by_moderation(child) for child in children.values())


def submittable_recovery(recovery: Any) -> dict[str, Any] | None:
    """Return the pending eligible record that may be sent once, otherwise None."""
    normalized = normalize_persisted_recovery(recovery)
    if not normalized:
        return None
    if normalized["phase"] != "pending" or normalized["terminal"]:
        return None
    if normalized["reason"] != UPSTREAM_MODERATION_CODE:
        return None
    if normalized["eligible"] is not True or normalized["fallback_used"] is not False:
        return None
    if _SOURCE_ID_RE.fullmatch(normalized["source_request_id"]) is None:
        return None
    return normalized


def mark_recovery_submitted(recovery: Any) -> dict[str, Any] | None:
    """Move a pending recovery to the submitted phase without copying extra fields."""
    pending = submittable_recovery(recovery)
    if pending is None:
        return None
    submitted = dict(pending)
    submitted["phase"] = "submitted"
    return submitted


def settle_node_recovery(
    existing: Any,
    observed: Any,
    *,
    submitted: bool,
    success: bool,
) -> dict[str, Any]:
    """Decide the minimal record stored for this attempt.

    A recovery submission that fails stays terminal and keeps the original
    source id. A later moderation payload cannot authorize another recovery.
    """
    current = normalize_persisted_recovery(existing)
    seen = normalize_persisted_recovery(observed)
    if success:
        if submitted and current:
            completed = dict(current)
            completed["phase"] = "completed"
            completed["terminal"] = False
            return completed
        return {}
    if submitted:
        reason = MODERATION_RECOVERY_DENIED if seen.get("reason") == MODERATION_RECOVERY_DENIED else (
            current.get("reason") or UPSTREAM_MODERATION_CODE
        )
        return {
            "version": 1,
            "reason": reason,
            "source_request_id": current.get("source_request_id") or "",
            "eligible": False,
            "fallback_used": bool(
                seen.get("fallback_used") is True or current.get("fallback_used") is True
            ),
            "terminal": True,
            "phase": "submitted",
        }
    if seen:
        return seen
    if recovery_blocks_automatic_retry(current):
        return current
    return {}


def apply_submitted_recovery_headers(
    kwargs: dict[str, Any],
    recovery: Any,
    *,
    fingerprint_present: bool,
) -> bool:
    """Send headers for a pending record or for the attempt already marked submitted."""
    normalized = normalize_persisted_recovery(recovery)
    if not fingerprint_present or not normalized:
        return False
    if normalized["phase"] not in {"pending", "submitted"}:
        return False
    if normalized["terminal"] or normalized["eligible"] is not True or normalized["fallback_used"] is not False:
        return False
    if normalized["reason"] != UPSTREAM_MODERATION_CODE:
        return False
    if _SOURCE_ID_RE.fullmatch(normalized["source_request_id"]) is None:
        return False
    headers = dict(kwargs.get("default_headers") or {})
    headers[RECOVERY_SOURCE_HEADER] = normalized["source_request_id"]
    headers[RECOVERY_REASON_HEADER] = RECOVERY_REASON
    kwargs["default_headers"] = headers
    kwargs["max_retries"] = 0
    return True


def payload_suppresses_sdk_retry(payload: Any) -> bool:
    """HTTP error bodies with these codes must not be retried by the provider SDK."""
    return _payload_has_moderation_code(payload)


def install_moderation_retry_hook(http: Any, responses: list) -> None:
    """Add one response hook that marks moderation HTTP errors as non-retriable."""
    if any(getattr(item, _HOOK_FLAG, False) for item in responses):
        return
    hook = (
        _async_suppress_sdk_retry
        if isinstance(http, httpx.AsyncClient)
        else _suppress_sdk_retry
    )
    responses.append(hook)


def _denial_record() -> dict[str, Any]:
    return {
        "version": 1,
        "reason": MODERATION_RECOVERY_DENIED,
        "source_request_id": "",
        "eligible": False,
        "fallback_used": False,
        "terminal": True,
        "phase": "submitted",
    }


def _upstream_record(payload: dict[str, Any]) -> dict[str, Any] | None:
    if _code_of(payload) != UPSTREAM_MODERATION_CODE:
        return None
    recovery = payload.get("recovery")
    if not isinstance(recovery, dict):
        return None
    version = recovery.get("version")
    source = recovery.get("source_request_id")
    eligible = recovery.get("eligible")
    fallback_used = recovery.get("fallback_used")
    if type(version) is not int or version != 1:
        return None
    if not isinstance(source, str) or _SOURCE_ID_RE.fullmatch(source) is None:
        return None
    if type(eligible) is not bool or type(fallback_used) is not bool:
        return None
    terminal = (not eligible) or fallback_used
    return {
        "version": 1,
        "reason": UPSTREAM_MODERATION_CODE,
        "source_request_id": source,
        "eligible": eligible,
        "fallback_used": fallback_used,
        "terminal": terminal,
        "phase": "pending",
    }


def _has_denial_code(error: BaseException) -> bool:
    code = getattr(error, "code", None)
    if isinstance(code, str) and code.strip() == MODERATION_RECOVERY_DENIED:
        return True
    return any(
        _code_of(payload) == MODERATION_RECOVERY_DENIED
        or (
            isinstance(payload.get("error"), dict)
            and _code_of(payload["error"]) == MODERATION_RECOVERY_DENIED
        )
        for payload in _error_payloads(error)
    )


def _payload_has_moderation_code(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    if _code_of(payload) in _MODERATION_CODES:
        return True
    nested = payload.get("error")
    return isinstance(nested, dict) and _code_of(nested) in _MODERATION_CODES


def _code_of(payload: dict[str, Any]) -> str:
    for key in ("code", "type"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _error_payloads(error: BaseException) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    body = getattr(error, "body", None)
    _push_payload(payloads, body)
    response = getattr(error, "response", None)
    if response is not None:
        try:
            parsed = response.json()
        except Exception:
            parsed = None
        _push_payload(payloads, parsed)
    return payloads


def _push_payload(payloads: list[dict[str, Any]], value: Any) -> None:
    if not isinstance(value, dict):
        return
    payloads.append(value)
    nested = value.get("error")
    if isinstance(nested, dict):
        payloads.append(nested)


def _should_inspect_error_response(response: httpx.Response) -> bool:
    if response.status_code < 400:
        return False
    content_type = response.headers.get("content-type", "")
    if "text/event-stream" in content_type.lower():
        return False
    length = response.headers.get("content-length")
    if isinstance(length, str) and length.isdigit() and int(length) > _MAX_ERROR_BODY_BYTES:
        return False
    return True


def _mark_sdk_retry(response: httpx.Response, payload: Any) -> None:
    if payload_suppresses_sdk_retry(payload):
        response.headers["x-should-retry"] = "false"


def _suppress_sdk_retry(response: httpx.Response) -> None:
    if not _should_inspect_error_response(response):
        return
    try:
        response.read()
        _mark_sdk_retry(response, response.json())
    except Exception:
        return


async def _async_suppress_sdk_retry(response: httpx.Response) -> None:
    if not _should_inspect_error_response(response):
        return
    try:
        await response.aread()
        _mark_sdk_retry(response, response.json())
    except Exception:
        return


_suppress_sdk_retry._determinflow_moderation_retry_suppression = True  # type: ignore[attr-defined]
_async_suppress_sdk_retry._determinflow_moderation_retry_suppression = True  # type: ignore[attr-defined]
