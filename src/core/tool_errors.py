"""Safe validation feedback and turn-local recovery for tool calls."""

import json
import math
import re
from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from src.core.turn_inputs import is_turn_start_message, is_steer_message
from langgraph.prebuilt.tool_node import ToolInvocationError
from pydantic import ValidationError

from src.core.tool_envelope import failure_identity, tool_failure_content


def safe_error_message(message: str) -> str:
    """Retain business text without inline credentials or Python tracebacks."""
    message = message.split("Traceback (most recent call last):", 1)[0].rstrip()
    message = re.sub(r"\b(authorization\s*[:=]\s*)(?:Bearer|Basic)\s+\S+", r"\1[REDACTED]", message, flags=re.I)
    message = re.sub(r"\bsk-[A-Za-z0-9_-]+", "[REDACTED]", message)
    return re.sub(r"\b((?:api[_-]?key|access[_-]?token|token|password|secret|authorization)\s*[:=]\s*)[^\s,;]+",
                  r"\1[REDACTED]", message, flags=re.I)


def safe_error_details(details: dict) -> dict:
    """Keep JSON business context; effect and recovery proofs belong to Core."""
    controls = {"code", "status", "status_code", "http_status", "ok", "state", "no_effect", "known_no_effect",
                "receipt", "rejection_receipt", "authority", "binding_digest", "args_digest",
                "retryable", "recoverability", "allowed_actions", "scope", "trace_id"}
    private = {"input", "inputs", "arguments", "ctx", "raw_error", "headers", "grant", "credentials", "credential",
               "authorization", "api_key", "access_token", "token", "password", "secret",
               "cookie", "cookies", "traceback", "stack", "stacktrace", "stack_trace", "exception",
               "prompt", "model_prompt", "model_context", "request", "request_body", "request_headers",
               "body", "payload", "sql", "invocation_grant", "raw_provider_error", "diagnostics",
               "refresh_token", "api_secret", "password_hash"}
    missing = object()

    def clean(value, ancestors):
        if isinstance(value, str):
            return safe_error_message(value)
        if type(value) is float:
            return value if math.isfinite(value) else missing
        if value is None or type(value) in (bool, int):
            return value
        if not isinstance(value, (dict, list, tuple)) or id(value) in ancestors:
            return missing
        ancestors = ancestors | {id(value)}
        if isinstance(value, dict):
            result = {}
            for key, child in value.items():
                if not isinstance(key, str) or key.lower().replace("-", "_") in private:
                    continue
                item = clean(child, ancestors)
                if item is not missing:
                    result[key] = item
            return result
        return [item for child in value if (item := clean(child, ancestors)) is not missing]

    return clean({key: value for key, value in details.items()
                  if isinstance(key, str) and key.lower().replace("-", "_") not in controls}, set())


_STOP_RESULTS = {
    "tool_round_limit": ("resource_exhausted", "tool_round_limit",
                         "本轮工具调用已达上限，后续查询或操作未执行。您可以继续发送消息。"),
    "tool_recovery_stopped": ("cancelled", "recovery_stopped",
                              "连续出现相同参数错误，后续操作未执行。已完成的结果保留。"),
    "tool_call_interrupted": ("cancelled", "interrupted", "工具调用已停止，未收到完整执行结果。"),
    "tool_call_cancelled": ("cancelled", "interrupted", "工具调用已停止，未收到完整执行结果。"),
    "tool_call_incomplete": ("internal", "tool_call_incomplete", "工具调用已停止，未收到完整执行结果。"),
}


def stopped_call_content(stop_code: str) -> str:
    """Envelope for a call Core settled without executing or without receiving its result."""
    code, reason, message = _STOP_RESULTS.get(stop_code, _STOP_RESULTS["tool_call_incomplete"])
    return tool_failure_content(code, reason, message, "stop")


_TYPE_NAMES = {"int": "整数", "float": "数字", "decimal": "数字", "string": "字符串", "bool": "布尔值",
               "list": "数组", "tuple": "数组", "set": "数组", "dict": "对象", "model": "对象"}
_RANGE_TEXT = (("ge", "≥ {}"), ("gt", "> {}"), ("le", "≤ {}"), ("lt", "< {}"), ("multiple_of", "{} 的倍数"))


def _field_problem(detail: dict[str, Any]) -> dict[str, Any]:
    """Map one validator error to fix.fields without echoing input or arbitrary ctx."""
    kind = str(detail.get("type") or "")
    ctx = detail.get("ctx") or {}

    def number(key):
        value = ctx.get(key)
        return value if type(value) is int or type(value) is float and math.isfinite(value) else None

    if kind == "missing":
        return {"problem": "missing"}
    if kind == "extra_forbidden":
        return {"problem": "not_allowed", "expected": "不支持该参数"}
    if kind.endswith(("_type", "_parsing")):
        name = _TYPE_NAMES.get(kind.rsplit("_", 1)[0])
        return {"problem": "invalid_type", **({"expected": name} if name else {})}
    if kind in {"literal_error", "enum"} and isinstance(ctx.get("expected"), str):
        return {"problem": "not_allowed", "expected": safe_error_message(ctx["expected"])[:200]}
    ranges = [template.format(value) for key, template in _RANGE_TEXT if (value := number(key)) is not None]
    if ranges:
        return {"problem": "out_of_range", "expected": "，".join(ranges)}
    lengths = [f"{label} {value}" for key, label in (("min_length", "至少"), ("max_length", "最多"))
               if (value := number(key)) is not None]
    if lengths:
        return {"problem": "invalid_value", "expected": "长度" + "，".join(lengths)}
    return {"problem": "invalid_value", "expected": safe_error_message(str(detail.get("msg") or ""))[:200]}


def _validation_error_details(
    error: ValidationError | ToolInvocationError,
) -> list[dict[str, Any]]:
    if isinstance(error, ToolInvocationError):
        if error.filtered_errors is not None:
            details = list(error.filtered_errors)
            # The pinned ToolNode drops model-level validator errors with an
            # empty location. Recover those reasons, not injected field errors.
            if isinstance(error.source, ValidationError):
                roots = {(item.get("type"), item.get("msg")) for item in details if not item.get("loc")}
                details.extend(item for item in error.source.errors() if not item.get("loc")
                               and (item.get("type"), item.get("msg")) not in roots)
            return details
        source = error.source
        if isinstance(source, ValidationError):
            return list(source.errors())
        raise TypeError("ToolInvocationError source is not a ValidationError")
    if isinstance(error, ValidationError):
        return list(error.errors())
    raise TypeError("validation feedback requires a validation error")


def validation_error_content(error: ValidationError | ToolInvocationError) -> str:
    """Report each failing field path and rule; never the rejected input."""
    fields: list[dict[str, Any]] = []
    general: list[str] = []
    for detail in _validation_error_details(error):
        location = [safe_error_message(part) if isinstance(part, str) else str(part)
                    for part in detail.get("loc", ()) if isinstance(part, (str, int))]
        if location:
            fields.append({"name": ".".join(location), **_field_problem(detail)})
        else:
            general.append(safe_error_message(str(detail.get("msg") or "")))
    # A validator's business reason is the most useful sentence, so it leads verbatim.
    parts = [item for item in dict.fromkeys(general) if item]
    if fields:
        parts.append("工具参数未通过校验：" + "、".join(dict.fromkeys(item["name"] for item in fields)) + " 需要修正。")
    message = "；".join(parts) or "工具参数未通过校验。"
    return tool_failure_content(
        "invalid_argument", "arguments_invalid", message[:200], "fix_arguments",
        fix={"fields": fields} if fields else None,
    )


def handle_tool_validation_error(error: Exception) -> str:
    """Return field-safe validation feedback; re-raise runtime and control errors.

    LangGraph's awrap_tool_call wrapper catch-all delivers any execute()
    exception to this handler. Only invocation validation becomes model
    feedback; runtime errors keep their original propagate / safe-fail
    semantics and must not be classified as argument validation.
    """
    if isinstance(error, ToolInvocationError):
        return validation_error_content(error)
    raise error


def repeats_invalid_call(messages: list, calls: list[dict]) -> bool:
    """Recognize only this turn's failed validation, never earlier/business errors."""
    previous_calls: dict[str, dict] = {}
    failed: list[dict] = []
    for message in messages:
        if is_turn_start_message(message):
            previous_calls.clear()
            failed.clear()
        elif isinstance(message, AIMessage):
            previous_calls.update({call["id"]: call for call in message.tool_calls})
        elif isinstance(message, ToolMessage) and message.status == "error":
            try:
                payload = json.loads(message.content)
            except (TypeError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            if failure_identity(payload) == ("invalid_argument", "arguments_invalid"):
                call = previous_calls.get(message.tool_call_id)
                if call:
                    failed.append(call)
    def signature(call: dict) -> tuple[str, str]:
        return call.get("name", ""), json.dumps(call.get("args"), sort_keys=True)

    failed_signatures = {signature(call) for call in failed}
    return any(signature(call) in failed_signatures for call in calls)


def repeated_invalid_tool_result(messages: list, call: dict) -> ToolMessage | None:
    """Reject only the repeated call; independent calls keep their normal lifecycle."""
    if not repeats_invalid_call(messages, [call]):
        return None
    return ToolMessage(
        content=tool_failure_content(
            "invalid_argument", "repeated_invalid_call",
            "该调用重复使用了未通过校验的参数，未再次执行。"
            "不要重复相同参数；其他独立调用仍按各自结果处理。根据已有结果回答，明确未完成的部分。",
            "stop",
        ),
        tool_call_id=call["id"], name=call["name"], status="error",
    )


def last_batch_repeated_invalid(messages: list) -> bool:
    """An entirely blocked batch gets one answer-only round instead of spinning."""
    results: dict[str, ToolMessage] = {}
    for message in reversed(messages):
        if is_steer_message(message):
            continue
        if isinstance(message, ToolMessage):
            results[message.tool_call_id] = message
            continue
        if not isinstance(message, AIMessage) or not message.tool_calls:
            return False
        if {call["id"] for call in message.tool_calls} != set(results):
            return False
        for result in results.values():
            if result.status != "error":
                return False
            try:
                payload = json.loads(result.content)
            except (TypeError, ValueError):
                return False
            if not isinstance(payload, dict):
                return False
            if failure_identity(payload) != ("invalid_argument", "repeated_invalid_call"):
                return False
        return True
    return False


def stopped_tool_response(response: AIMessage, code: str) -> list:
    """Preserve the model call and pair every skipped call with a truthful result."""
    reason = _STOP_RESULTS[code][2]
    return [
        response,
        *[
            ToolMessage(
                content=stopped_call_content(code),
                tool_call_id=call["id"], name=call["name"], status="error",
            )
            for call in response.tool_calls
        ],
        AIMessage(content=reason),
    ]
