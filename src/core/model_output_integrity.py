"""Reject a completed model message before the graph routes or finishes it.

Transport failures never reach this check. A missing finish field is not
truncation: compatible clients often omit it. Only finish values that the
installed OpenAI and Anthropic adapters actually put on ``response_metadata``
count as incomplete or abnormal. The message and its usage stay unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping

from langchain_core.messages import AIMessage

_VISIBLE_BLOCK_TYPES = frozenset({"text", "text_delta", "output_text"})
# Chat completions finish_reason, including max_tokens used by compatible
# gateways. Official OpenAI values that mean a normal stop stay out of this map.
_FINISH_KIND = {
    "length": "truncated",
    "max_tokens": "truncated",
    "content_filter": "abnormal",
}
# Anthropic stop_reason. pause_turn, end_turn, stop_sequence and tool_use do
# not mean the reply was cut off.
_STOP_KIND = {
    "max_tokens": "truncated",
    "model_context_window_exceeded": "truncated",
    "refusal": "abnormal",
}
# OpenAI Responses incomplete_details.reason and terminal status.
_INCOMPLETE_KIND = {
    "max_output_tokens": "truncated",
    "content_filter": "abnormal",
}
_STATUS_KIND = {
    "incomplete": "truncated",
    "failed": "abnormal",
    "cancelled": "abnormal",
}
_SAFE_MESSAGES = {
    "model_output_empty": "模型没有产生可用答复。",
    "model_output_truncated": "模型输出不完整，本轮无法继续。",
    "model_output_abnormal": "模型输出异常结束，本轮无法继续。",
    "model_output_invalid_tool_call": "模型的工具调用无法执行，本轮无法继续。",
}


class ModelOutputIntegrityError(RuntimeError):
    """The model reply must not be routed or presented as a completed answer."""

    def __init__(self, code: str):
        if code not in _SAFE_MESSAGES:
            code = "model_output_abnormal"
        self.code = code
        super().__init__(_SAFE_MESSAGES[code])


def visible_output_text(content: object) -> str:
    """Return user-visible text. Reasoning and tool blocks do not count."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return str(content).strip()

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        block_type, text = _block_fields(block)
        if block_type in _VISIBLE_BLOCK_TYPES and isinstance(text, str):
            parts.append(text)
    return "".join(parts).strip()


def require_routable_model_output(response: object) -> None:
    """Raise when this reply must not continue to tools or a normal completion.

    Valid tool calls still pass, including an empty visible body. Malformed
    calls that the adapter left in ``invalid_tool_calls`` do not count as
    those tool calls and are not turned into a successful answer. Explicit
    truncation or abnormal finish fails even when some text or a tool call
    is present, because that output is incomplete.
    """
    if not isinstance(response, AIMessage):
        return

    kind = _finish_kind(getattr(response, "response_metadata", None))
    if kind == "truncated":
        raise ModelOutputIntegrityError("model_output_truncated")
    if kind == "abnormal":
        raise ModelOutputIntegrityError("model_output_abnormal")
    if _calls(response, "tool_calls"):
        return
    if _calls(response, "invalid_tool_calls"):
        raise ModelOutputIntegrityError("model_output_invalid_tool_call")
    if not visible_output_text(response.content):
        raise ModelOutputIntegrityError("model_output_empty")


def _calls(response: AIMessage, field: str) -> bool:
    calls = getattr(response, field, None)
    return isinstance(calls, list) and len(calls) > 0


def _finish_kind(metadata: object) -> str | None:
    data = _mapping(metadata)
    if data is None:
        return None

    finish = _token_kind(data.get("finish_reason"), _FINISH_KIND)
    if finish is not None:
        return finish
    stop = _token_kind(data.get("stop_reason"), _STOP_KIND)
    if stop is not None:
        return stop

    incomplete = _mapping(data.get("incomplete_details"))
    if incomplete is not None:
        reason = _token_kind(incomplete.get("reason"), _INCOMPLETE_KIND)
        if reason is not None:
            return reason
    return _token_kind(data.get("status"), _STATUS_KIND)


def _token_kind(value: object, kinds: dict[str, str]) -> str | None:
    if not isinstance(value, str):
        return None
    return kinds.get(value.strip())


def _mapping(value: object) -> dict | None:
    if isinstance(value, Mapping):
        return dict(value)
    return None


def _block_fields(block: object) -> tuple[str, object]:
    if isinstance(block, Mapping):
        return str(block.get("type") or ""), block.get("text")
    return str(getattr(block, "type", "") or ""), getattr(block, "text", None)
