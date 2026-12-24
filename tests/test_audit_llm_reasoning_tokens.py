"""Input estimation must count reasoning that Core actually sends upstream."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.core.llm_client import _patched_convert_message_to_dict
from src.core.token_count import count_request, count_text


def test_request_estimate_includes_reasoning_replayed_during_tool_continuation():
    """Streaming reasoning is retained in additional_kwargs and replayed on wire.

    A same-model tool continuation sends all that reasoning, yet count_message
    only reads content and tool fields. Context and hard budget estimates stay
    unchanged even when a long reasoning prefix is added to the real request.
    Locations: src/core/token_count.py:count_message and
    src/core/llm_client.py:_patched_convert_message_to_dict.
    """
    reasoning = "需要核对人物动机、前章伏笔和章节时间线。" * 50
    question = HumanMessage(content="继续第一章。")
    call = AIMessage(content="", tool_calls=[{
        "id": "call_read", "name": "read_chapter", "args": {"chapter": 1},
    }])
    reasoned_call = call.model_copy(update={"additional_kwargs": {"reasoning_content": reasoning}})
    result = ToolMessage(content="第一章内容", tool_call_id="call_read")
    wire = _patched_convert_message_to_dict(reasoned_call)
    assert wire["reasoning_content"] == reasoning

    base = count_request([question, call, result])
    with_reasoning = count_request([question, reasoned_call, result])
    assert with_reasoning >= base + count_text(reasoning), "Replayed input reasoning must consume tokens"
