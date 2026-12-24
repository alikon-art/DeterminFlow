"""Model reply integrity at the graph node. Local fake models only."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
from types import SimpleNamespace

import anthropic
import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from openai import APIConnectionError
from pydantic import BaseModel, Field, StrictInt

from src.compression.checker import CompressionStrategy
from src.core.graph_builder import _make_llm_node, build_graph
from src.core.model_call_metering import wrap_llm_with_model_call_metering
from src.core.model_output_integrity import (
    ModelOutputIntegrityError,
    require_routable_model_output,
    visible_output_text,
)
from src.core.model_step_retry import ModelStepRetryPolicy, override_model_retry_runtime
from src.core.openai_usage_adapter import UsageSafeChatOpenAI
from src.session.context import set_session_context
from tests.model_timeout_harness import RecordingMeter, bind_meter

SECRET = "secret-model-fragment"
RAW_ARGS = "{not-json"


class ScriptedModel(BaseChatModel):
    responses: list[AIMessage]
    calls: int = 0
    requests: list[list] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-output-integrity"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append(list(messages))
        response = self.responses[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=response)])


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch):
    bind_meter()
    set_session_context()
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: SimpleNamespace(get_model_info=lambda *_args, **_kwargs: {"maxContextTokens": 100000}),
    )
    monkeypatch.setattr(
        "src.compression.config.get_compression_config_manager",
        lambda: SimpleNamespace(get_reactive_compact_config=lambda: {"maxRetryCount": 5}),
    )
    monkeypatch.setattr(
        "src.compression.checker.get_compression_checker",
        lambda: SimpleNamespace(
            error_check=lambda *_args, **_kwargs: SimpleNamespace(strategy=CompressionStrategy.NONE)
        ),
    )

    class NoCompact:
        def compact_for_request(self, messages, max_context_tokens=None):
            return messages

        def discard_oldest_round(self, messages):
            return messages

    monkeypatch.setattr("src.compression.strategies.micro.MicroCompactStrategy", NoCompact)
    monkeypatch.setattr("src.compression.strategies.reactive.ReactiveCompactStrategy", NoCompact)
    def reject_network(*_args, **_kwargs):
        raise AssertionError("model integrity tests must not open a network socket")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    yield
    bind_meter()
    set_session_context()


def state():
    return {
        "messages": [HumanMessage(content="hello")],
        "session_id": "integrity-test",
        "agent_type": "assistant",
        "remaining_rounds": 3,
        "metadata": {"model_id": "fake:local"},
        "status": "running",
    }


def message(content, **kwargs) -> AIMessage:
    return AIMessage(content=content, **kwargs)


def assert_safe(error: BaseException, *banned: str) -> None:
    text = str(error)
    assert text in {
        "模型没有产生可用答复。",
        "模型输出不完整，本轮无法继续。",
        "模型输出异常结束，本轮无法继续。",
        "模型的工具调用无法执行，本轮无法继续。",
    }
    for item in banned:
        assert item not in text
    assert SECRET not in text
    assert RAW_ARGS not in text


def run_node(model, tools=None):
    node = _make_llm_node(model, tools or [])

    async def call():
        return await node(state())

    return asyncio.run(call())


def openai_chunks(mode: str) -> list[dict]:
    usage = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}
    if mode == "tools":
        return [
            chunk(choices=[{
                "index": 0,
                "delta": {"role": "assistant", "tool_calls": [{
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "lookup", "arguments": ""},
                }]},
                "finish_reason": None,
            }]),
            chunk(choices=[{
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"q\":\"a\"}"}}]},
                "finish_reason": None,
            }]),
            chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], usage=usage),
        ]
    if mode == "stream_invalid":
        return [
            chunk(choices=[{
                "index": 0,
                "delta": {"role": "assistant", "content": "", "tool_calls": [{
                    "index": 0, "id": "call_bad", "type": "function",
                    "function": {"name": "lookup", "arguments": ""},
                }]},
                "finish_reason": None,
            }]),
            chunk(choices=[{
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": RAW_ARGS}}]},
                "finish_reason": None,
            }]),
            chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], usage=usage),
        ]
    if mode == "reasoning":
        return [
            chunk(choices=[{
                "index": 0,
                "delta": {"role": "assistant", "content": "", "reasoning_content": SECRET},
                "finish_reason": None,
            }]),
            chunk(choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage),
        ]
    text = {
        "text": "hello",
        "blank": "",
        "space": " \n\t",
        "length": "partial",
        "content_filter": "partial",
        "max_tokens": "partial",
        "no_finish": "hello",
        "no_finish_blank": "",
        "custom_finish": "hello",
    }[mode]
    finish = {
        "text": "stop",
        "blank": "stop",
        "space": "stop",
        "length": "length",
        "content_filter": "content_filter",
        "max_tokens": "max_tokens",
        "no_finish": None,
        "no_finish_blank": None,
        "custom_finish": "eos",
    }[mode]
    chunks = [chunk(choices=[{
        "index": 0,
        "delta": {"role": "assistant", "content": text},
        "finish_reason": None,
    }])]
    if finish is None:
        chunks.append(chunk(choices=[], usage=usage))
    else:
        chunks.append(chunk(
            choices=[{"index": 0, "delta": {}, "finish_reason": finish}],
            usage=usage,
        ))
    return chunks


def chunk(**extra) -> dict:
    payload = {
        "id": "completion-local",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "fake-local",
    }
    payload.update(extra)
    return payload


def sse(events: list[dict]) -> httpx.Response:
    body = "".join("data: " + json.dumps(item) + "\n\n" for item in events)
    body += "data: [DONE]\n\n"
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        content=body.encode(),
    )


def anthropic_events(mode: str) -> list[dict]:
    start = {
        "type": "message_start",
        "message": {
            "id": "msg_local",
            "type": "message",
            "role": "assistant",
            "model": "fake-local",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 8, "output_tokens": 0},
        },
    }
    events = [start]
    if mode == "tools":
        events += [
            {"type": "content_block_start", "index": 0, "content_block": {
                "type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {},
            }},
            {"type": "content_block_delta", "index": 0, "delta": {
                "type": "input_json_delta", "partial_json": "{\"q\":\"a\"}",
            }},
            {"type": "content_block_stop", "index": 0},
        ]
        stop = "tool_use"
    elif mode == "reasoning":
        events += [
            {"type": "content_block_start", "index": 0, "content_block": {
                "type": "thinking", "thinking": "", "signature": "sig",
            }},
            {"type": "content_block_delta", "index": 0, "delta": {
                "type": "thinking_delta", "thinking": SECRET,
            }},
            {"type": "content_block_stop", "index": 0},
        ]
        stop = "end_turn"
    elif mode == "list":
        events += [
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hello "}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "list"}},
            {"type": "content_block_stop", "index": 1},
        ]
        stop = "end_turn"
    else:
        text = "" if mode == "blank" else "partial" if mode in {
            "max_tokens", "refusal", "model_context_window_exceeded",
        } else "hello"
        events += [
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
            {"type": "content_block_stop", "index": 0},
        ]
        stop = {
            "text": "end_turn",
            "blank": "end_turn",
            "max_tokens": "max_tokens",
            "refusal": "refusal",
            "model_context_window_exceeded": "model_context_window_exceeded",
            "pause_turn": "pause_turn",
            "stop_sequence": "stop_sequence",
            "no_finish": None,
        }[mode]
    delta = {"stop_sequence": None}
    if stop is not None:
        delta["stop_reason"] = stop
    events.append({
        "type": "message_delta",
        "delta": delta,
        "usage": {"input_tokens": 8, "output_tokens": 3},
    })
    events.append({"type": "message_stop"})
    return events


def anthropic_sse(events: list[dict]) -> httpx.Response:
    body = "".join(
        "event: " + item["type"] + "\ndata: " + json.dumps(item) + "\n\n" for item in events
    )
    return httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream"},
        content=body.encode(),
    )


def responses_body(*, status: str, text: str, reason: str | None) -> dict:
    return {
        "id": "resp_local",
        "created_at": 1,
        "model": "fake-local",
        "object": "response",
        "output": [{
            "id": "msg_local",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "status": status,
        "incomplete_details": None if reason is None else {"reason": reason},
        "usage": {
            "input_tokens": 8,
            "input_tokens_details": {"cached_tokens": 1},
            "output_tokens": 3,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 11,
        },
    }


def openai_client(handler, *, streaming: bool = True, responses: bool = False, client_class=ChatOpenAI) -> ChatOpenAI:
    transport = httpx.MockTransport(handler)
    kwargs = {}
    if responses:
        kwargs["use_responses_api"] = True
        streaming = False
    return client_class(
        model="fake-local",
        api_key="local-test-key",
        base_url="https://fixture.invalid/v1",
        http_async_client=httpx.AsyncClient(transport=transport),
        max_retries=0,
        streaming=streaming,
        stream_usage=True,
        **kwargs,
    )


def anthropic_client(handler) -> ChatAnthropic:
    llm = ChatAnthropic(model="fake-local", api_key="local-test-key", max_retries=0, streaming=True)
    llm._async_client = anthropic.AsyncAnthropic(
        api_key="local-test-key",
        base_url="https://fixture.invalid",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    return llm


def expect_code(model, code: str, *banned: str) -> RecordingMeter:
    meter = RecordingMeter()
    bind_meter(meter)
    wrap_llm_with_model_call_metering(model)
    with pytest.raises(ModelOutputIntegrityError) as caught:
        run_node(model)
    assert caught.value.code == code
    assert_safe(caught.value, *banned)
    return meter


def assert_recorded_usage(meter: RecordingMeter, prompt: int | None, completion: int | None) -> None:
    assert len(meter.reports) == 1
    usage = meter.reports[0]
    assert usage.input_tokens == prompt
    assert usage.output_tokens == completion


def test_visible_text_covers_string_list_and_ignores_reasoning():
    assert visible_output_text(" hello ") == "hello"
    assert visible_output_text([
        {"type": "text", "text": "a"},
        {"type": "output_text", "text": "b"},
        {"type": "thinking", "thinking": SECRET, "text": SECRET},
        {"type": "reasoning", "reasoning": SECRET},
        {"type": "redacted_thinking", "data": SECRET},
        {"type": "tool_use", "name": "lookup", "input": {"q": SECRET}},
    ]) == "ab"
    assert visible_output_text(" \n\t") == ""
    assert visible_output_text([{"type": "thinking", "thinking": SECRET}]) == ""


def test_finish_metadata_matrix_leaves_usage_untouched():
    usage = {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
    accepted = [
        message("hello"),
        message([{"type": "text", "text": "hello"}], response_metadata={}),
        message("hello", response_metadata={"finish_reason": "stop"}),
        message("hello", response_metadata={"finish_reason": "eos"}),
        message("hello", response_metadata={"stop_reason": "end_turn"}),
        message("hello", response_metadata={"stop_reason": "pause_turn"}),
        message("hello", response_metadata={"stop_reason": "stop_sequence"}),
        message("hello", response_metadata={"stop_reason": None}),
        message("hello", response_metadata={"status": "completed"}),
        message("", tool_calls=[{"id": "call_1", "name": "lookup", "args": {"q": "a"}}]),
        message(
            "",
            tool_calls=[{"id": "ok", "name": "lookup", "args": {"q": "a"}}],
            invalid_tool_calls=[{"id": "bad", "name": "lookup", "args": RAW_ARGS, "error": RAW_ARGS}],
            response_metadata={"finish_reason": "tool_calls"},
        ),
    ]
    for item in accepted:
        require_routable_model_output(item)

    rejected = [
        ("", {}, "model_output_empty"),
        (" \n", {"finish_reason": "stop"}, "model_output_empty"),
        ([{"type": "thinking", "thinking": SECRET}], {"stop_reason": "end_turn"}, "model_output_empty"),
        ("partial", {"finish_reason": "length"}, "model_output_truncated"),
        ("partial", {"finish_reason": "max_tokens"}, "model_output_truncated"),
        ("partial", {"finish_reason": "content_filter"}, "model_output_abnormal"),
        ("partial", {"stop_reason": "max_tokens"}, "model_output_truncated"),
        ("partial", {"stop_reason": "model_context_window_exceeded"}, "model_output_truncated"),
        ("partial", {"stop_reason": "refusal"}, "model_output_abnormal"),
        ("hello", {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, "model_output_truncated"),
        ("hello", {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}}, "model_output_abnormal"),
        ("hello", {"status": "failed"}, "model_output_abnormal"),
        ("hello", {"status": "cancelled"}, "model_output_abnormal"),
        ("", {"finish_reason": "tool_calls"}, "model_output_invalid_tool_call"),
    ]
    for content, metadata, code in rejected:
        kwargs = {"response_metadata": metadata, "usage_metadata": dict(usage)}
        if code == "model_output_invalid_tool_call":
            kwargs["invalid_tool_calls"] = [{
                "id": "bad", "name": "lookup", "args": RAW_ARGS, "error": f"bad {RAW_ARGS} {SECRET}",
            }]
        item = message(content, **kwargs)
        with pytest.raises(ModelOutputIntegrityError) as caught:
            require_routable_model_output(item)
        assert caught.value.code == code
        assert_safe(caught.value, "partial", "hello", SECRET)
        assert item.usage_metadata["input_tokens"] == 5
        assert item.usage_metadata["output_tokens"] == 2


@pytest.mark.parametrize(("mode", "code"), [
    ("blank", "model_output_empty"),
    ("reasoning", "model_output_empty"),
    ("no_finish_blank", "model_output_empty"),
    ("length", "model_output_truncated"),
    ("content_filter", "model_output_abnormal"),
])
def test_openai_streaming_adapter_rejects_before_routing(mode, code):
    model = openai_client(lambda _request: sse(openai_chunks(mode)))
    meter = expect_code(model, code, "partial", SECRET)
    assert_recorded_usage(meter, 8, 3)


@pytest.mark.parametrize("mode", ["text", "no_finish", "custom_finish", "tools", "stream_invalid"])
def test_openai_streaming_adapter_keeps_routable_replies(mode):
    model = openai_client(lambda _request: sse(openai_chunks(mode)))
    meter = RecordingMeter()
    bind_meter(meter)
    wrap_llm_with_model_call_metering(model)
    result = run_node(model)
    reply = result["messages"][0]
    assert isinstance(reply, AIMessage)
    if mode == "tools":
        assert reply.tool_calls[0]["name"] == "lookup"
        assert reply.tool_calls[0]["args"] == {"q": "a"}
    elif mode == "stream_invalid":
        assert reply.tool_calls and not reply.invalid_tool_calls
    else:
        assert visible_output_text(reply.content) == "hello"
    assert reply.usage_metadata["input_tokens"] == 8
    assert reply.usage_metadata["output_tokens"] == 3
    assert_recorded_usage(meter, 8, 3)


def test_openai_document_invalid_tool_call_is_not_a_successful_answer(caplog):
    requests = []

    def handler(_request):
        requests.append(json.loads(_request.content)["messages"])
        return httpx.Response(200, json={
            "id": "completion-local",
            "object": "chat.completion",
            "created": 1,
            "model": "fake-local",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_bad",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": RAW_ARGS},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11},
        })

    model = openai_client(handler, streaming=False)
    meter = expect_code(model, "model_output_invalid_tool_call", "docs.langchain.com")
    assert len(requests) == 3
    assert [(usage.input_tokens, usage.output_tokens) for usage in meter.reports] == [(8, 3)] * 3
    warnings = [r.message for r in caplog.records if "repair_attempt=" in r.message]
    assert len(warnings) == 3
    for attempt, warning in enumerate(warnings):
        assert f"repair_attempt={attempt}" in warning
        assert "call_bad" in warning


@pytest.mark.parametrize(("mode", "code"), [
    ("blank", "model_output_empty"),
    ("reasoning", "model_output_empty"),
    ("max_tokens", "model_output_truncated"),
    ("model_context_window_exceeded", "model_output_truncated"),
    ("refusal", "model_output_abnormal"),
])
def test_anthropic_streaming_adapter_rejects_explicit_bad_replies(mode, code):
    model = anthropic_client(lambda _request: anthropic_sse(anthropic_events(mode)))
    meter = expect_code(model, code, "partial", SECRET)
    assert_recorded_usage(meter, 8, 3)


@pytest.mark.parametrize("mode", ["text", "list", "tools", "pause_turn", "stop_sequence", "no_finish"])
def test_anthropic_streaming_adapter_keeps_routable_replies(mode):
    model = anthropic_client(lambda _request: anthropic_sse(anthropic_events(mode)))
    result = run_node(model)
    reply = result["messages"][0]
    if mode == "tools":
        assert reply.tool_calls[0]["args"] == {"q": "a"}
        assert visible_output_text(reply.content) == ""
    elif mode == "list":
        assert visible_output_text(reply.content) == "hello list"
    else:
        assert visible_output_text(reply.content) == "hello"


@pytest.mark.parametrize(("status", "reason", "code"), [
    ("incomplete", "max_output_tokens", "model_output_truncated"),
    ("incomplete", "content_filter", "model_output_abnormal"),
    ("failed", None, "model_output_abnormal"),
    ("cancelled", None, "model_output_abnormal"),
])
def test_openai_responses_adapter_rejects_explicit_terminal_status(status, reason, code):
    model = openai_client(
        lambda _request: httpx.Response(200, json=responses_body(status=status, text="hello", reason=reason)),
        responses=True,
    )
    meter = expect_code(model, code, "hello")
    assert_recorded_usage(meter, 8, 3)


def test_openai_responses_adapter_accepts_completed_list_text_without_finish_reason():
    model = openai_client(
        lambda _request: httpx.Response(
            200, json=responses_body(status="completed", text="hello", reason=None),
        ),
        responses=True,
    )
    result = run_node(model)
    reply = result["messages"][0]
    assert visible_output_text(reply.content) == "hello"
    assert reply.response_metadata.get("finish_reason") in {None, ""}
    assert reply.usage_metadata["input_tokens"] == 8
    assert reply.usage_metadata["output_tokens"] == 3


def test_http_cut_stays_a_client_error_and_does_not_invent_usage():
    def handler(_request):
        raise httpx.RemoteProtocolError("peer closed connection")

    model = openai_client(handler)
    meter = RecordingMeter()
    bind_meter(meter)
    wrap_llm_with_model_call_metering(model)
    with pytest.raises(APIConnectionError) as caught:
        run_node(model)
    assert not isinstance(caught.value, ModelOutputIntegrityError)
    assert_recorded_usage(meter, None, None)


def test_missing_usage_is_not_replaced_with_zero_when_the_reply_is_rejected():
    model = ScriptedModel(responses=[message("", usage_metadata=None)])
    meter = RecordingMeter()
    bind_meter(meter)
    wrap_llm_with_model_call_metering(model)
    with pytest.raises(ModelOutputIntegrityError) as caught:
        run_node(model)
    assert caught.value.code == "model_output_empty"
    assert model.calls == 1
    assert_recorded_usage(meter, None, None)


def test_integrity_failure_does_not_retry_or_route_tools():
    invoked = []

    async def lookup(q: str) -> str:
        invoked.append(q)
        return "ok"

    tool = StructuredTool.from_function(coroutine=lookup, name="lookup", description="lookup")
    model = ScriptedModel(responses=[message(
        "",
        tool_calls=[{"id": "call_1", "name": "lookup", "args": {"q": "a"}}],
        response_metadata={"finish_reason": "length"},
        usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
    )])

    async def scenario():
        graph = build_graph(model, [tool]).compile()
        return await graph.ainvoke(state())

    with pytest.raises(ModelOutputIntegrityError) as caught:
        asyncio.run(scenario())
    assert caught.value.code == "model_output_truncated"
    assert invoked == []
    assert model.calls == 1


def test_valid_tool_only_reply_still_runs_the_tool():
    invoked = []

    async def lookup(q: str) -> str:
        invoked.append(q)
        return "found"

    tool = StructuredTool.from_function(coroutine=lookup, name="lookup", description="lookup")
    model = ScriptedModel(responses=[
        message("", tool_calls=[{"id": "call_1", "name": "lookup", "args": {"q": "a"}}]),
        message("done"),
    ])

    async def scenario():
        graph = build_graph(model, [tool]).compile()
        return await graph.ainvoke(state())

    result = asyncio.run(scenario())
    assert invoked == ["a"]
    assert result["messages"][-1].content == "done"


def test_schema_invalid_tool_call_still_uses_the_repair_path():
    class QueryInput(BaseModel):
        limit: StrictInt = Field(ge=1, le=20)

    invoked = []

    async def query(limit: int = 10) -> str:
        invoked.append(limit)
        return "ok"

    tool = StructuredTool.from_function(
        coroutine=query, name="query", description="query", args_schema=QueryInput,
    )
    model = ScriptedModel(responses=[
        message("", tool_calls=[{"id": "bad", "name": "query", "args": {"limit": "bad-value"}}]),
        message("查询未完成。"),
    ])

    async def scenario():
        graph = build_graph(model, [tool]).compile()
        return await graph.ainvoke(state())

    result = asyncio.run(scenario())
    assert invoked == []
    tool_messages = [item for item in result["messages"] if item.type == "tool"]
    assert tool_messages[0].status == "error"
    assert json.loads(tool_messages[0].content)["error"]["reason"] == "arguments_invalid"
    assert "bad-value" not in tool_messages[0].content
    assert result["messages"][-1].content == "查询未完成。"


def test_mixed_invalid_tool_call_does_not_erase_a_valid_call(caplog):
    invoked = []

    async def lookup(q: str) -> str:
        invoked.append(q)
        return "found"

    tool = StructuredTool.from_function(coroutine=lookup, name="lookup", description="lookup")
    original = message(
        "",
        tool_calls=[{"id": "ok", "name": "lookup", "args": {"q": "a"}}],
        invalid_tool_calls=[{"id": "bad", "name": "lookup", "args": RAW_ARGS, "error": SECRET}],
    )
    model = ScriptedModel(responses=[original, message("done")])

    async def scenario():
        graph = build_graph(model, [tool]).compile()
        return await graph.ainvoke(state())

    result = asyncio.run(scenario())
    assert invoked == ["a"]
    assert [item.tool_call_id for item in result["messages"] if item.type == "tool"] == ["ok"]
    assert result["messages"][-1].content == "done"
    assert SECRET not in result["messages"][-1].content
    assert model.calls == 2
    assert "lookup" in caplog.text and RAW_ARGS in caplog.text


def test_repair_feedback_is_request_only_and_only_fixed_tool_runs(caplog):
    caplog.set_level(logging.INFO, logger="src.core.graph_builder")
    invoked = []

    async def lookup(q: str) -> str:
        invoked.append(q)
        return "found"

    tool = StructuredTool.from_function(coroutine=lookup, name="lookup", description="lookup")
    raw = "参" * 500 + "args-tail"
    error = "错" * 300 + "error-tail"
    model = ScriptedModel(responses=[
        message("checking", invalid_tool_calls=[
            {"id": "broken", "name": "lookup", "args": raw, "error": error},
            {"id": "other", "name": "search", "args": RAW_ARGS, "error": None},
        ]),
        message("", tool_calls=[{"id": "fixed", "name": "lookup", "args": {"q": "a"}}]),
        message("done"),
    ])
    result = asyncio.run(build_graph(model, [tool]).compile().ainvoke(state()))
    assert invoked == ["a"]
    assert [m.type for m in result["messages"]] == ["human", "ai", "tool", "ai"]
    assert result["messages"][2].tool_call_id == "fixed"
    assert result["messages"][-1].content == "done"
    assert model.requests[2] == result["messages"][:-1]
    replay, first, second = model.requests[1][-3:]
    assert replay.content == "checking" and not replay.invalid_tool_calls
    assert [(c["id"], c["name"], c["args"]) for c in replay.tool_calls] == [
        ("broken", "lookup", {}), ("other", "search", {}),
    ]
    for feedback, call in zip([first, second], replay.tool_calls):
        assert feedback.tool_call_id == call["id"] and feedback.status == "error"
        assert call["name"] in feedback.content and "未执行" in feedback.content
    assert error[:300] in first.content and "error-tail" not in first.content
    warning, = [r.message for r in caplog.records if r.levelno == logging.WARNING and "repair_attempt=" in r.message]
    assert all(value in warning for value in (
        "integrity-test", "fake:local", "lookup", "broken", "search", "other",
        raw[:500], str(len(raw)), error[:300],
    ))
    assert "args-tail" not in warning and "error-tail" not in warning
    assert any(r.levelno == logging.INFO and "repair_attempt=1" in r.message
               and "integrity-test" in r.message for r in caplog.records)


def test_repair_replays_reasoning_and_survives_transport_retry_then_text(monkeypatch):
    import src.config as config

    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    requests = []
    waits = []

    async def sleep(delay, abort_event):
        waits.append(delay)
        return False

    def handler(request):
        requests.append(json.loads(request.content)["messages"])
        if len(requests) == 2:
            raise httpx.RemoteProtocolError("peer closed connection")
        reply = {"role": "assistant", "content": "done"}
        if len(requests) == 1:
            reply.update(content="checking", reasoning_content="thinking", tool_calls=[{
                "id": "broken", "type": "function",
                "function": {"name": "lookup", "arguments": RAW_ARGS},
            }])
        return httpx.Response(200, json={
            "id": "completion-local", "object": "chat.completion", "created": 1,
            "model": "fake-local", "choices": [{
                "index": 0, "message": reply,
                "finish_reason": "tool_calls" if "tool_calls" in reply else "stop",
            }],
        })

    set_session_context(session=SimpleNamespace(session_type="main", runtime_scope="interactive"))
    model = openai_client(handler, streaming=False, client_class=UsageSafeChatOpenAI)
    with override_model_retry_runtime(policy=ModelStepRetryPolicy(), sleep=sleep):
        result = run_node(model)
    assert [m.content for m in result["messages"]] == ["done"]
    assert len(waits) == 1 and len(requests) == 3
    assert requests[1] == requests[2]
    replay, feedback = requests[1][-2:]
    assert replay["reasoning_content"] == "thinking" and replay["content"] == "checking"
    assert replay["tool_calls"] == [{
        "id": "broken", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
    }]
    assert feedback["tool_call_id"] == "broken" and "未执行" in feedback["content"]
