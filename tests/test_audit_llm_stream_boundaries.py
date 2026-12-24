"""Guard the combined Unicode/reasoning/parallel-tool assembly boundary."""

import asyncio
import json

import httpx

from src.core import llm_client  # Apply production reasoning conversion patches.
from src.core.model_output_integrity import require_routable_model_output
from src.core.openai_usage_adapter import UsageSafeChatOpenAI


class WireStream(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        # Deliberately split UTF-8 and SSE boundaries across transport chunks.
        for offset in range(0, len(self.data), 7):
            yield self.data[offset:offset + 7]


def test_utf8_interleaving_keeps_text_reasoning_and_same_name_tools_separate():
    """Split UTF-8/SSE bytes while two same-name tool argument streams interleave.

    Reverse the tool index order on their closing fragments and place reasoning
    between text/tool frames. No character may duplicate, disappear or leak into
    another tool call. Users must get intact prose and correctly paired calls.
    Locations: src/core/llm_client.py:_patched_convert_delta_to_message_chunk,
    src/core/openai_usage_adapter.py:UsageSafeChatOpenAI stream conversion.
    """
    deltas = [
        {"role": "assistant", "reasoning_content": "核对"},
        {"content": "他说"},
        {"tool_calls": [
            {"index": 0, "id": "call_zhang", "type": "function",
             "function": {"name": "lookup", "arguments": '{"name":"张'}},
            {"index": 1, "id": "call_li", "type": "function",
             "function": {"name": "lookup", "arguments": '{"name":"李'}},
        ]},
        {"reasoning_content": "两个人物。"},
        {"content": "：走吧。"},
        {"tool_calls": [
            {"index": 1, "function": {"arguments": '四"}'}},
            {"index": 0, "function": {"arguments": '三"}'}},
        ]},
    ]
    base = {"id": "chatcmpl-audit", "object": "chat.completion.chunk", "created": 1,
            "model": "audit-model"}
    events = [{**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
              for delta in deltas]
    events.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                   "usage": {"prompt_tokens": 7, "completion_tokens": 11, "total_tokens": 18}})
    wire = ("".join("data: " + json.dumps(event, ensure_ascii=False) + "\r\n\r\n" for event in events)
            + "data: [DONE]\r\n\r\n").encode()

    async def scenario():
        transport = httpx.MockTransport(lambda _request: httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, stream=WireStream(wire),
        ))
        with httpx.Client(transport=transport) as sync_client:
            async with httpx.AsyncClient(transport=transport) as async_client:
                llm = UsageSafeChatOpenAI(
                    model="audit-model", api_key="offline-test", streaming=True,
                    base_url="https://audit.invalid/v1", max_retries=0,
                    http_client=sync_client, http_async_client=async_client,
                    http_socket_options=(),
                )
                return await llm.ainvoke("核对人物。")

    message = asyncio.run(scenario())
    require_routable_model_output(message)
    assert message.content == "他说：走吧。"
    assert message.additional_kwargs["reasoning_content"] == "核对两个人物。"
    assert [(call["id"], call["name"], call["args"]) for call in message.tool_calls] == [
        ("call_zhang", "lookup", {"name": "张三"}),
        ("call_li", "lookup", {"name": "李四"}),
    ]
    assert message.invalid_tool_calls == []
