"""Non-streaming tool continuations must retain provider-required reasoning."""

from __future__ import annotations

import asyncio
import json

import httpx
from langchain_core.messages import HumanMessage, ToolMessage

from src.core import llm_client  # Apply the production reasoning conversion patches.
from src.core.openai_usage_adapter import UsageSafeChatOpenAI


def test_nonstream_tool_continuation_replays_the_original_reasoning_content():
    """A reasoning model returns a tool call with reasoning_content in JSON.

    On the tool-result continuation Core must resend that reasoning. The
    streaming delta patch preserves it, but the nonstream parser drops it;
    providers requiring same-turn reasoning replay reject the next request.
    Locations: src/core/llm_client.py reasoning conversion patches and
    src/core/openai_usage_adapter.py:UsageSafeChatOpenAI response conversion.
    """
    reasoning = "先查询现有章节，再继续写作。"
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        message = (
            {"role": "assistant", "content": None, "reasoning_content": reasoning,
             "tool_calls": [{"id": "call_read", "type": "function", "function": {
                 "name": "read_chapter", "arguments": '{"chapter": 1}',
             }}]}
            if len(requests) == 1
            else {"role": "assistant", "content": "继续写作。"}
        )
        return httpx.Response(200, json={
            "id": "chatcmpl-audit", "object": "chat.completion", "created": 1,
            "model": "audit-reasoner", "choices": [{
                "index": 0, "message": message,
                "finish_reason": "tool_calls" if len(requests) == 1 else "stop",
            }], "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        })

    async def scenario():
        transport = httpx.MockTransport(handler)
        with httpx.Client(transport=transport) as sync_client:
            async with httpx.AsyncClient(transport=transport) as async_client:
                llm = UsageSafeChatOpenAI(
                    model="audit-reasoner", api_key="offline-test", streaming=False,
                    base_url="https://audit.invalid/v1", max_retries=0,
                    http_client=sync_client, http_async_client=async_client,
                    http_socket_options=(),
                )
                prompt = HumanMessage(content="接着写第一章。")
                call = await llm.ainvoke([prompt])
                assert call.tool_calls[0]["id"] == "call_read"
                await llm.ainvoke([
                    prompt, call, ToolMessage(content="第一章已有内容", tool_call_id="call_read"),
                ])

    asyncio.run(scenario())
    assistant = requests[1]["messages"][1]
    assert assistant.get("reasoning_content") == reasoning, "Tool continuation lost provider reasoning"
