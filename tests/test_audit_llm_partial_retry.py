"""Hidden stream output must have the same retry boundary as visible text."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from openai import APIError

from src.core.llm_client import _wrap_llm_with_retry
from src.core.openai_usage_adapter import UsageSafeChatOpenAI


class _OutputObserver(BaseCallbackHandler):
    def __init__(self):
        self.fragments = []

    def on_llm_new_token(self, _token, **kwargs):
        message = kwargs["chunk"].message
        if message.additional_kwargs.get("reasoning_content"):
            self.fragments.append(message.additional_kwargs["reasoning_content"])
        if message.tool_call_chunks:
            self.fragments.append(message.tool_call_chunks[0]["args"])


@pytest.mark.parametrize("kind", ["reasoning", "tool_arguments"])
def test_callback_output_is_not_replayed_after_a_provider_stream_error(kind):
    """SDK emits a non-text chunk, then a transient SSE error, during ainvoke.

    A retry re-emits reasoning/tool arguments already delivered to consumers.
    src/core/llm_client.py:_StreamingCallbackTracker passes ChatGenerationChunk
    to src/core/model_timeout.py:chunk_has_model_output without unwrapping it.
    """
    fragment = "先核对人物关系" if kind == "reasoning" else '{"chapter":'
    delta = (
        {"reasoning_content": fragment}
        if kind == "reasoning"
        else {"tool_calls": [{
            "index": 0, "id": "call_chapter", "type": "function",
            "function": {"name": "write_chapter", "arguments": fragment},
        }]}
    )
    events = [
        {"id": "chatcmpl-audit", "object": "chat.completion.chunk", "created": 1,
         "model": "audit-model", "choices": [{
             "index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": None,
         }]},
        {"error": {"message": "injected stream failure", "type": "server_error",
                   "code": "internal_server_error"}},
    ]
    wire = "".join("data: " + json.dumps(event) + "\n\n" for event in events).encode()
    observer = _OutputObserver()

    async def scenario():
        transport = httpx.MockTransport(lambda _request: httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=wire,
        ))
        with httpx.Client(transport=transport) as sync_client:
            async with httpx.AsyncClient(transport=transport) as async_client:
                llm = UsageSafeChatOpenAI(
                    model="audit-model", api_key="offline-test", streaming=True,
                    base_url="https://audit.invalid/v1", max_retries=0,
                    http_client=sync_client, http_async_client=async_client,
                    http_socket_options=(),
                )
                _wrap_llm_with_retry(llm, {"max_retries": 1, "delays": [0]})
                with pytest.raises(APIError):
                    await llm.ainvoke("继续写作", config={"callbacks": [observer]})

    asyncio.run(scenario())
    assert observer.fragments == [fragment], "Already emitted model output must not be replayed"
