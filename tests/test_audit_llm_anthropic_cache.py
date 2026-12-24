"""Metering must keep Anthropic's normalized total input, including cache."""

from __future__ import annotations

import asyncio

import anthropic
import httpx
from langchain_anthropic import ChatAnthropic

from src.core import model_call_metering as metering
from tests.model_timeout_harness import RecordingMeter, bind_meter


def test_nonstream_anthropic_input_includes_cache_read_and_creation():
    """An Anthropic response has fresh input plus cache read/creation counters.

    LangChain correctly normalizes 10+40+5 input tokens, but Core prefers the
    raw usage.input_tokens=10 when reporting the same attempt. Users see
    understated input usage and budget consumption for ordinary cache hits.
    Locations: src/core/task_execution_budget.py:usage_frame_from_output and
    extract_provider_usage; src/core/model_call_metering.py:_observed_usage_metadata.
    """
    meter = RecordingMeter()
    bind_meter(meter)
    observer_token = metering.bind_model_usage_observer(None)

    async def scenario():
        def handler(_request):
            return httpx.Response(200, json={
                "id": "msg-audit", "type": "message", "role": "assistant",
                "model": "audit-claude", "content": [{"type": "text", "text": "完成"}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 3,
                          "cache_read_input_tokens": 40, "cache_creation_input_tokens": 5},
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = ChatAnthropic(model="audit-claude", api_key="offline-test", max_retries=0)
            llm.__dict__["_async_client"] = anthropic.AsyncAnthropic(
                api_key="offline-test", base_url="https://audit.invalid",
                http_client=http, max_retries=0,
            )
            metering.wrap_llm_with_model_call_metering(llm)
            return await llm.ainvoke("继续写作")

    try:
        message = asyncio.run(scenario())
    finally:
        metering.reset_model_usage_observer(observer_token)
        bind_meter()

    assert message.content == "完成"
    assert message.usage_metadata["input_tokens"] == 55
    assert len(meter.reports) == 1
    assert meter.reports[0].input_tokens == 55, "Metering must include all provider input categories"
