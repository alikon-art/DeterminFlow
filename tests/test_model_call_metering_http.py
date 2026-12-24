"""Real LangChain clients over httpx.MockTransport. No live model endpoint."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest
from langchain_openai import ChatOpenAI

from src.core.llm_client import create_llm
from src.core.model_call_metering import (
    attach_resolved_model_id,
    wrap_llm_with_model_call_metering,
)
from src.core.model_manager import ModelManager
from src.core.session_fingerprint import bind_session_fingerprint
from src.session.context import set_session_context
from tests.model_timeout_harness import RecordingMeter, bind_meter


@pytest.fixture(autouse=True)
def reset_meters():
    bind_meter()
    set_session_context()
    yield
    bind_meter()
    set_session_context()


def _openai_response(*, stream: bool, headers: dict[str, str] | None = None) -> httpx.Response:
    response_headers = {
        "X-Oneapi-Request-Id": "gateway-receipt-123",
        "X-Request-Id": "upstream-provider-456",
        "X-Upstream-Request-Id": "upstream-hop-789",
    }
    if headers is not None:
        response_headers = headers
    usage = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
    if not stream:
        return httpx.Response(
            200,
            headers=response_headers,
            json={
                "id": "completion-not-gateway",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage,
            },
        )
    chunks = [
        {
            "id": "completion-not-gateway",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "ok"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "completion-not-gateway",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "id": "completion-not-gateway",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "test-model",
            "choices": [],
            "usage": usage,
        },
    ]
    payload = "".join("data: " + json.dumps(item) + "\n\n" for item in chunks)
    payload += "data: [DONE]\n\n"
    return httpx.Response(
        200,
        headers={**response_headers, "Content-Type": "text/event-stream"},
        content=payload.encode(),
    )


def _metadata_value(message, key: str):
    messages = message if isinstance(message, list) else [message]
    for item in reversed(messages):
        metadata = getattr(item, "response_metadata", None)
        if isinstance(metadata, dict) and key in metadata:
            return metadata[key]
    return None


async def _invoke_openai(meter, *, stream: bool = False, headers: dict[str, str] | None = None):
    requests = []

    def handler(request):
        requests.append(request)
        return _openai_response(stream=stream, headers=headers)

    transport = httpx.MockTransport(handler)
    if meter is not None:
        bind_meter(meter)
    with httpx.Client(transport=transport) as sync_client:
        async with httpx.AsyncClient(transport=transport) as async_client:
            llm = ChatOpenAI(
                model="test-model",
                api_key="test-only-secret",
                base_url="https://example.invalid/v1",
                http_client=sync_client,
                http_async_client=async_client,
                max_retries=0,
                stream_usage=True,
            )
            wrap_llm_with_model_call_metering(llm)
            if stream:
                chunks = [part async for part in llm.astream("offline fixture")]
                return chunks, requests
            message = await llm.ainvoke("offline fixture")
            return message, requests


@pytest.mark.parametrize("stream", [False, True])
def test_real_http_gateway_identity_and_usage(stream):
    meter = RecordingMeter()
    message, requests = asyncio.run(_invoke_openai(meter, stream=stream))
    text = (
        "".join(part.content for part in message)
        if stream
        else message.content
    )
    assert text == "ok"
    assert len(requests) == 1
    assert len(meter.reports) == 1
    usage = meter.reports[0]
    assert usage.http_request_id == "gateway-receipt-123"
    assert usage.http_request_id_header == "x-oneapi-request-id"
    assert usage.http_request_id != "completion-not-gateway"
    assert usage.http_request_id != "upstream-provider-456"
    assert usage.http_request_id != "upstream-hop-789"
    if stream:
        assert usage.provider_completion_id in {None, "completion-not-gateway"}
    else:
        assert usage.provider_completion_id == "completion-not-gateway"
    assert usage.provider_completion_id != usage.http_request_id
    assert usage.input_tokens == 10
    assert usage.output_tokens == 3
    assert usage.status == "completed"
    assert _metadata_value(message, "http_request_id") == "gateway-receipt-123"
    assert _metadata_value(message, "http_request_id_header") == "x-oneapi-request-id"
    blob = repr(usage) + str(getattr(message, "response_metadata", message))
    assert "test-only-secret" not in blob
    assert "example.invalid" not in blob


def test_unobserved_call_preserves_existing_provider_behavior():
    message, requests = asyncio.run(_invoke_openai(None))
    assert message.content == "ok"
    assert len(requests) == 1
    assert "X-DeterminFlow-Session-Fingerprint" not in requests[0].headers


def test_request_started_from_inherited_context_after_session_exit_omits_fingerprint():
    async def scenario():
        ready = asyncio.Event()

        async def deferred_request():
            await ready.wait()
            return await _invoke_openai(None)

        with bind_session_fingerprint("offline-session", "2026-01-01T00:00:00+00:00"):
            request = asyncio.create_task(deferred_request())
        ready.set()
        return await request

    _message, requests = asyncio.run(scenario())
    assert "X-DeterminFlow-Session-Fingerprint" not in requests[0].headers


def test_transport_header_is_not_labeled_as_the_gateway_id():
    meter = RecordingMeter()
    message, requests = asyncio.run(
        _invoke_openai(
            meter,
            headers={
                "X-Request-Id": "provider-request-1",
                "X-Upstream-Request-Id": "upstream-hop-1",
            },
        )
    )
    assert message.content == "ok"
    assert len(requests) == 1
    usage = meter.reports[0]
    assert usage.http_request_id == "provider-request-1"
    assert usage.http_request_id_header == "x-request-id"
    assert usage.http_request_id != "completion-not-gateway"
    assert usage.http_request_id != "upstream-hop-1"
    assert message.response_metadata["http_request_id_header"] == "x-request-id"


def test_upstream_header_and_body_id_do_not_become_the_request_id():
    meter = RecordingMeter()
    _message, requests = asyncio.run(
        _invoke_openai(
            meter,
            headers={"X-Upstream-Request-Id": "upstream-only"},
        )
    )
    assert len(requests) == 1
    usage = meter.reports[0]
    assert usage.http_request_id is None
    assert usage.http_request_id_header is None
    assert usage.provider_completion_id in {None, "completion-not-gateway"}
    if usage.provider_completion_id is not None:
        assert usage.provider_completion_id != usage.http_request_id


def test_anthropic_protocol_reports_gateway_identity_without_body_id_fallback():
    import anthropic
    from langchain_anthropic import ChatAnthropic

    meter = RecordingMeter()
    bind_meter(meter)

    async def scenario():
        def handler(_request):
            return httpx.Response(
                200,
                headers={
                    "X-Oneapi-Request-Id": "gateway-anthropic",
                    "X-Request-Id": "provider-anthropic",
                    "X-Upstream-Request-Id": "upstream-anthropic",
                },
                json={
                    "id": "msg_provider_id",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-offline",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 10, "output_tokens": 3},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = ChatAnthropic(
                model="claude-offline",
                api_key="test-only-secret",
                base_url="https://example.invalid",
                max_retries=0,
            )
            llm.__dict__["_async_client"] = anthropic.AsyncAnthropic(
                api_key="test-only-secret",
                base_url="https://example.invalid",
                http_client=http,
                max_retries=0,
            )
            wrap_llm_with_model_call_metering(llm)
            return await llm.ainvoke("offline fixture")

    message = asyncio.run(scenario())
    assert message.content == "ok"
    assert len(meter.reports) == 1
    usage = meter.reports[0]
    assert usage.http_request_id == "gateway-anthropic"
    assert usage.http_request_id_header == "x-oneapi-request-id"
    assert usage.http_request_id != "msg_provider_id"
    assert usage.input_tokens == 10
    assert usage.output_tokens == 3
    assert message.response_metadata["http_request_id"] == "gateway-anthropic"
    assert message.response_metadata["http_request_id_header"] == "x-oneapi-request-id"
    blob = repr(usage) + str(message.response_metadata)
    assert "test-only-secret" not in blob
    assert "example.invalid" not in blob


def test_background_extract_keeps_its_resolved_model(tmp_path, monkeypatch, caplog):
    config_path = tmp_path / "models_config.json"
    config_path.write_text(
        json.dumps(
            {
                "default_params": {},
                "retry": {"max_retries": 0, "delays": []},
                "providers": {
                    "extract-provider": {
                        "provider_type": "openai_compatible",
                        "api_format": "openai",
                        "name": "Extract",
                        "base_url": "https://billing-unit.invalid/v1",
                        "api_key": "secret-key-value",
                        "models": ["extract-model"],
                        "hyperparameter_values": {},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    manager = ModelManager(str(config_path))
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: manager)
    meter = RecordingMeter()
    bind_meter(meter)
    seen = []

    async def handler(request):
        seen.append(request)
        return _openai_response(stream=False)

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            with caplog.at_level(logging.INFO, logger="src.core.llm_client"):
                llm = create_llm(
                    model_override="extract-provider:extract-model",
                    streaming=False,
                    provider_retries_enabled=False,
                    http_async_client=http,
                )
            assert llm.resolved_model_id == "extract-provider:extract-model"
            set_session_context(
                external_ref="session-9",
                resource_owner="example-assistant",
                model_id="chat-provider:chat-model",
            )
            return await llm.ainvoke("extract the ledger")

    message = asyncio.run(scenario())
    assert len(seen) == 1
    assert len(meter.reports) == 1
    usage = meter.reports[0]
    assert message.response_metadata["http_request_id"] == "gateway-receipt-123"
    assert message.response_metadata["http_request_id_header"] == "x-oneapi-request-id"
    blob = repr(usage) + str(message.response_metadata)
    assert "secret-key-value" not in blob
    assert "billing-unit.invalid" not in blob
    logged = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name.startswith("src.core")
    )
    assert "secret-key-value" not in logged
    assert "billing-unit.invalid" not in logged


def test_manual_client_without_resolved_id_still_answers():
    meter = RecordingMeter()

    async def scenario():
        message, requests = await _invoke_openai(meter)
        return message, requests

    message, requests = asyncio.run(scenario())
    assert message.content == "ok"
    assert len(requests) == 1
    assert meter.reports[0].http_request_id_header == "x-oneapi-request-id"


def test_attach_resolved_id_rejects_urls():
    llm = ChatOpenAI(
        model="test-model",
        api_key="test-only-secret",
        base_url="https://example.invalid/v1",
    )
    attach_resolved_model_id(llm, "https://example.invalid/v1")
    assert not hasattr(llm, "resolved_model_id")
    attach_resolved_model_id(llm, "extract-provider:extract-model")
    assert llm.resolved_model_id == "extract-provider:extract-model"
