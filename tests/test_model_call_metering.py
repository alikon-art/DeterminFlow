"""Per-call usage and the provider HTTP request id."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx

from src.core.model_call_metering import (
    observe_http_response,
    wrap_llm_with_model_call_metering,
)
from src.session.context import set_session_context
from tests.model_timeout_harness import RecordingMeter, bind_meter


class _Model:
    def __init__(self, behavior):
        self.behavior = behavior
        self.calls = 0
        self.model_name = "demo-model"

    async def ainvoke(self, *_args, **_kwargs):
        self.calls += 1
        return await self.behavior()

    async def astream(self, *_args, **_kwargs):
        if False:
            yield None


def _message():
    return SimpleNamespace(
        response_metadata={
            "id": "chatcmpl-provider",
            "token_usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
    )


def teardown_function():
    bind_meter()
    set_session_context()


def test_missing_header_does_not_reuse_completion_id():
    box = {
        "http_request_id": "stale",
        "http_request_id_header": "x-request-id",
        "header_seen": True,
    }
    token = __import__(
        "src.core.model_call_metering", fromlist=["_BOX"]
    )._BOX.set(box)
    try:
        observe_http_response(
            httpx.Response(
                200,
                headers={"X-Upstream-Request-Id": "upstream-1"},
                json={"id": "chatcmpl-provider"},
            )
        )
    finally:
        __import__("src.core.model_call_metering", fromlist=["_BOX"])._BOX.reset(token)
    assert box["http_request_id"] is None
    assert box["http_request_id_header"] is None
    assert box["header_seen"] is False


def test_response_header_is_kept_separately_from_completion_id():
    box = {"http_request_id": None, "http_request_id_header": None, "header_seen": False}
    module = __import__("src.core.model_call_metering", fromlist=["_BOX"])
    token = module._BOX.set(box)
    try:
        observe_http_response(
            httpx.Response(
                200,
                headers={
                    "X-Oneapi-Request-Id": "gateway-42",
                    "X-Request-Id": "transport-42",
                    "X-Upstream-Request-Id": "upstream-42",
                },
                json={"id": "chatcmpl-provider"},
            )
        )
    finally:
        module._BOX.reset(token)
    assert box["http_request_id"] == "gateway-42"
    assert box["http_request_id_header"] == "x-oneapi-request-id"
    assert box["header_seen"] is True


def test_transport_header_keeps_its_own_name_when_gateway_header_is_absent():
    box = {"http_request_id": None, "http_request_id_header": None, "header_seen": False}
    module = __import__("src.core.model_call_metering", fromlist=["_BOX"])
    token = module._BOX.set(box)
    try:
        observe_http_response(
            httpx.Response(
                200,
                headers={"X-Request-Id": "transport-7", "X-Upstream-Request-Id": "upstream-7"},
                json={"id": "chatcmpl-provider"},
            )
        )
    finally:
        module._BOX.reset(token)
    assert box["http_request_id"] == "transport-7"
    assert box["http_request_id_header"] == "x-request-id"


def test_completed_call_reports_header_and_not_completion_id():
    meter = RecordingMeter()
    bind_meter(meter)

    async def behavior():
        observe_http_response(
            httpx.Response(
                200,
                headers={"X-Request-Id": "gw-7", "X-Upstream-Request-Id": "upstream-7"},
                json={"id": "chatcmpl-provider"},
            )
        )
        return _message()

    model = _Model(behavior)
    wrap_llm_with_model_call_metering(model)
    set_session_context(
        external_ref="session-1",
        resource_owner="example-assistant",
    )
    result = asyncio.run(model.ainvoke("hello"))
    assert result.response_metadata["http_request_id"] == "gw-7"
    assert result.response_metadata["http_request_id_header"] == "x-request-id"
    assert result.response_metadata["id"] == "chatcmpl-provider"
    assert len(meter.reports) == 1
    usage = meter.reports[0]
    assert usage.http_request_id == "gw-7"
    assert usage.http_request_id_header == "x-request-id"
    assert usage.provider_completion_id == "chatcmpl-provider"
    assert usage.http_request_id != usage.provider_completion_id
    assert (usage.input_tokens, usage.output_tokens, usage.status) == (5, 2, "completed")


def test_failed_attempt_is_reported_without_inventing_tokens():
    meter = RecordingMeter()
    bind_meter(meter)

    async def behavior():
        observe_http_response(httpx.Response(500, headers={"X-Request-Id": "gw-fail"}))
        raise RuntimeError("provider failed")

    model = _Model(behavior)
    wrap_llm_with_model_call_metering(model)
    with __import__("pytest").raises(RuntimeError, match="provider failed"):
        asyncio.run(model.ainvoke("hello"))
    usage = meter.reports[0]
    assert usage.status == "failed"
    assert usage.http_request_id == "gw-fail"
    assert usage.http_request_id_header == "x-request-id"
    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.provider_completion_id is None
