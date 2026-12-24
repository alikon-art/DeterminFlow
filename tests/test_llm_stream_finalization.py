"""Provider streams and metering finish before their owning call exits."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from src.core import model_call_metering as metering
from src.core.llm_client import DeferredChatModel, _wrap_llm_with_retry
from src.core.task_execution_budget import wrap_llm_with_execution_budget
from src.session.context import set_session_context
from tests.model_timeout_harness import RecordingMeter, bind_meter


class Provider:
    model_name = "fixture-model"

    def __init__(self):
        self.calls = 0
        self.closed_by = []
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False
        self.error = None

    async def ainvoke(self, value, **_kwargs):
        self.calls += 1
        if self.block:
            self.waiting.set()
            await self.release.wait()
        return AIMessage(content=value)

    async def astream(self, value, **_kwargs):
        self.calls += 1
        value = value if isinstance(value, str) else value[0].content
        try:
            metering.observe_http_response(httpx.Response(
                200, headers={"X-OneAPI-Request-Id": "gw-" + str(value)},
            ))
            yield AIMessageChunk(content=value, response_metadata={"id": "body-id"})
            if self.block:
                self.waiting.set()
                await self.release.wait()
            if self.error:
                raise self.error
        finally:
            self.closed_by.append(asyncio.current_task())


@pytest.fixture(autouse=True)
def clean_metering():
    set_session_context()
    bind_meter()
    try:
        yield
    finally:
        bind_meter()
        set_session_context()


def metered_chain(provider):
    wrap_llm_with_execution_budget(provider)
    metering.wrap_llm_with_model_call_metering(provider)
    _wrap_llm_with_retry(provider, {"max_retries": 2, "delays": [0, 0]})
    return deferred(provider)


def deferred(provider):
    model = DeferredChatModel({})
    model._delegate = provider
    return model


@pytest.mark.parametrize("cancel_at", ["provider_wait", "emit_wait"])
def test_v1_cancellation_closes_nested_streams_and_reports_before_return(cancel_at):
    async def scenario():
        meter = RecordingMeter()
        bind_meter(meter)
        provider = Provider()
        provider.block = True
        llm = metered_chain(provider)
        emitting = asyncio.Event()

        async def emit(_kind, _payload):
            if cancel_at == "emit_wait":
                emitting.set()
                await asyncio.Event().wait()

        async def call():
            outer_box = {"outer": True}
            token = metering._BOX.set(outer_box)
            try:
                stream = llm.astream("partial")
                try:
                    async for chunk in stream:
                        await emit("chunk", chunk)
                finally:
                    await stream.aclose()
            finally:
                assert metering._BOX.get() is outer_box
                metering._BOX.reset(token)

        work = asyncio.create_task(call())
        await asyncio.wait_for((provider.waiting if cancel_at == "provider_wait" else emitting).wait(), 2)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work

        # These checks run before loop shutdown/async-generator garbage collection.
        assert provider.closed_by == [work]
        assert provider.calls == 1
        assert len(meter.reports) == 1
        usage = meter.reports[0]
        assert usage.status == "cancelled"
        assert usage.http_request_id == "gw-partial"
        assert usage.provider_completion_id == "body-id"
        assert usage.input_tokens is None and usage.output_tokens is None

    asyncio.run(scenario())


@pytest.mark.parametrize("layer", ["budget", "metering", "retry", "deferred"])
def test_each_wrapper_owns_inner_stream_lifetime(layer):
    async def scenario():
        provider = Provider()
        if layer == "budget":
            model = wrap_llm_with_execution_budget(provider)
        elif layer == "metering":
            model = metering.wrap_llm_with_model_call_metering(provider)
        elif layer == "retry":
            model = _wrap_llm_with_retry(provider, {"max_retries": 2, "delays": [0, 0]})
        else:
            model = deferred(provider)
        stream = model.astream("partial")
        await anext(stream)
        await stream.aclose()
        assert provider.closed_by == [asyncio.current_task()]
        assert provider.calls == 1

    asyncio.run(scenario())


def test_metering_box_does_not_cross_yield_or_cross_context_close():
    async def scenario():
        meter = RecordingMeter()
        bind_meter(meter)
        provider = metering.wrap_llm_with_model_call_metering(Provider())
        outer_box = {"outer": True}
        token = metering._BOX.set(outer_box)
        stream = provider.astream("first")
        try:
            await anext(stream)
            assert metering._BOX.get() is outer_box

            async def close_in_another_context():
                closer_box = {"closer": True}
                close_token = metering._BOX.set(closer_box)
                try:
                    await stream.aclose()
                    assert metering._BOX.get() is closer_box
                finally:
                    metering._BOX.reset(close_token)

            closer = asyncio.create_task(close_in_another_context())
            await closer
            assert provider.closed_by == [closer]
            assert metering._BOX.get() is outer_box
        finally:
            await stream.aclose()
            metering._BOX.reset(token)
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "cancelled"
        assert meter.reports[0].http_request_id == "gw-first"

    asyncio.run(scenario())


@pytest.mark.parametrize("close_error", [RuntimeError, asyncio.CancelledError])
def test_cleanup_error_cannot_skip_cancelled_usage_or_replay(close_error):
    async def scenario():
        meter = RecordingMeter()
        bind_meter(meter)

        class CloseFailure:
            def __init__(self):
                self.emitted = False
                self.closed_by = []

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self.emitted:
                    raise StopAsyncIteration
                self.emitted = True
                return AIMessageChunk(content="partial")

            async def aclose(self):
                self.closed_by.append(asyncio.current_task())
                raise close_error("cleanup interrupted")

        class CloseFailureProvider(Provider):
            def astream(self, *_args, **_kwargs):
                self.calls += 1
                self.stream = CloseFailure()
                return self.stream

        provider = CloseFailureProvider()
        model = metered_chain(provider)
        stream = model.astream("partial")
        await anext(stream)
        if close_error is asyncio.CancelledError:
            with pytest.raises(asyncio.CancelledError):
                await stream.aclose()
        else:
            await stream.aclose()
        assert provider.stream.closed_by == [asyncio.current_task()]
        assert provider.calls == 1
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "cancelled"
        assert meter.reports[0].input_tokens is None
        assert meter.reports[0].output_tokens is None

    asyncio.run(scenario())


def test_retry_attempt_boxes_do_not_share_headers_or_usage():
    async def scenario():
        meter = RecordingMeter()
        bind_meter(meter)

        class RetryProvider(Provider):
            async def astream(self, *_args, **_kwargs):
                self.calls += 1
                try:
                    if self.calls == 1:
                        metering.observe_http_response(httpx.Response(
                            503, headers={"X-Request-Id": "failed-request"},
                        ))
                        raise RuntimeError("temporary provider failure")
                    yield AIMessageChunk(content="complete", usage_metadata={
                        "input_tokens": 5, "output_tokens": 2, "total_tokens": 7,
                    })
                finally:
                    self.closed_by.append(asyncio.current_task())

        provider = RetryProvider()
        model = metered_chain(provider)
        chunks = [chunk async for chunk in model.astream("value")]
        assert len(chunks) == 1
        assert provider.calls == 2
        assert provider.closed_by == [asyncio.current_task()] * 2
        failed, completed = meter.reports
        assert failed.status == "failed" and completed.status == "completed"
        assert failed.http_request_id == "failed-request"
        assert failed.input_tokens is None and failed.output_tokens is None
        assert completed.http_request_id is None
        assert (completed.input_tokens, completed.output_tokens) == (5, 2)

    asyncio.run(scenario())


def test_partial_provider_failure_reports_once_and_never_replays():
    async def scenario():
        meter = RecordingMeter()
        bind_meter(meter)
        provider = Provider()
        provider.error = RuntimeError("interrupted after first chunk")
        model = metered_chain(provider)
        stream = model.astream("partial")
        assert (await anext(stream)).content == "partial"
        with pytest.raises(RuntimeError, match="interrupted after first chunk"):
            await anext(stream)
        assert provider.calls == 1
        assert provider.closed_by == [asyncio.current_task()]
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "failed"
        assert meter.reports[0].input_tokens is None
        assert meter.reports[0].output_tokens is None

    asyncio.run(scenario())
