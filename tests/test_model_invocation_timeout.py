"""Policy, client bounds, and in-process invocation deadline tests.

Measured waits use the short limits configured in each test. They do not
stand in for the 15/120/1800 second production defaults.
"""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessageChunk

from src.core.model_manager import ModelManager
from src.core.model_timeout import (
    MODEL_TIMEOUT_ATTR,
    DeadlineClock,
    ModelInvocationTimeout,
    ModelTimeoutPolicy,
    active_clock,
    load_model_timeout_policy,
    resolve_model_timeout_bounds,
)
from src.core.provider_errors import (
    classify_provider_error,
    is_permanent_provider_error,
    present_session_error,
)
from src.core.task_execution_budget import TaskExecutionBudgetExhaustedError
from tests.model_timeout_harness import (
    RecordingMeter,
    aclose_model,
    assert_no_pending_tasks,
    bind_meter,
    build_llm,
    chain,
    drive,
    record_timing,
    visible_text,
)


@pytest.fixture(autouse=True)
def isolated_meters():
    bind_meter()
    try:
        yield
    finally:
        bind_meter()


def test_invalid_environment_uses_strict_defaults(monkeypatch):
    for name, value in (
        ("DETERMINFLOW_MODEL_CONNECT_TIMEOUT_SECONDS", "nan"),
        ("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", ""),
        ("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "-5"),
    ):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S", "inf")
    assert load_model_timeout_policy() == ModelTimeoutPolicy(15, 120, 1800)


def test_timeout_bounds_keep_shorter_values_and_cap_longer_ones():
    shorter = resolve_model_timeout_bounds(
        {"timeout": 4, "stream_chunk_timeout": 4},
        environ={},
    )
    assert (shorter.connect_seconds, shorter.no_data_seconds, shorter.overall_seconds) == (4, 4, 4)
    assert (shorter.write_seconds, shorter.pool_seconds) == (4, 4)

    longer = resolve_model_timeout_bounds(
        {"timeout": 300, "stream_chunk_timeout": 300},
        environ={},
    )
    # 300 is shorter than the 1800 second invocation limit, so that limit stays 300.
    assert (longer.connect_seconds, longer.no_data_seconds, longer.overall_seconds) == (15, 120, 300)
    assert (longer.write_seconds, longer.pool_seconds) == (120, 15)

    above_policy = resolve_model_timeout_bounds({"timeout": 5000}, environ={})
    assert (
        above_policy.connect_seconds,
        above_policy.no_data_seconds,
        above_policy.overall_seconds,
    ) == (15, 120, 1800)

    phases = resolve_model_timeout_bounds(
        {"timeout": httpx.Timeout(connect=2, read=400, write=400, pool=30)},
        environ={"LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S": "30"},
    )
    assert phases.connect_seconds == 2
    assert phases.no_data_seconds == 30
    assert phases.overall_seconds == 1800
    assert phases.write_seconds == 30
    assert phases.pool_seconds == 2

    preserved = resolve_model_timeout_bounds(
        {"timeout": httpx.Timeout(connect=10, read=80, write=3, pool=1)},
        environ={},
    )
    assert (
        preserved.connect_seconds,
        preserved.no_data_seconds,
        preserved.write_seconds,
        preserved.pool_seconds,
    ) == (10, 80, 3, 1)
    assert preserved.httpx_timeout.write == 3
    assert preserved.httpx_timeout.pool == 1

    phases_tuple = resolve_model_timeout_bounds(
        {"timeout": (10, 80, 3, 1)},
        environ={},
    )
    assert (phases_tuple.write_seconds, phases_tuple.pool_seconds) == (3, 1)

    with pytest.raises(ValueError):
        resolve_model_timeout_bounds({"timeout": 0}, environ={})
    with pytest.raises(ValueError):
        resolve_model_timeout_bounds({"timeout": (1, 2, 3)}, environ={})


def test_constructed_clients_receive_capped_bounds(tmp_path, monkeypatch):
    base = "http://127.0.0.1:9/v1"
    openai = build_llm(
        tmp_path,
        monkeypatch,
        kind="openai",
        base_url=base,
        streaming=False,
        timeout=300,
        model_params={"stream_chunk_timeout": 300},
    )
    try:
        bounds = getattr(openai, MODEL_TIMEOUT_ATTR)
        assert (bounds.connect_seconds, bounds.no_data_seconds, bounds.overall_seconds) == (15, 120, 300)
        assert openai.request_timeout.connect == 15
        assert openai.request_timeout.read == 120
        assert openai.request_timeout.write == 120
        assert openai.request_timeout.pool == 15
        assert openai.stream_chunk_timeout == 120
        assert openai.max_retries == 0
        assert openai.root_async_client.max_retries == 0
    finally:
        asyncio.run(aclose_model(openai))

    probe = build_llm(
        tmp_path,
        monkeypatch,
        kind="openai",
        base_url=base,
        streaming=False,
        provider_retries_enabled=False,
        timeout=30,
    )
    try:
        bounds = getattr(probe, MODEL_TIMEOUT_ATTR)
        assert (bounds.connect_seconds, bounds.no_data_seconds, bounds.overall_seconds) == (15, 30, 30)
        assert probe.max_retries == 0
    finally:
        asyncio.run(aclose_model(probe))

    anthropic = build_llm(
        tmp_path,
        monkeypatch,
        kind="anthropic",
        base_url=base,
        streaming=False,
    )
    try:
        assert anthropic.default_request_timeout is None
        assert anthropic.max_retries == 0
        assert anthropic._async_client.max_retries == 0
        assert anthropic._async_client.timeout.connect == 15
        assert anthropic._async_client.timeout.read == 120
        assert anthropic._async_client.timeout.write == 120
        assert anthropic._async_client.timeout.pool == 15
        assert anthropic._async_client._client.timeout.connect == 15
        assert anthropic._async_client._client.timeout.read == 120
        assert anthropic._async_client._client.timeout.write == 120
        assert anthropic._async_client._client.timeout.pool == 15
    finally:
        asyncio.run(aclose_model(anthropic))


def test_responses_client_uses_same_bounds(tmp_path, monkeypatch):
    llm = build_llm(
        tmp_path,
        monkeypatch,
        kind="responses",
        base_url="http://127.0.0.1:9/v1",
        streaming=True,
    )
    try:
        assert llm.use_responses_api is True
        assert llm.max_retries == 0
        assert llm.root_async_client.max_retries == 0
        assert llm.request_timeout.connect == 15
        assert llm.request_timeout.read == 120
        assert llm.stream_chunk_timeout == 120
    finally:
        asyncio.run(aclose_model(llm))


def test_retry_schedule_defaults_remain_three_attempts():
    manager = ModelManager.__new__(ModelManager)
    manager.config = {}
    assert manager.get_retry_config() == {
        "max_retries": 3,
        "delays": [5, 15, 30],
        "budget_seconds": 900,
        "initial_delay": 1,
        "max_delay": 30,
        "jitter": 0.2,
        "stream_interrupt_limit": 5,
    }


def test_model_invocation_timeout_stays_retryable_service_unavailable():
    error = ModelInvocationTimeout(limit_seconds=1.5)
    assert classify_provider_error(error) == "service_unavailable"
    assert is_permanent_provider_error(error) is False
    presented = present_session_error(error)
    assert presented.code == "service_unavailable"
    assert presented.message == "模型服务暂时不可用，请稍后再试"
    assert "1.500" not in presented.message


def test_deadline_runs_in_the_calling_task_and_drops_an_unused_coroutine():
    async def scenario():
        caller = asyncio.current_task()
        seen = []

        async def inner():
            seen.append(asyncio.current_task())
            await asyncio.Event().wait()

        started = time.monotonic()
        async with asyncio.timeout(2):
            with pytest.raises(ModelInvocationTimeout):
                await DeadlineClock(0.2).bound(inner())
        elapsed = time.monotonic() - started
        assert seen == [caller]
        assert_no_pending_tasks()

        ran = False

        async def unused():
            nonlocal ran
            ran = True

        clock = DeadlineClock(0.2)
        clock.consume(0.2)
        with pytest.raises(ModelInvocationTimeout):
            await clock.bound(unused())
        assert ran is False
        return elapsed

    elapsed = asyncio.run(scenario())
    record_timing("deadline_same_task", elapsed, 0.2)
    assert 0.15 < elapsed < 1


def test_supplier_timeout_error_stays_retryable_until_the_clock_expires():
    class BareTimeout:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, *_args, **_kwargs):
            self.calls += 1
            raise TimeoutError("provider read")

        async def astream(self, *_args, **_kwargs):
            self.calls += 1
            if False:
                yield None
            raise TimeoutError("provider read")

    async def scenario():
        async def immediate():
            raise TimeoutError("provider read")

        with pytest.raises(TimeoutError) as caught:
            await DeadlineClock(5).bound(immediate())
        assert type(caught.value) is TimeoutError
        assert not isinstance(caught.value, ModelInvocationTimeout)

        for method in ("ainvoke", "astream"):
            provider = BareTimeout()
            model = chain(provider, limit=5, retries=2, delays=[0, 0])
            with pytest.raises(TimeoutError) as caught:
                await drive(model, method)
            assert type(caught.value) is TimeoutError
            assert not isinstance(caught.value, ModelInvocationTimeout)
            assert getattr(caught.value, "llm_retry_suppressed", False) is False
            assert provider.calls == 3

    asyncio.run(scenario())


def test_shorter_write_and_pool_reach_the_constructed_clients(tmp_path, monkeypatch):
    timeout = httpx.Timeout(connect=10, read=80, write=3, pool=1)
    openai = build_llm(
        tmp_path,
        monkeypatch,
        kind="openai",
        base_url="http://127.0.0.1:9/v1",
        streaming=False,
        timeout=timeout,
    )
    try:
        assert openai.request_timeout.write == 3
        assert openai.request_timeout.pool == 1
        assert openai.request_timeout.connect == 10
        assert openai.request_timeout.read == 80
    finally:
        asyncio.run(aclose_model(openai))

    anthropic = build_llm(
        tmp_path,
        monkeypatch,
        kind="anthropic",
        base_url="http://127.0.0.1:9/v1",
        streaming=False,
        timeout=timeout,
    )
    try:
        assert anthropic._async_client.timeout.write == 3
        assert anthropic._async_client.timeout.pool == 1
        assert anthropic._async_client._client.timeout.write == 3
        assert anthropic._async_client._client.timeout.pool == 1
    finally:
        asyncio.run(aclose_model(anthropic))


def test_chunk_timeout_subclass_retries_before_output_and_overall_does_not():
    class ChunkTimeout(TimeoutError):
        pass

    class Flaky:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, *_args, **_kwargs):
            self.calls += 1
            raise ChunkTimeout("chunk")

        async def astream(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise ChunkTimeout("chunk")
            yield AIMessageChunk(content="ok")

    class Slow:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, *_args, **_kwargs):
            self.calls += 1
            await asyncio.Event().wait()

        async def astream(self, *_args, **_kwargs):
            self.calls += 1
            await asyncio.Event().wait()
            yield AIMessageChunk(content="late")

    async def scenario():
        flaky = chain(Flaky(), limit=5, retries=1, delays=[0])
        chunks = [chunk async for chunk in flaky.astream("local")]
        assert flaky.calls == 2
        assert visible_text(chunks) == "ok"
        slow = chain(Slow(), limit=0.2, retries=3, delays=[0.05, 0.05, 0.05])
        async with asyncio.timeout(2):
            with pytest.raises(ModelInvocationTimeout):
                await slow.ainvoke("local")
        assert slow.calls == 1

    asyncio.run(scenario())


def test_output_fragments_stop_retry_and_caller_time_is_outside_the_deadline():
    class ToolInvoker:
        def __init__(self, fragment):
            self.fragment = fragment
            self.calls = 0

        async def ainvoke(self, _value, *args, **kwargs):
            self.calls += 1
            config = args[0] if args else kwargs.get("config", {})
            for callback in config.get("callbacks", []):
                callback.on_llm_new_token("", chunk=self.fragment)
            raise RuntimeError("after fragment")

        async def astream(self, *_args, **_kwargs):
            self.calls += 1
            yield self.fragment
            raise RuntimeError("after fragment")

    class Pause:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, *_args, **_kwargs):
            return AIMessageChunk(content="ok")

        async def astream(self, *_args, **_kwargs):
            self.calls += 1
            yield AIMessageChunk(content="one")
            # Keep a measured provider delay separate from the measured pause
            # in the caller below. The deadline charges only the former.
            await asyncio.sleep(0.15)
            yield AIMessageChunk(content="two")

    async def scenario():
        tool_chunk = AIMessageChunk(
            content="",
            tool_call_chunks=[{
                "name": "local_echo",
                "args": "{}",
                "id": "call_local",
                "index": 0,
            }],
        )
        reasoning = AIMessageChunk(
            content="",
            additional_kwargs={"reasoning_content": "local"},
        )
        for fragment in (tool_chunk, reasoning):
            model = chain(ToolInvoker(fragment), limit=5, retries=2, delays=[0, 0])
            with pytest.raises(RuntimeError, match="after fragment"):
                await model.ainvoke("local")
            assert model.calls == 1
            streamed = chain(ToolInvoker(fragment), limit=5, retries=2, delays=[0, 0])
            with pytest.raises(RuntimeError, match="after fragment"):
                _chunks = [chunk async for chunk in streamed.astream("local")]
            assert streamed.calls == 1

        started = time.monotonic()
        clocks = []
        model = chain(Pause(), limit=0.5, retries=2, delays=[0.05, 0.05])
        chunks = []
        async for chunk in model.astream("local"):
            chunks.append(chunk.content)
            if chunk.content == "one":
                clocks.append(active_clock())
                await asyncio.sleep(0.7)
        elapsed = time.monotonic() - started
        assert chunks == ["one", "two"]
        assert clocks == [None]
        assert model.calls == 1
        assert_no_pending_tasks()
        return elapsed

    elapsed = asyncio.run(scenario())
    record_timing("caller_pause_outside_deadline", elapsed, 0.5)
    assert elapsed > 0.8


def test_meter_finish_survives_the_invocation_deadline():
    class Slow:
        async def ainvoke(self, *_args, **_kwargs):
            await asyncio.Event().wait()

        async def astream(self, *_args, **_kwargs):
            await asyncio.Event().wait()
            yield AIMessageChunk(content="late")

    async def scenario():
        meter = RecordingMeter(report_delay=0.3)
        model = chain(Slow(), limit=0.35, retries=2, delays=[0.05, 0.05], meter=meter)
        started = time.monotonic()
        async with asyncio.timeout(2):
            with pytest.raises(ModelInvocationTimeout):
                await drive(model, "astream")
        elapsed = time.monotonic() - started
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "failed"
        assert_no_pending_tasks()
        return elapsed

    elapsed = asyncio.run(scenario())
    record_timing("meter_finish_after_deadline", elapsed, 0.35)
    assert elapsed > 0.6


def test_deadline_wrapper_closes_a_cancelled_stream_in_the_calling_task():
    class Blocking:
        def __init__(self):
            self.calls = 0
            self.closed_by = []
            self.waiting = asyncio.Event()

        async def ainvoke(self, *_args, **_kwargs):
            self.calls += 1
            self.waiting.set()
            await asyncio.Event().wait()

        async def astream(self, *_args, **_kwargs):
            self.calls += 1
            try:
                self.waiting.set()
                await asyncio.Event().wait()
                yield AIMessageChunk(content="late")
            finally:
                self.closed_by.append(asyncio.current_task())

    async def scenario():
        meter = RecordingMeter()
        provider = Blocking()
        model = chain(provider, limit=30, retries=2, delays=[0.05, 0.05], meter=meter)

        async def call():
            async for _chunk in model.astream("local"):
                pass

        work = asyncio.create_task(call())
        await asyncio.wait_for(provider.waiting.wait(), 1)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert provider.closed_by == [work]
        assert provider.calls == 1
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "cancelled"
        assert_no_pending_tasks()

    asyncio.run(scenario())


def test_budget_exhaustion_is_not_retried():
    class Guarded:
        def __init__(self, error):
            self.error = error
            self.calls = 0

        async def ainvoke(self, *_args, **_kwargs):
            self.calls += 1
            raise self.error

        async def astream(self, *_args, **_kwargs):
            self.calls += 1
            if False:
                yield None
            raise self.error

    async def scenario():
        budget = chain(
            Guarded(TaskExecutionBudgetExhaustedError("budget")),
            limit=5,
            retries=3,
            delays=[0, 0, 0],
        )
        with pytest.raises(TaskExecutionBudgetExhaustedError):
            await budget.ainvoke("local")
        assert budget.calls == 1

    asyncio.run(scenario())


def test_budget_fence_counts_one_call_through_the_deadline(tmp_path, monkeypatch):
    from src.workflow.execution_budget import (
        bind_task_execution_budget,
        parse_execution_budget,
        reset_task_execution_budget,
    )

    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "chatcmpl-budget",
            "object": "chat.completion",
            "created": 1,
            "model": "local-test",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        })

    async def scenario():
        owner = SimpleNamespace(execution_budget=parse_execution_budget({
            "limits": {"max_calls": 1, "max_total_tokens": 100},
        }))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            token = bind_task_execution_budget(owner)
            try:
                llm = build_llm(
                    tmp_path,
                    monkeypatch,
                    kind="openai",
                    base_url="https://127.0.0.1:9/v1",
                    streaming=False,
                    http_async_client=http,
                )
                assert llm.root_async_client.max_retries == 0
                result = await llm.ainvoke("local timeout check")
                assert result.content == "ok"
                assert owner.execution_budget["consumed"]["calls"] == 1
                assert len(payloads) == 1
                with pytest.raises(TaskExecutionBudgetExhaustedError):
                    await llm.ainvoke("local timeout check")
                assert len(payloads) == 1
            finally:
                reset_task_execution_budget(token)
                await aclose_model(llm)

    asyncio.run(scenario())

