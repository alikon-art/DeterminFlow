"""One provider attempt keeps a single usage snapshot."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from src.core.model_call_metering import (
    bind_model_usage_observer,
    reset_model_usage_observer,
    wrap_llm_with_model_call_metering,
)
from src.core.task_execution_budget import (
    TASK_EXECUTION_BUDGET_SCHEMA,
    note_stream_usage,
    stream_usage_metadata,
    usage_frame_from_output,
    wrap_llm_with_execution_budget,
)
from src.workflow.definition import WorkflowTask
from src.workflow.execution_budget import (
    bind_task_execution_budget,
    parse_execution_budget,
    reset_task_execution_budget,
)
from tests.model_timeout_harness import RecordingMeter, bind_meter


def _frame(prompt, completion, *, cache=None, cache_creation=None, total=None):
    metadata = {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": prompt + completion if total is None else total,
    }
    details = {}
    if cache is not None:
        details["cache_read"] = cache
    if cache_creation is not None:
        details["cache_creation"] = cache_creation
    if details:
        metadata["input_token_details"] = details
    return SimpleNamespace(usage_metadata=metadata, response_metadata={})


def _summed(prompt, completion):
    return AIMessage(
        content="summed",
        usage_metadata={
            "input_tokens": prompt,
            "output_tokens": completion,
            "total_tokens": prompt + completion,
        },
        response_metadata={
            "id": "chatcmpl-sum",
            "token_usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        },
    )


def _callbacks(config):
    raw = config.get("callbacks") if isinstance(config, dict) else None
    found = []
    if isinstance(raw, list):
        found.extend(raw)
    else:
        for name in ("handlers", "inheritable_handlers"):
            values = getattr(raw, name, None)
            if isinstance(values, list):
                found.extend(values)
    return found


def _emit(config, run_id, frames, final):
    callbacks = _callbacks(config)
    assert callbacks
    for callback in callbacks:
        for frame in frames:
            callback.on_llm_new_token("", chunk=frame, run_id=run_id)
        if hasattr(callback, "on_llm_end"):
            callback.on_llm_end(final, run_id=run_id)


def _config_from_call(args, kwargs):
    if args and isinstance(args[0], dict):
        return args[0]
    config = kwargs.get("config")
    return config if isinstance(config, dict) else {}


class _ScriptedProvider:
    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    async def ainvoke(self, _prompt, *args, **kwargs):
        self.calls += 1
        step = self.script.pop(0)
        config = _config_from_call(args, kwargs)
        if step.get("frames"):
            _emit(config, step["run_id"], step["frames"], step["final"])
        if step.get("error"):
            raise step["error"]
        return step["final"]

    async def astream(self, prompt, *args, **kwargs):
        result = await self.ainvoke(prompt, *args, **kwargs)
        yield result


@pytest.fixture(autouse=True)
def _clean_meter():
    bind_meter()
    token = bind_model_usage_observer(None)
    try:
        yield
    finally:
        reset_model_usage_observer(token)
        bind_meter()


def test_duplicate_openai_frames_stay_one_snapshot():
    frame = _frame(16956, 71, cache=0, total=17027)
    state = note_stream_usage(None, frame)
    state = note_stream_usage(state, frame)
    metadata = stream_usage_metadata(state)

    assert metadata["input_tokens"] == 16956
    assert metadata["output_tokens"] == 71
    assert metadata["total_tokens"] == 17027
    assert metadata["input_token_details"]["cache_read"] == 0


def test_real_zero_frame_stays_zero_and_later_zero_does_not_erase():
    zero = stream_usage_metadata(note_stream_usage(None, _frame(0, 0, cache=0, total=0)))
    assert zero["input_tokens"] == 0
    assert zero["output_tokens"] == 0
    assert zero["total_tokens"] == 0
    assert zero["input_token_details"]["cache_read"] == 0

    state = note_stream_usage(None, _frame(120, 3, cache=40, cache_creation=5))
    state = note_stream_usage(state, _frame(0, 8, cache=0, cache_creation=0))
    metadata = stream_usage_metadata(state)
    assert metadata["input_tokens"] == 120
    assert metadata["output_tokens"] == 8
    assert metadata["total_tokens"] == 128
    assert metadata["input_token_details"]["cache_read"] == 40
    assert metadata["input_token_details"]["cache_creation"] == 5


def test_one_object_does_not_add_token_usage_and_usage_metadata():
    observed = usage_frame_from_output(SimpleNamespace(
        response_metadata={"token_usage": {
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "total_tokens": 150,
        }},
        usage_metadata={"input_tokens": 999, "output_tokens": 1, "total_tokens": 1000},
    ))
    assert observed["input_tokens"] == 120
    assert observed["output_tokens"] == 30
    assert observed["total_tokens"] == 150


def _budget(limit):
    return WorkflowTask(
        task_id="task-usage",
        execution_budget=parse_execution_budget({
            "schema": TASK_EXECUTION_BUDGET_SCHEMA,
            "limits": limit,
        }),
    )


def test_budget_counts_duplicate_openai_frames_once():
    frame = _frame(16956, 71, cache=0, total=17027)
    provider = _ScriptedProvider([{
        "run_id": "budget-openai",
        "frames": [frame, frame],
        "final": _summed(33912, 142),
    }])
    task = _budget({
        "max_calls": 2,
        "max_output_tokens_per_call": 1000,
        "max_prompt_tokens": 10_000_000,
        "max_total_tokens": 10_000_000,
    })

    async def scenario():
        token = bind_task_execution_budget(task)
        try:
            wrap_llm_with_execution_budget(provider)
            result = await provider.ainvoke("hello")
            return result
        finally:
            reset_task_execution_budget(token)

    result = asyncio.run(scenario())
    assert result.content == "summed"
    assert result.usage_metadata["input_tokens"] == 33912
    consumed = task.execution_budget["consumed"]
    assert consumed["calls"] == 1
    assert consumed["prompt_tokens"] == 16956
    assert consumed["completion_tokens"] == 71
    assert consumed["total_tokens"] == 17027


def test_budget_merges_anthropic_partial_frames_without_adding_output():
    provider = _ScriptedProvider([{
        "run_id": "budget-anthropic",
        "frames": [
            _frame(120, 3, cache=40, cache_creation=5),
            _frame(0, 8, cache=0, cache_creation=0),
        ],
        "final": _summed(120, 11),
    }])
    task = _budget({
        "max_calls": 2,
        "max_output_tokens_per_call": 1000,
        "max_prompt_tokens": 10_000_000,
        "max_total_tokens": 10_000_000,
    })

    async def scenario():
        token = bind_task_execution_budget(task)
        try:
            wrap_llm_with_execution_budget(provider)
            await provider.ainvoke("hello")
        finally:
            reset_task_execution_budget(token)

    asyncio.run(scenario())
    consumed = task.execution_budget["consumed"]
    assert consumed["prompt_tokens"] == 120
    assert consumed["completion_tokens"] == 8
    assert consumed["total_tokens"] == 128


def test_meter_reports_one_snapshot():
    frame = _frame(16956, 71, cache=0, total=17027)
    provider = _ScriptedProvider([{
        "run_id": "meter-openai",
        "frames": [frame, frame],
        "final": _summed(33912, 142),
    }])
    meter = RecordingMeter()
    seen = []

    async def scenario():
        bind_meter(meter)
        token = bind_model_usage_observer(seen.append)
        try:
            wrap_llm_with_model_call_metering(provider)
            result = await provider.ainvoke("hello")
            return result
        finally:
            reset_model_usage_observer(token)

    result = asyncio.run(scenario())
    assert result.usage_metadata["input_tokens"] == 33912
    assert len(meter.reports) == 1
    usage = meter.reports[0]
    assert (usage.input_tokens, usage.output_tokens, usage.cached_tokens) == (16956, 71, 0)
    assert usage.status == "completed"
    assert seen[0]["usage_metadata"]["input_tokens"] == 16956
    assert seen[0]["usage_metadata"]["output_tokens"] == 71
    assert seen[0]["run_id"] == "meter-openai"


def test_observer_records_one_attempt():
    frame = _frame(4, 1, total=5)
    provider = _ScriptedProvider([{
        "run_id": "meter-none",
        "frames": [frame, frame],
        "final": _summed(8, 2),
    }])
    seen = []

    async def scenario():
        token = bind_model_usage_observer(seen.append)
        try:
            wrap_llm_with_model_call_metering(provider)
            await provider.ainvoke("hello")
        finally:
            reset_model_usage_observer(token)

    asyncio.run(scenario())
    assert len(seen) == 1
    assert seen[0]["usage_metadata"]["input_tokens"] == 4
    assert seen[0]["usage_metadata"]["output_tokens"] == 1
    assert seen[0]["status"] == "completed"


def test_meter_keeps_seen_usage_on_failure_and_leaves_unseen_usage_unknown():
    provider = _ScriptedProvider([
        {"run_id": "fail-unseen", "final": _summed(9, 9), "error": RuntimeError("down")},
        {
            "run_id": "fail-seen",
            "frames": [_frame(9, 4, cache=1)],
            "final": _summed(18, 8),
            "error": RuntimeError("down"),
        },
        {"run_id": "ok", "frames": [_frame(5, 2)], "final": _summed(5, 2)},
    ])
    meter = RecordingMeter()

    async def scenario():
        bind_meter(meter)
        wrap_llm_with_model_call_metering(provider)
        with pytest.raises(RuntimeError):
            await provider.ainvoke("one")
        with pytest.raises(RuntimeError):
            await provider.ainvoke("two")
        await provider.ainvoke("three")

    asyncio.run(scenario())
    unseen, seen, done = meter.reports
    assert unseen.status == "failed"
    assert unseen.input_tokens is None and unseen.output_tokens is None
    assert seen.status == "failed"
    assert (seen.input_tokens, seen.output_tokens, seen.cached_tokens) == (9, 4, 1)
    assert done.status == "completed"
    assert (done.input_tokens, done.output_tokens) == (5, 2)


def test_cancelled_stream_keeps_one_copy_of_frames_already_seen():
    frame = _frame(16956, 71, cache=0, total=17027)
    started = asyncio.Event()

    class _Provider:
        async def astream(self, _prompt, *args, **kwargs):
            config = _config_from_call(args, kwargs)
            _emit(config, "cancel-run", [frame, frame], _summed(33912, 142))
            yield frame
            yield frame
            started.set()
            await asyncio.Event().wait()

    meter = RecordingMeter()

    async def scenario():
        bind_meter(meter)
        provider = _Provider()
        wrap_llm_with_model_call_metering(provider)

        async def consume():
            async for _chunk in provider.astream("hello"):
                pass

        work = asyncio.create_task(consume())
        await asyncio.wait_for(started.wait(), 2)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work

    asyncio.run(scenario())
    assert len(meter.reports) == 1
    usage = meter.reports[0]
    assert usage.status == "cancelled"
    assert (usage.input_tokens, usage.output_tokens) == (16956, 71)
