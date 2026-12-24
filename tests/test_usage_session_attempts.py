"""Session ledger records each real model attempt once."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from src.agent.session import AgentSession
from src.compression.checker import CompressionDecision, CompressionStrategy
from src.core import model_call_metering as metering
from src.core.model_call_metering import (
    active_model_usage_observer,
    reset_model_usage_observer,
    wrap_llm_with_model_call_metering,
)


def _frame(prompt, completion, *, cache=None, total=None):
    metadata = {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": prompt + completion if total is None else total,
    }
    if cache is not None:
        metadata["input_token_details"] = {"cache_read": cache}
    return SimpleNamespace(usage_metadata=metadata, response_metadata={"id": "chatcmpl-1"})


def _message(content, prompt, completion, *, cache=0, tool_calls=None):
    metadata = {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": prompt + completion,
        "input_token_details": {"cache_read": cache},
    }
    return AIMessage(
        content=content,
        usage_metadata=metadata,
        response_metadata={"id": "chatcmpl-1", "token_usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }},
        tool_calls=tool_calls or [],
    )


class _Graph:
    def __init__(self, events=None, error=None, before_events=None):
        self.events = list(events or [])
        self.error = error
        self.before_events = before_events

    async def astream_events(self, _state, **_kwargs):
        if self.before_events is not None:
            await self.before_events()
        for event in self.events:
            yield event
        if self.error is not None:
            raise self.error


def _session(session_id="usage-session"):
    session = AgentSession(
        session_id=session_id,
        session_type="sub",
        agent_type="demo.writer",
    )
    session.model_id = "deepseek:deepseek-v4-pro"
    session.compiled_graph = _Graph()

    async def _no_save(*_args, **_kwargs):
        return None

    session.async_save = _no_save
    return session


def _events(run_id, frames, output):
    events = [{"event": "on_chat_model_start", "run_id": run_id, "data": {}}]
    events.extend(
        {"event": "on_chat_model_stream", "run_id": run_id, "data": {"chunk": frame}}
        for frame in frames
    )
    events.append({"event": "on_chat_model_end", "run_id": run_id, "data": {"output": output}})
    return events


async def _invoke(session):
    async with session._invocation_scope(checkpoint_recipient={"kind": "session"}):
        await session._invoke_graph("hello", None, 1)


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


def _call_config(args, kwargs):
    if args and isinstance(args[0], dict):
        return args[0]
    config = kwargs.get("config")
    return config if isinstance(config, dict) else {}


@pytest.fixture(autouse=True)
def _quiet_compression(monkeypatch):
    class Checker:
        def pre_check(self, **_kwargs):
            return CompressionDecision(CompressionStrategy.NONE, "skip")

        def hard_limit_exceeded(self, **_kwargs):
            return False

    class Scheduler:
        async def execute(self, **_kwargs):
            raise AssertionError("this test did not expect compression")

    monkeypatch.setattr("src.agent.session.get_compression_checker", lambda: Checker())
    monkeypatch.setattr("src.agent.session.get_compression_scheduler", lambda: Scheduler())
    yield


def _calls(session):
    return session.get_token_usage_calls()


def test_direct_extract_keeps_real_zero_and_skips_unknown_cumulative():
    measured = _session("usage-zero")
    asyncio.run(measured._extract_and_broadcast_token_usage(
        _frame(0, 0, cache=0, total=0), None, run_id="run-zero",
    ))
    zero = _calls(measured)[0]
    assert zero["usage_status"] == "complete"
    assert (zero["prompt_tokens"], zero["completion_tokens"], zero["cached_tokens"]) == (0, 0, 0)
    assert measured.get_cumulative_token_usage()["deepseek:deepseek-v4-pro"]["call_count"] == 1

    unknown = _session("usage-unknown")
    asyncio.run(unknown._extract_and_broadcast_token_usage(
        SimpleNamespace(response_metadata={}, usage_metadata=None),
        None,
        run_id="run-unknown",
    ))
    call = _calls(unknown)[0]
    assert call["usage_status"] == "incomplete"
    assert call["missing_usage_fields"] == ["prompt_tokens", "completion_tokens"]
    assert unknown.get_cumulative_token_usage() == {}

    mismatch = _session("usage-mismatch")
    asyncio.run(mismatch._extract_and_broadcast_token_usage(
        SimpleNamespace(
            response_metadata={"token_usage": {
                "prompt_tokens": 20,
                "completion_tokens": 10,
                "total_tokens": 999,
            }},
            usage_metadata=None,
        ),
        None,
        run_id="run-mismatch",
    ))
    assert _calls(mismatch)[0]["usage_errors"] == ["total_tokens_mismatch"]
    assert mismatch.get_cumulative_token_usage()["deepseek:deepseek-v4-pro"]["total_tokens"] == 999


def test_graph_counts_duplicate_openai_frames_once():
    session = _session()
    output = _message("answer", 33912, 142)
    frame = _frame(16956, 71, cache=0, total=17027)
    session.compiled_graph = _Graph(_events("run-openai", [frame, frame], output))

    asyncio.run(_invoke(session))

    assert len(_calls(session)) == 1
    call = _calls(session)[0]
    assert (call["prompt_tokens"], call["completion_tokens"], call["total_tokens"]) == (16956, 71, 17027)
    assert call["cached_tokens"] == 0
    assert call["usage_status"] == "complete"
    cumulative = session.get_cumulative_token_usage()["deepseek:deepseek-v4-pro"]
    assert cumulative["prompt_tokens"] == 16956
    assert cumulative["call_count"] == 1
    assert output.usage_metadata["input_tokens"] == 33912
    assert [item["content"] for item in session.record if item["type"] == "assistant"] == ["answer"]


def test_graph_merges_anthropic_partial_frames_without_adding_output():
    session = _session()
    output = _message("partial", 0, 16, cache=0)
    session.compiled_graph = _Graph(_events("run-anthropic", [
        _frame(120, 3, cache=40),
        _frame(0, 8, cache=0),
    ], output))

    asyncio.run(_invoke(session))

    call = _calls(session)[0]
    assert call["prompt_tokens"] == 120
    assert call["completion_tokens"] == 8
    assert call["total_tokens"] == 128
    assert call["cached_tokens"] == 40
    assert call["usage_status"] == "complete"
    assert output.usage_metadata["output_tokens"] == 16


def test_compression_summary_and_following_model_each_count_once(monkeypatch):
    session = _session("usage-compress")
    summary_frame = _frame(16956, 71, cache=0, total=17027)
    provider_seen = []

    class Provider:
        async def ainvoke(self, _prompt, *args, **kwargs):
            callbacks = _callbacks(_call_config(args, kwargs))
            assert callbacks
            for callback in callbacks:
                callback.on_llm_new_token("", chunk=summary_frame, run_id="summary-1")
                callback.on_llm_new_token("", chunk=summary_frame, run_id="summary-1")
                callback.on_llm_end(_message("summary", 33912, 142), run_id="summary-1")
            provider_seen.append(True)
            return _message("summary", 33912, 142)

    provider = Provider()
    wrap_llm_with_model_call_metering(provider)

    class Checker:
        def pre_check(self, **_kwargs):
            return CompressionDecision(CompressionStrategy.FULL, "test summary")

        def hard_limit_exceeded(self, **_kwargs):
            return False

    class Scheduler:
        async def execute(self, *, messages, **_kwargs):
            await provider.ainvoke("summarize")
            return messages

    monkeypatch.setattr("src.agent.session.get_compression_checker", lambda: Checker())
    monkeypatch.setattr("src.agent.session.get_compression_scheduler", lambda: Scheduler())
    session.compiled_graph = _Graph(_events(
        "model-2",
        [_frame(3, 1, total=4), _frame(3, 1, total=4)],
        _message("next", 6, 2),
    ))

    asyncio.run(_invoke(session))

    assert provider_seen == [True]
    assert [(item["run_id"], item["prompt_tokens"], item["completion_tokens"]) for item in _calls(session)] == [
        ("summary-1", 16956, 71),
        ("model-2", 3, 1),
    ]
    cumulative = session.get_cumulative_token_usage()["deepseek:deepseek-v4-pro"]
    assert cumulative["call_count"] == 2
    assert cumulative["prompt_tokens"] == 16959


def test_failed_attempt_keeps_seen_usage_and_unseen_stays_unknown():
    seen = _session("usage-fail-seen")
    seen.compiled_graph = _Graph(
        events=[
            {"event": "on_chat_model_start", "run_id": "fail-seen", "data": {}},
            {"event": "on_chat_model_stream", "run_id": "fail-seen", "data": {"chunk": _frame(11, 6, cache=2)}},
        ],
        error=RuntimeError("provider failed"),
    )
    with pytest.raises(RuntimeError):
        asyncio.run(_invoke(seen))
    call = _calls(seen)[0]
    assert (call["prompt_tokens"], call["completion_tokens"], call["cached_tokens"]) == (11, 6, 2)
    assert seen.get_cumulative_token_usage()["deepseek:deepseek-v4-pro"]["call_count"] == 1

    unseen = _session("usage-fail-unseen")
    unseen.compiled_graph = _Graph(
        events=[{"event": "on_chat_model_start", "run_id": "fail-unseen", "data": {}}],
        error=RuntimeError("provider failed"),
    )
    with pytest.raises(RuntimeError):
        asyncio.run(_invoke(unseen))
    assert _calls(unseen)[0]["usage_status"] == "incomplete"
    assert unseen.get_cumulative_token_usage() == {}


def test_abort_records_the_attempt_once_without_waiting_for_end():
    session = _session("usage-abort")
    output = _message("late", 30, 4)

    async def events(_state, **_kwargs):
        yield {"event": "on_chat_model_start", "run_id": "abort-1", "data": {}}
        yield {"event": "on_chat_model_stream", "run_id": "abort-1", "data": {"chunk": _frame(15, 2)}}
        session._abort_requested = True
        yield {"event": "on_chat_model_end", "run_id": "abort-1", "data": {"output": output}}

    session.compiled_graph.astream_events = events
    asyncio.run(_invoke(session))
    assert len(_calls(session)) == 1
    assert _calls(session)[0]["prompt_tokens"] == 15
    assert _calls(session)[0]["completion_tokens"] == 2
    assert [item["type"] for item in session.record if item["type"] == "assistant"] == []


def test_cancel_resets_observer_and_keeps_seen_usage(monkeypatch):
    session = _session("usage-cancel")
    started = asyncio.Event()
    seen = []

    async def events(_state, **_kwargs):
        yield {"event": "on_chat_model_start", "run_id": "cancel-1", "data": {}}
        yield {"event": "on_chat_model_stream", "run_id": "cancel-1", "data": {"chunk": _frame(8, 3)}}
        started.set()
        await asyncio.Event().wait()

    session.compiled_graph.astream_events = events

    def spy(token):
        reset_model_usage_observer(token)
        seen.append(active_model_usage_observer())

    monkeypatch.setattr("src.agent.session.reset_model_usage_observer", spy)

    async def scenario():
        task = asyncio.create_task(_invoke(session))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert seen
    assert seen[-1] is None
    assert len(_calls(session)) == 1
    assert (_calls(session)[0]["prompt_tokens"], _calls(session)[0]["completion_tokens"]) == (8, 3)


def test_retry_attempts_remain_separate_rows(monkeypatch):
    session = _session("usage-retry")
    calls = {"n": 0}

    class Provider:
        async def ainvoke(self, _prompt, *args, **kwargs):
            calls["n"] += 1
            callbacks = _callbacks(_call_config(args, kwargs))
            assert callbacks
            if calls["n"] == 1:
                for callback in callbacks:
                    callback.on_llm_new_token("", chunk=_frame(9, 4), run_id="retry-1")
                    callback.on_llm_end(_message("bad", 18, 8), run_id="retry-1")
                raise RuntimeError("temporary")
            for callback in callbacks:
                callback.on_llm_new_token("", chunk=_frame(5, 2), run_id="retry-2")
                callback.on_llm_end(_message("ok", 5, 2), run_id="retry-2")
            return _message("ok", 5, 2)

    provider = Provider()
    wrap_llm_with_model_call_metering(provider)

    class Checker:
        def pre_check(self, **_kwargs):
            return CompressionDecision(CompressionStrategy.FULL, "retry summary")

        def hard_limit_exceeded(self, **_kwargs):
            return False

    class Scheduler:
        async def execute(self, *, messages, **_kwargs):
            try:
                await provider.ainvoke("summary")
            except RuntimeError:
                await provider.ainvoke("summary")
            return messages

    monkeypatch.setattr("src.agent.session.get_compression_checker", lambda: Checker())
    monkeypatch.setattr("src.agent.session.get_compression_scheduler", lambda: Scheduler())
    session.compiled_graph = _Graph([])
    asyncio.run(_invoke(session))
    assert [(item["run_id"], item["prompt_tokens"], item["completion_tokens"]) for item in _calls(session)] == [
        ("retry-1", 9, 4),
        ("retry-2", 5, 2),
    ]


def test_two_sessions_do_not_share_usage_rows():
    first = _session("usage-a")
    second = _session("usage-b")
    first.compiled_graph = _Graph(_events("run-a", [_frame(16956, 71), _frame(16956, 71)], _message("a", 33912, 142)))
    second.compiled_graph = _Graph(_events("run-b", [_frame(3, 4)], _message("b", 3, 4)))

    async def scenario():
        await asyncio.gather(_invoke(first), _invoke(second))

    asyncio.run(scenario())
    assert _calls(first)[0]["prompt_tokens"] == 16956
    assert _calls(second)[0]["prompt_tokens"] == 3
    assert _calls(first)[0]["run_id"] == "run-a"
    assert len(_calls(first)) == len(_calls(second)) == 1


def test_observer_write_still_routes_tools_and_second_end_does_not_repeat():
    session = _session("usage-tools")
    frame = _frame(16956, 71, cache=0, total=17027)
    output = _message(
        "tool-call",
        33912,
        142,
        tool_calls=[{"id": "call-1", "name": "write", "args": {}}],
    )
    started = asyncio.Event()

    class Provider:
        async def ainvoke(self, _prompt, *args, **kwargs):
            callbacks = _callbacks(_call_config(args, kwargs))
            assert callbacks
            for callback in callbacks:
                callback.on_llm_new_token("", chunk=frame, run_id="run-tool")
                callback.on_llm_new_token("", chunk=frame, run_id="run-tool")
                callback.on_llm_end(output, run_id="run-tool")
            started.set()
            return output

    provider = Provider()
    wrap_llm_with_model_call_metering(provider)

    async def before_events():
        await provider.ainvoke("answer")

    session.compiled_graph = _Graph(
        events=[
            {"event": "on_chat_model_start", "run_id": "run-tool", "data": {}},
            {"event": "on_chat_model_end", "run_id": "run-tool", "data": {"output": output}},
            {"event": "on_chat_model_end", "run_id": "run-tool", "data": {"output": output}},
            {
                "event": "on_tool_start",
                "run_id": "node-1",
                "name": "write",
                "data": {"input": {}, "tool_call_id": "call-1"},
            },
            {
                "event": "on_tool_end",
                "run_id": "node-1",
                "name": "write",
                "data": {"output": ToolMessage(content="wrote-chapter", tool_call_id="call-1")},
            },
        ],
        before_events=before_events,
    )

    asyncio.run(_invoke(session))

    assert started.is_set()
    assert len(_calls(session)) == 1
    assert _calls(session)[0]["prompt_tokens"] == 16956
    assert _calls(session)[0]["completion_tokens"] == 71
    assert output.usage_metadata["input_tokens"] == 33912
    assert [item["content"] for item in session.record if item["type"] == "assistant"] == ["tool-call"]
    assert [item["content"] for item in session.record if item["type"] == "tool"] == ["wrote-chapter"]
    assert session._usage_rows_awaiting_output == set()


def test_replayed_end_does_not_append_another_message_or_usage_row():
    session = _session("usage-replay")
    asyncio.run(session._extract_and_broadcast_token_usage(
        _frame(16956, 71, cache=0, total=17027), None, run_id="run-replay",
    ))
    session._usage_rows_awaiting_output.clear()
    output = _message("replayed", 33912, 142)
    session.compiled_graph = _Graph([
        {"event": "on_chat_model_end", "run_id": "run-replay", "data": {"output": output}},
    ])

    asyncio.run(_invoke(session))

    assert len(_calls(session)) == 1
    assert _calls(session)[0]["prompt_tokens"] == 16956
    assert [item["type"] for item in session.record if item["type"] == "assistant"] == []
