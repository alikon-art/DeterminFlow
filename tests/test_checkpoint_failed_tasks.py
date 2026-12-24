"""Failed native tasks resume in place, retaining successful sibling writes."""
from __future__ import annotations

import asyncio
from collections import Counter
from typing import Annotated

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, StructuredTool

from src.agent.session import AgentSession
from src.agent.session_checkpoint import UNKNOWN_TOOL_SEMANTICS, CheckpointResumeRequired
from src.core.llm_client import _wrap_llm_with_retry
from src.core.tool_resolution import pending_tool_resolution
from src.session.context import get_session_context
from tests.test_session_checkpoint import checkpoint_execution_reference
from tests.test_session_checkpoint import build_session, install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel


@pytest.mark.parametrize("backend", ["sqlite"])
def test_failed_sibling_reuses_native_pending_write_and_original_call_ids(monkeypatch, tmp_path, backend, caplog):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = Counter()
            observed_ids = []
            successful_write = asyncio.Event()
            original_put = saver.aput_writes

            async def observe_put(config, writes, task_id, task_path=""):
                await original_put(config, writes, task_id, task_path)
                if any(channel == "messages" and any(
                    isinstance(item, ToolMessage) and item.tool_call_id == "good-id"
                    for item in (value if isinstance(value, list) else [value])
                ) for channel, value in writes):
                    successful_write.set()

            monkeypatch.setattr(saver, "aput_writes", observe_put)

            async def write(key: str, tool_call_id: Annotated[str, InjectedToolCallId]):
                calls[key] += 1
                observed_ids.append((key, tool_call_id, get_session_context()["tool_call_id"]))
                if key == "bad" and calls[key] == 1:
                    # This is the real native pending-write commit boundary,
                    # not an assumption about callback or coroutine timing.
                    await asyncio.wait_for(successful_write.wait(), timeout=5)
                    raise RuntimeError("fake tool retries exhausted")
                return f"persisted {key} result"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            first = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(
                content="", tool_calls=[
                    {"id": "good-id", "name": "write", "args": {"key": "good"}},
                    {"id": "bad-id", "name": "write", "args": {"key": "bad"}},
                ],
            )])
            failed_events = []
            async def failed_callback(event):
                failed_events.append(event)
            with pytest.raises(RuntimeError, match="exhausted"):
                await first.send_message("original input", failed_callback, max_rounds=4)
            assert calls == {"good": 1, "bad": 1}
            native = await saver.aget_tuple(first._checkpoint_config())
            assert any(channel == "__error__" for _, channel, _ in native.pending_writes)
            assert any(channel == "messages" and any(
                isinstance(item, ToolMessage) and item.tool_call_id == "good-id"
                for item in (value if isinstance(value, list) else [value])
            ) for _, channel, value in native.pending_writes)
            assert sum(event["type"] == "stream_end" for event in failed_events) == 1
            before = dict(first.session_checkpoint)
            await first.async_save(force=True, strict=True)

            restored = AgentSession.load(first.session_id)
            restored.setup_graph(ScriptedModel(responses=[AIMessage(content="recovered")]), [tool])
            with pytest.raises(CheckpointResumeRequired):
                await restored.send_message("must not replace the failed input")
            snapshot = await restored.refresh_checkpoint_projection()
            assert restored.checkpoint_recovery_info(snapshot) == {
                "unknown_tool_calls": [{"name": "write", "tool_call_id": "bad-id"}],
                "unknown_tool_semantics": UNKNOWN_TOOL_SEMANTICS,
            }
            resumed_events = []
            async def resumed_callback(event):
                resumed_events.append(event)
            assert await restored.resume_checkpoint(resumed_callback) == "recovered"
            assert restored.session_id == first.session_id
            assert checkpoint_execution_reference(restored.session_checkpoint) == checkpoint_execution_reference(before)
            assert calls == {"good": 1, "bad": 2}
            assert observed_ids == [
                ("good", "good-id", "good-id"), ("bad", "bad-id", "bad-id"),
                ("bad", "bad-id", "bad-id"),
            ]
            assert sum(isinstance(item, HumanMessage) for item in restored.lc_messages) == 1
            results = [item for item in restored.lc_messages if isinstance(item, ToolMessage)]
            assert sorted(item.tool_call_id for item in results) == ["bad-id", "good-id"]
            assert sum(entry["type"] == "tool" for entry in restored.record) == 2
            assert sum(event["type"] == "stream_end" for event in resumed_events) == 1
            start = next(event for event in resumed_events if event["type"] == "stream_start")
            assert start["checkpoint_recovery"]["unknown_tool_calls"] == [
                {"name": "write", "tool_call_id": "bad-id"},
            ]
            assert "bad-id" in caplog.text and UNKNOWN_TOOL_SEMANTICS in caplog.text
    asyncio.run(scenario())


class ExhaustedModel(ScriptedModel):
    failed_attempts: int = 0

    def _next(self, kwargs):
        if self.position >= len(self.responses):
            self.failed_attempts += 1
            raise RuntimeError("fake provider unavailable")
        return super()._next(kwargs)


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("after_tool", [False, True])
def test_model_retry_exhaustion_resumes_original_node(monkeypatch, tmp_path, backend, after_tool):
    from src.core.model_step_retry import ModelStepRetryPolicy, override_model_retry_runtime

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = []
            async def write():
                calls.append("write")
                return "durable result"
            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            response = AIMessage(content="", tool_calls=[{"id": "write-id", "name": "write", "args": {}}])
            model = ExhaustedModel(responses=[response] if after_tool else [])
            _wrap_llm_with_retry(model, {"max_retries": 2, "delays": [0, 0]})
            original = build_session(monkeypatch, tmp_path, tools=[tool])
            original.setup_graph(model, [tool])
            events = []
            async def callback(event):
                events.append(event)
            with override_model_retry_runtime(
                policy=ModelStepRetryPolicy(
                    budget_seconds=900, initial_delay=0, max_delay=0, jitter=0.0, unclassified_max_retries=2,
                ),
            ):
                with pytest.raises(RuntimeError, match="provider unavailable"):
                    await original.send_message("keep this input", callback, max_rounds=4)
            assert model.failed_attempts == 3
            assert sum(event["type"] == "stream_end" for event in events) == 1
            await original.async_save(force=True, strict=True)
            resumed = AgentSession.load(original.session_id)
            resumed.setup_graph(ScriptedModel(responses=[AIMessage(content="continued model")]), [tool])
            state = await resumed.refresh_checkpoint_projection()
            assert state.next == ("llm",)
            assert resumed.checkpoint_recovery_info(state)["unknown_tool_calls"] == []
            assert await resumed.resume_checkpoint() == "continued model"
            assert resumed.session_checkpoint["turn_id"] == original.session_checkpoint["turn_id"]
            assert sum(entry["type"] == "user" for entry in resumed.record) == 1
            assert calls == (["write"] if after_tool else [])
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_tool_join_waits_for_all_siblings_and_keeps_resolution_stop(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            both_started = asyncio.Event()
            started = set()
            async def run(key: str, tool_call_id: Annotated[str, InjectedToolCallId]):
                started.add(key)
                if len(started) == 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), timeout=5)
                if key == "pending":
                    return pending_tool_resolution(tool_call_id=tool_call_id, name="run", metadata={"kind": "fake"})
                return "sibling complete"
            tool = StructuredTool.from_function(coroutine=run, name="run", description="Fake parallel tool")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "pending-id", "name": "run", "args": {"key": "pending"}},
                {"id": "complete-id", "name": "run", "args": {"key": "complete"}},
            ])])
            await session.send_message("start", max_rounds=4)
            assert started == {"pending", "complete"}
            assert session.status == "awaiting_tool_resolution"
            snapshot = await session._checkpoint_snapshot()
            assert not snapshot.next
            assert session.checkpoint_recovery_info(snapshot)["unknown_tool_calls"] == []
            assert len([item for item in snapshot.values["messages"] if isinstance(item, ToolMessage)]) == 2
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_unknown_without_durable_result_does_not_claim_actual_dispatch(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = []
            async def effect():
                calls.append("effect")
                return "result"
            tool = StructuredTool.from_function(coroutine=effect, name="effect", description="Fake effect")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "not-dispatched", "name": "effect", "args": {}},
            ])])
            session._checkpoint_saver = saver
            session.compiled_graph = session._checkpoint_graph_builder.compile(
                checkpointer=saver, interrupt_before=["tools"],
            )
            await session.send_message("input", max_rounds=4)
            assert calls == []
            snapshot = await session._checkpoint_snapshot()
            assert session.checkpoint_recovery_info(snapshot) == {
                "unknown_tool_calls": [{"name": "effect", "tool_call_id": "not-dispatched"}],
                "unknown_tool_semantics": "可能已派发，但没有持久化结果，无法确认是否产生副作用",
            }
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_stage2_aggregate_tools_checkpoint_remains_resumable_without_migration(monkeypatch, tmp_path, backend):
    from src.core.graph_builder import build_graph
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = []
            async def write(key: str):
                calls.append((key, get_session_context()["tool_call_id"]))
                return f"result {key}"
            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake effect")
            model = ScriptedModel(responses=[AIMessage(content="", tool_calls=[
                {"id": "old-a", "name": "write", "args": {"key": "a"}},
                {"id": "old-b", "name": "write", "args": {"key": "b"}},
            ])])
            original = build_session(monkeypatch, tmp_path, tools=[tool])
            # This fixture represents a real pre-branch aggregate-tools graph,
            # without Stage 5's newly written before-input reference registry.
            original._before_checkpoint_input = no_op
            original._checkpoint_saver = saver
            # The stage-2 structure has one aggregate tools task whose input is
            # the full graph state. Its existing native tables stay untouched.
            original.compiled_graph = build_graph(model, [tool], checkpointed=False).compile(
                checkpointer=saver, interrupt_before=["tools"],
            )
            await original.send_message("stage2 input", max_rounds=4)
            original.session_checkpoint.pop("kind")
            await original.async_save(force=True, strict=True)
            saved = await saver.aget_tuple(original._checkpoint_config())
            assert saved is not None
            restored = AgentSession.load(original.session_id)
            restored.setup_graph(ScriptedModel(responses=[AIMessage(content="stage3 continued")]), [tool])
            snapshot = await restored._checkpoint_snapshot()
            assert snapshot.next == ("tools",) and len(snapshot.tasks) == 1
            assert calls == []
            assert await restored.resume_checkpoint() == "stage3 continued"
            assert sorted(calls) == [("a", "old-a"), ("b", "old-b")]
            assert checkpoint_execution_reference(restored.session_checkpoint) == checkpoint_execution_reference(original.session_checkpoint)
            assert sum(entry["type"] == "user" for entry in restored.record) == 1
            history = [item async for item in saver.alist(original._checkpoint_config())]
            assert history == []  # The final Session JSON now acknowledges and deletes this turn.
            assert restored.session_checkpoint["result_saved_turn_id"] == restored.session_checkpoint["turn_id"]
    asyncio.run(scenario())
