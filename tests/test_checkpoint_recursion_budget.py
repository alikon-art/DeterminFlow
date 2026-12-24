"""Keep the legacy business budget when native tools gain a join superstep."""
from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

import src.agent.session as session_module
import src.config as config
from src.agent.session import AgentSession
from src.agent.session_checkpoint import checkpoint_graph_recursion_limit
from src.core.graph_builder import build_graph
from tests.test_session_checkpoint import checkpoint_execution_reference
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


def tool_requests(count, *, prefix):
    return [AIMessage(content="", tool_calls=[{
        "id": f"{prefix}-{index}", "name": "write", "args": {},
    }]) for index in range(count)]


def pause_options(phase, checkpointed):
    if phase == "fresh":
        return {}
    if phase == "join":
        return ({"interrupt_before": ["tools_complete"]} if checkpointed
                else {"interrupt_after": ["tools"]})
    return {"interrupt_before": [phase]}


# Each entry point needs both parities: fresh input has no resume offset,
# llm/tool resumes start on different sides of the cycle, and join consumes
# a native step without a call. Use both minimum budgets and repeated joins.
@pytest.mark.parametrize("phase,configured_limit", [
    ("fresh", 1), ("fresh", 6),
    ("llm", 2), ("llm", 5),
    ("tools", 1), ("tools", 6),
    ("join", 2), ("join", 5),
])
def test_native_join_preserves_legacy_actual_call_limit(phase, configured_limit):
    """Exercise 1.2.8's odd/even fresh and input=None boundary, not just math."""
    async def scenario():
        saver = InMemorySaver()
        evidence = []
        for checkpointed in (False, True):
            tool_calls = []

            async def write():
                tool_calls.append("write")
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            model = ScriptedModel(responses=tool_requests(30, prefix=uuid4().hex))
            builder = build_graph(model, [tool], checkpointed=checkpointed)
            cfg = {"configurable": {"thread_id": uuid4().hex}, "recursion_limit": 100}
            initial_state = {
                "messages": [HumanMessage(content="budget probe")], "session_id": "budget-probe",
                "remaining_rounds": 100, "status": "running", "metadata": {}, "agent_type": "test",
            }
            if phase != "fresh":
                paused = builder.compile(checkpointer=saver, **pause_options(phase, checkpointed))
                await paused.ainvoke(initial_state, cfg, durability="sync")
                snapshot = await paused.aget_state(cfg)
                expected_next = "tools_complete" if phase == "join" and checkpointed else "llm" if phase == "join" else phase
                assert set(snapshot.next) == {expected_next}
                initial_state = None
            else:
                snapshot = None
            before = (model.position, len(tool_calls))
            limit = checkpoint_graph_recursion_limit(
                configured_limit, resume_next=snapshot.next if snapshot else None,
            ) if checkpointed else configured_limit
            graph = builder.compile(checkpointer=saver)
            with pytest.raises(GraphRecursionError):
                await graph.ainvoke(initial_state, {**cfg, "recursion_limit": limit}, durability="sync")
            after = await graph.aget_state(cfg)
            counts = (model.position - before[0], len(tool_calls) - before[1])
            business_slots = configured_limit + (2 if phase != "fresh" else 0)
            expected_models = (business_slots + (phase != "tools")) // 2
            assert counts == (expected_models, business_slots - expected_models)
            assert after.values["remaining_rounds"] == 100 - model.position
            # A pending join carries no model/tool execution. Normalize it
            # to the llm phase when comparing the legacy graph boundary.
            next_phase = tuple("llm" if item == "tools_complete" else item for item in after.next)
            evidence.append((counts, next_phase))
        assert evidence[0] == evidence[1]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("enabled", [False, True])
def test_nine_tool_batches_and_final_answer_keep_configured_budget(monkeypatch, tmp_path, backend, enabled):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", enabled)
            monkeypatch.setattr(session_module, "LANGGRAPH_RECURSION_LIMIT", 25)
            calls = []

            async def write():
                calls.append("write")
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            session = build_session(monkeypatch, tmp_path, tools=[tool])
            session.runtime_scope = "workflow"  # Inspect END before recipient acknowledgement.
            model = ScriptedModel(responses=[*tool_requests(9, prefix=uuid4().hex), AIMessage(content="finished")])
            session.setup_graph(model, [tool])
            limits = []
            original_stream = session.compiled_graph.astream_events
            # _ensure_checkpoint_graph compiles the native graph before invoke.
            if enabled:
                await session._ensure_checkpoint_graph()
                original_stream = session.compiled_graph.astream_events

            async def observe_stream(*args, **kwargs):
                limits.append(kwargs["config"]["recursion_limit"])
                async for event in original_stream(*args, **kwargs):
                    yield event

            monkeypatch.setattr(session.compiled_graph, "astream_events", observe_stream)
            events = []

            async def callback(event):
                events.append(event)

            assert await session.send_message("nine tools then answer", callback, max_rounds=10, checkpoint_recipient={"kind": "workflow"}) == "finished"
            assert (model.position, len(calls)) == (10, 9)
            assert limits == [37 if enabled else 25]
            assert session_module.LANGGRAPH_RECURSION_LIMIT == 25
            assert sum(event["type"] == "stream_end" for event in events) == 1
            if enabled:
                snapshot = await session._checkpoint_snapshot()
                assert snapshot.values["remaining_rounds"] == 1
                assert snapshot.values["metadata"]["max_rounds"] == 10
                assert not snapshot.next
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_session_still_stops_at_configured_business_limit(monkeypatch, tmp_path, backend, caplog):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "LANGGRAPH_RECURSION_LIMIT", 4)
            calls = []

            async def write():
                calls.append("write")
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            model = ScriptedModel(responses=tool_requests(12, prefix=uuid4().hex))
            session = build_session(monkeypatch, tmp_path, tools=[tool])
            session.setup_graph(model, [tool])
            events = []

            async def callback(event):
                events.append(event)

            assert await session.send_message("bounded", callback, max_rounds=100) == ""
            assert (model.position, len(calls)) == (2, 2)
            terminal = [event for event in events if event["type"] == "stream_end"]
            assert len(terminal) == 1 and terminal[0]["outcome"] == "failed"
            assert terminal[0]["error"]["code"] == "execution_limit"
            display = next(entry for entry in session.record if entry["type"] == "recursion_limit_reached")
            assert display["limit"] == 4
            assert "limit=4, native_limit=6" in caplog.text
            snapshot = await session._checkpoint_snapshot()
            assert snapshot.next == ("llm",)
            assert snapshot.values["remaining_rounds"] == 98
            assert snapshot.values["metadata"]["max_rounds"] == 100
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("phase", ["llm", "tools", "join"])
def test_session_resume_does_not_reset_remaining_rounds(monkeypatch, tmp_path, backend, phase):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "LANGGRAPH_RECURSION_LIMIT", 25)
            calls = []

            async def write():
                calls.append("write")
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            original = build_session(monkeypatch, tmp_path, tools=[tool], responses=tool_requests(1, prefix="original"))
            original.runtime_scope = "workflow"  # Inspect END before recipient acknowledgement.
            original._checkpoint_saver = saver
            # Stop after one model request has consumed a round in every phase.
            options = ({"interrupt_after": ["tools_complete"]} if phase == "llm"
                       else pause_options(phase, True))
            original.compiled_graph = original._checkpoint_graph_builder.compile(checkpointer=saver, **options)
            await original.send_message("keep rounds", max_rounds=4, checkpoint_recipient={"kind": "workflow"})
            snapshot = await original._checkpoint_snapshot()
            assert snapshot.values["remaining_rounds"] == 3
            expected_next = "tools_complete" if phase == "join" else phase
            assert set(snapshot.next) == {expected_next}
            reference = dict(original.session_checkpoint)
            await original.async_save(force=True, strict=True)

            restored = AgentSession.load(original.session_id)
            model = ScriptedModel(responses=tool_requests(8, prefix=uuid4().hex))
            restored.setup_graph(model, [tool])
            await restored._ensure_checkpoint_graph()
            original_stream = restored.compiled_graph.astream_events
            limits = []

            async def observe_stream(*args, **kwargs):
                limits.append(kwargs["config"]["recursion_limit"])
                async for event in original_stream(*args, **kwargs):
                    yield event

            monkeypatch.setattr(restored.compiled_graph, "astream_events", observe_stream)
            await restored.resume_checkpoint()
            assert limits == [38 if phase == "llm" else 39]
            assert restored.session_id == original.session_id
            assert checkpoint_execution_reference(restored.session_checkpoint) == checkpoint_execution_reference(reference)
            assert model.position == 3
            assert len(calls) == 3
            snapshot = await restored._checkpoint_snapshot()
            assert snapshot.values["remaining_rounds"] == 0
            assert snapshot.values["metadata"]["max_rounds"] == 4
            assert not snapshot.next
    asyncio.run(scenario())
