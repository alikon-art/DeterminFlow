"""Native input checkpoints survive a kill before __start__ projects state."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

import src.agent.session as session_module
from src.agent.session import AgentSession
from src.agent.session_checkpoint import CheckpointNotResumable, checkpoint_graph_recursion_limit
from src.core.graph_builder import build_graph
from tests.test_checkpoint_recursion_budget import tool_requests
from tests.test_session_checkpoint import checkpoint_execution_reference
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


def kill_at_input(path, backend, *, rounds=100, mismatch="none"):
    path.mkdir()
    session_id = uuid4().hex
    helper = Path(__file__).with_name("checkpoint_input_process.py")
    child = subprocess.Popen([
        sys.executable, str(helper), backend, str(path), session_id, str(rounds), mismatch,
    ], env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 30
        while not (path / "input-committed").exists():
            if child.poll() is not None:
                output, errors = child.communicate()
                pytest.fail(f"input fixture exited: {output.decode()} {errors.decode()}")
            assert time.monotonic() < deadline, "native input was not committed"
            time.sleep(.02)
        child.send_signal(signal.SIGKILL)
        child.communicate(timeout=5)
        assert child.returncode == -signal.SIGKILL
        assert not (path / "model-called").exists()
        assert not (path / "tool-called").exists()
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=5)
    return session_id


async def assert_native_input(saver, graph, cfg):
    snapshot = await graph.aget_state(cfg)
    assert snapshot.next == ("__start__",)
    assert snapshot.values.get("messages", []) == []
    assert not snapshot.values.get("metadata")  # No pre-input seed exists.
    native = await saver.aget_tuple(cfg)
    assert native.metadata["source"] == "input"
    assert "__start__" in native.checkpoint["channel_values"]
    assert native.pending_writes == []
    return snapshot


# The cold SIGKILL test below covers storage durability on both backends.
# Here the first odd/even boundary and repeated tool cycles exercise the graph.
@pytest.mark.parametrize("configured_limit", [1, 2, 5, 6])
def test_input_resume_keeps_legacy_actual_business_budget(configured_limit):
    async def scenario():
        evidence = []
        for checkpointed in (False, True):
            calls = []

            async def write():
                calls.append("write")
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            model = ScriptedModel(responses=tool_requests(30, prefix="input-budget"))
            saver = InMemorySaver()
            graph = build_graph(model, [tool], checkpointed=checkpointed).compile(checkpointer=saver)
            cfg = {"configurable": {"thread_id": "input-budget"}}
            await graph.ainvoke({
                "messages": [HumanMessage(content="original input")],
                "session_id": "input-budget",
                "remaining_rounds": 100,
                "status": "running",
                "metadata": {},
                "agent_type": "test",
            }, cfg, interrupt_before=["__start__"], durability="sync")
            assert (model.position, calls) == (0, [])
            snapshot = await assert_native_input(saver, graph, cfg)
            limit = checkpoint_graph_recursion_limit(configured_limit, resume_next=snapshot.next) if checkpointed else configured_limit
            with pytest.raises(GraphRecursionError):
                await graph.ainvoke(None, {**cfg, "recursion_limit": limit}, durability="sync")
            # Native input=None gives L+2 physical slots; __start__ still
            # consumes one, leaving L+1 original llm/tools business slots.
            business_slots = configured_limit + 1
            counts = (model.position, len(calls))
            assert counts == ((business_slots + 1) // 2, business_slots // 2)
            after = await graph.aget_state(cfg)
            assert after.values["remaining_rounds"] == 100 - model.position
            evidence.append(counts)
        assert evidence[0] == evidence[1]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_input_sigkill_cold_session_resumes_without_applying_input_in_projection(monkeypatch, tmp_path, backend):
    async def scenario():
        case = tmp_path / "cold"
        session_id = kill_at_input(case, backend, rounds=4)
        async with native_saver(backend, case) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", case)

            async def write():
                pytest.fail("a final answer must not execute a tool")

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            session = AgentSession.load(session_id)
            session.setup_graph(ScriptedModel(responses=[AIMessage(content="recovered input")]), [tool])
            # to_dict() shares record and context. Copy before refresh so later
            # receipt mutation cannot make the expected document follow along.
            before = deepcopy(session.to_dict())
            path = case / f"{session_id}.json"
            durable_before = json.loads(path.read_text())
            assert durable_before["storage_revision"] == before["storage_revision"]
            assert before["record"][-1]["content"] == "original input"
            assert before["record"][-1]["input_receipt"]["state"] == "preparing"
            assert before["context"]["messages"] == []
            snapshot = await session.refresh_checkpoint_projection()
            assert snapshot.next == ("__start__",)
            expected_receipt = {**before["record"][-1]["input_receipt"], "state": "received"}
            expected_record = deepcopy(before["record"])
            expected_record[-1]["input_receipt"] = expected_receipt
            expected_context = deepcopy(before["context"])
            expected_context["messages"] = [{
                "role": "user",
                "content": "original input",
                "input_receipt": deepcopy(expected_receipt),
            }]
            after = deepcopy(session.to_dict())
            assert after["record"] == expected_record
            assert after["context"] == expected_context
            assert [(item.get("type"), item.get("content")) for item in after["record"]] == [
                (item.get("type"), item.get("content")) for item in before["record"]
            ]
            assert after["storage_revision"] == before["storage_revision"] + 1
            unchanged = {key: value for key, value in after.items()
                         if key not in {"storage_revision", "record", "context"}}
            assert unchanged == {key: value for key, value in before.items()
                                 if key not in {"storage_revision", "record", "context"}}
            durable = json.loads(path.read_text())
            assert durable["storage_revision"] == after["storage_revision"]
            assert durable["record"] == expected_record
            assert durable["context"] == expected_context
            rounds = []
            original_invoke = session._invoke_graph_once

            async def observe_invoke(content, callback, remaining_rounds, **kwargs):
                rounds.append(remaining_rounds)
                return await original_invoke(content, callback, remaining_rounds, **kwargs)

            monkeypatch.setattr(session, "_invoke_graph_once", observe_invoke)
            events = []

            async def callback(event):
                events.append(event)

            assert await session.resume_checkpoint(callback) == "recovered input"
            assert rounds == [4]
            assert checkpoint_execution_reference(session.session_checkpoint) == checkpoint_execution_reference(before["session_checkpoint"])
            assert sum(item["type"] == "user" for item in session.record) == 1
            assert sum(event["type"] == "stream_end" for event in events) == 1
            assert await session._checkpoint_snapshot() is None
            assert session.session_checkpoint["result_saved_turn_id"] == session.session_checkpoint["turn_id"]
            assert await saver.aget_tuple(session._checkpoint_config()) is None
    asyncio.run(scenario())


@pytest.mark.parametrize("backend,mismatch", [
    ("sqlite", "session"),
    ("sqlite", "turn"),
    ("sqlite", "thread"),
])
def test_input_checkpoint_rejects_mismatched_native_identity(monkeypatch, tmp_path, backend, mismatch):
    async def scenario():
        case = tmp_path / mismatch
        session_id = kill_at_input(case, backend, rounds=4, mismatch=mismatch)
        async with native_saver(backend, case) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", case)

            async def write():
                pytest.fail("identity mismatch must not execute a tool")

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            model = ScriptedModel(responses=[AIMessage(content="forbidden")])
            before_json = (case / f"{session_id}.json").read_bytes()
            session = AgentSession.load(session_id)
            session.setup_graph(model, [tool])
            await session._ensure_checkpoint_graph()
            if mismatch == "thread":
                session.session_checkpoint["thread_id"] = f"{session_id}:foreign-turn"
                native_config = {"configurable": {"thread_id": f"{session_id}:foreign-turn"}}
            else:
                native_config = session._checkpoint_config()
            await assert_native_input(saver, session.compiled_graph, native_config)
            if mismatch == "thread":
                with pytest.raises(CheckpointNotResumable):
                    await session._checkpoint_snapshot()
            else:
                assert await session._checkpoint_snapshot() is None
            with pytest.raises(CheckpointNotResumable):
                await session.resume_checkpoint()
            assert model.position == 0
            assert (case / f"{session_id}.json").read_bytes() == before_json
    asyncio.run(scenario())
