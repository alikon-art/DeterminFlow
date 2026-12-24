"""Per-turn retention ends only at the real recipient's durable save."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.config as config
from src.agent.session import AgentSession
from src.agent.checkpoint_turns import acknowledge_turn_result, result_saved
from src.agent.session_checkpoint import CheckpointResumeRequired
from src.core.tool_resolution import pending_tool_resolution
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


@pytest.mark.parametrize("backend", ["sqlite"])
def test_completed_rounds_delete_only_their_thread_and_keep_record(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="one"), AIMessage(content="two")])
            threads = []
            for prompt in ("first", "second"):
                await session.send_message(prompt)
                ref = session.session_checkpoint
                threads.append(ref["thread_id"])
                assert ref["thread_id"] == f"{session.session_id}:{ref['turn_id']}"
                assert result_saved(session)
                assert await saver.aget_tuple(session._checkpoint_config()) is None
                cold = AgentSession.load(session.session_id)
                await cold.refresh_checkpoint_projection()
                assert cold.record == session.record
            assert len(set(threads)) == 2
            assert [item["content"] for item in session.record if item["type"] in {"user", "assistant"}] == ["first", "one", "second", "two"]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_failed_final_json_save_preserves_native_and_cold_redelivery(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="durable result")])
            original = session.async_save
            async def fail_confirmation(*args, **kwargs):
                if result_saved(session):
                    raise OSError("fake confirmation disk full")
                return await original(*args, **kwargs)
            monkeypatch.setattr(session, "async_save", fail_confirmation)
            with pytest.raises(OSError, match="disk full"):
                await session.send_message("one input")
            assert not result_saved(session)
            assert await saver.aget_tuple(session._checkpoint_config()) is not None
            cold = AgentSession.load(session.session_id)
            model = ScriptedModel(responses=[])
            cold.setup_graph(model, [])
            events = []
            async def emit(event):
                events.append(event)
            assert await cold.resume_checkpoint(emit) == "durable result"
            assert model.position == 0 and result_saved(cold)
            assert await saver.aget_tuple(cold._checkpoint_config()) is None
            assert sum(event["type"] == "stream_end" for event in events) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_delete_failure_is_success_and_lazy_cleanup_does_not_replay(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="first result"), AIMessage(content="second result")])
            delete = saver.adelete_thread
            async def fail(*args):
                raise OSError("fake delete unavailable")
            monkeypatch.setattr(saver, "adelete_thread", fail)
            assert await session.send_message("first") == "first result"
            first = deepcopy(session._checkpoint_config())
            assert result_saved(session) and await saver.aget_tuple(first) is not None
            monkeypatch.setattr(saver, "adelete_thread", delete)
            assert await session.send_message("second") == "second result"
            assert await saver.aget_tuple(first) is None
            assert await saver.aget_tuple(session._checkpoint_config()) is None
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_end_with_tool_resolution_is_retained(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            async def wait():
                return pending_tool_resolution(tool_call_id="pending", name="wait", metadata={"kind": "test"})
            tool = StructuredTool.from_function(coroutine=wait, name="wait", description="Wait")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[{"id": "pending", "name": "wait", "args": {}}])])
            await session.send_message("wait", max_rounds=3)
            snapshot = await session._checkpoint_snapshot()
            assert snapshot.next == () and session.pending_tool_resolutions
            assert not await acknowledge_turn_result(session)
            assert not result_saved(session)
            assert await saver.aget_tuple(session._checkpoint_config()) is not None
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_switch_off_preserves_unfinished_turn_without_store_access(monkeypatch, tmp_path, backend):
    from tests.test_checkpoint_recovery_entrypoints import interrupted_session
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session, tool = await interrupted_session(monkeypatch, tmp_path, saver)
            await session.send_message("original", max_rounds=4)
            before = deepcopy(session.to_dict())
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
            session.setup_graph(ScriptedModel(responses=[AIMessage(content="must not run")]), [tool])
            async def forbidden():
                pytest.fail("disabled turn cannot access store")
            import sys
            monkeypatch.setattr(sys.modules["src.agent.checkpoint_storage"], "require_checkpoint_available", forbidden)
            with pytest.raises(CheckpointResumeRequired):
                await session.send_message("must not overwrite")
            assert session.session_checkpoint == before["session_checkpoint"]
            assert session.record == before["record"]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_workflow_recipient_keeps_end_during_approval_and_confirms_only_saved_node(monkeypatch, tmp_path, backend):
    from src.agent.checkpoint_turns import acknowledge_workflow_results
    from tests.test_checkpoint_cron_and_standalone import prepare_manager
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="await owner approval")])
            session.runtime_scope = "workflow"
            session.workflow_id, session.task_id, session.node_id = "wf", "task", "writer"
            await session.send_message("test", checkpoint_recipient={"kind": "workflow"})
            manager = prepare_manager(monkeypatch, ScriptedModel(responses=[]), [])
            manager.register_runtime_session(session)
            node = {"node_id": "writer", "session_id": session.session_id, "status": "waiting_approval",
                    "checkpoint_turn_id": session.session_checkpoint["turn_id"]}
            task = {"workflow_id": "wf", "task_id": "task", "node_states": {"writer": node,
                    "other": {"node_id": "other", "status": "completed", "session_id": "unrelated"}}}
            await acknowledge_workflow_results(manager, task)
            assert not result_saved(session)
            assert await saver.aget_tuple(session._checkpoint_config()) is not None
            node["status"] = "completed"
            await acknowledge_workflow_results(manager, task)
            assert result_saved(session)
            assert await saver.aget_tuple(session._checkpoint_config()) is None
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_repeated_delete_failure_leaves_extra_native_thread_without_replaying(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="one"), AIMessage(content="two")])
            original = saver.adelete_thread
            attempts = []
            async def fail_previous(thread):
                attempts.append(thread)
                if len(attempts) <= 2:
                    raise OSError("persistent cleanup error")
                return await original(thread)
            monkeypatch.setattr(saver, "adelete_thread", fail_previous)
            assert await session.send_message("first") == "one"
            first = deepcopy(session._checkpoint_config())
            assert await session.send_message("second") == "two"
            assert attempts[:2] == [first["configurable"]["thread_id"]] * 2
            assert await saver.aget_tuple(first) is not None
            assert result_saved(session) and await saver.aget_tuple(session._checkpoint_config()) is None
            assert len([entry for entry in session.record if entry["type"] == "assistant"]) == 2
    asyncio.run(scenario())
