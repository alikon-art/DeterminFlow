"""Task cleanup requires the exact turn captured by the original Agent result."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import logging
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
from src.agent.checkpoint_turns import result_saved
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.tools.communication_tools import create_complete_node_task_tool
from src.web.api_routes import router
from src.workflow.definition import NodeExecutionState, WorkflowTask, WorkflowNode
from src.workflow.failure_policy import begin_node_attempt, prepare_node_retry, apply_failure_skip, RECOVERY_REISSUE_TRIGGER
from src.workflow.nodes.agent import AgentNode
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_session_checkpoint import build_session, install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


def test_optional_result_turn_roundtrip_and_reset_preserve_old_task_contract(tmp_path, monkeypatch):
    manager = _manager(tmp_path, monkeypatch)
    task = _save_task(manager)
    old = task.to_dict()
    assert "checkpoint_turn_id" not in old["node_states"]["writer"]
    assert WorkflowTask.from_dict(old).to_dict() == old
    state = task.node_states["writer"]
    state.checkpoint_turn_id = "accepted-turn"
    state.child_states["child"] = NodeExecutionState(node_id="child", checkpoint_turn_id="child-turn")
    restored = WorkflowTask.from_dict(task.to_dict()).node_states["writer"]
    assert restored.checkpoint_turn_id == "accepted-turn"
    assert restored.child_states["child"].checkpoint_turn_id == "child-turn"
    assert begin_node_attempt(restored, started_at="now").checkpoint_turn_id is None
    assert prepare_node_retry(restored, trigger="manual_retry").checkpoint_turn_id is None
    assert apply_failure_skip(restored).checkpoint_turn_id is None
    reissue = manager._prepare_recovery_reissue(restored, preserve_result=True)
    assert reissue.next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
    assert begin_node_attempt(reissue, started_at="now").checkpoint_turn_id == "accepted-turn"
    assert manager._prepare_recovery_reissue(restored, preserve_result=False).checkpoint_turn_id is None


@pytest.mark.parametrize("backend", ["sqlite"])
def test_same_attempt_repair_binds_new_turn_without_replaying_legacy_round_zero(monkeypatch, tmp_path, backend):
    from dataclasses import replace
    from src.agent.checkpoint_native_turns import find_workflow_turn
    from src.agent.session_checkpoint import CheckpointNotResumable

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            model = ScriptedModel(responses=[AIMessage(content="old output"), AIMessage(content="repaired output")])
            runtime, manager, task, state = await actual_agent_task(monkeypatch, tmp_path, model, complete_tool=False)
            source = runtime.get_session(state.session_id)
            try:
                first_turn = state.checkpoint_turn_id
                identity = dict(workflow_id=task.workflow_id, task_id=task.task_id, node_id="writer")
                first = await find_workflow_turn(source, replace(state, checkpoint_turn_id=None), **identity)
                assert first.values["metadata"]["checkpoint_turn_id"] == first_turn
                assert "output_repair_count" not in first.values["metadata"]["turn_recipient"]
                original_attempt = state.attempt_count
                state.output_repair_count = 1

                async def checkpoint(current):
                    task.node_states["writer"] = current
                    await manager._engine._save_task_state(task.workflow_id, task)

                repaired = await manager._engine._execute_node(
                    manager._task_definition(task), manager._task_definition(task).get_node("writer"),
                    state, tmp_path, workflow_id=task.workflow_id, task_id=task.task_id,
                    parameter_values=task.parameter_values, node_states=task.node_states,
                    on_node_checkpoint=checkpoint, output_repair_feedback="fix old output",
                )
                assert repaired.status == "completed" and repaired.outputs["draft"] == "repaired output"
                assert repaired.session_id == source.session_id and repaired.attempt_count == original_attempt
                assert repaired.checkpoint_turn_id != first_turn
                latest = await find_workflow_turn(source, replace(repaired, checkpoint_turn_id=None), **identity)
                assert latest.values["metadata"]["checkpoint_turn_id"] == repaired.checkpoint_turn_id
                assert latest.values["metadata"]["turn_recipient"]["output_repair_count"] == 1
                with pytest.raises(CheckpointNotResumable):
                    await find_workflow_turn(source, replace(repaired, checkpoint_turn_id=None, output_repair_count=0), **identity)
                owner = runtime._sub_tasks.get(source.session_id)
                if owner:
                    await owner
            finally:
                await source.stop_consumer()
    asyncio.run(scenario())


# Both stores acknowledge an exact turn. Missing and mismatched proof, lookup
# failure, cold read failure, snapshot failure and cleanup failure each
# protect a different recovery boundary.
@pytest.mark.parametrize("backend,case", [
    ('sqlite', 'exact'),
    ('sqlite', 'missing'),
    ('sqlite', 'mismatch'),
    ('sqlite', 'lookup_error'),
    ('sqlite', 'cold_error'),
    ('sqlite', 'snapshot_error'),
    ('sqlite', 'cleanup_error'),
])
def test_task_save_retains_unproven_turns_and_read_errors_are_debug(monkeypatch, tmp_path, backend, case, caplog):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            source = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="Task result")])
            source.runtime_scope = "workflow"
            source.workflow_id, source.task_id, source.node_id = "wf-retry", "task-retry", "writer"
            await source.send_message("original input", checkpoint_recipient={"kind": "workflow"})
            native = deepcopy(await saver.aget_tuple(source._checkpoint_config()))
            before_json = (tmp_path / f"{source.session_id}.json").read_bytes()
            runtime = SessionManager()
            runtime.register_runtime_session(source)
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = runtime
            manager._engine._session_manager = runtime
            task = _save_task(manager, task_status="completed", node_status="completed")
            node = task.node_states["writer"]
            node.session_id, node.summary = source.session_id, "saved business result"
            if case != "missing":
                node.checkpoint_turn_id = "different-turn" if case == "mismatch" else source.session_checkpoint["turn_id"]
            if case == "lookup_error":
                def unavailable(_sid):
                    raise OSError("fake lookup unavailable")
                monkeypatch.setattr(runtime, "get_session", unavailable)
            if case == "cold_error":
                runtime.sessions.clear()
                runtime._session_catalog.refresh(tmp_path, source.session_id)
                def unavailable(_sid):
                    raise OSError("fake cold load unavailable")
                monkeypatch.setattr(AgentSession, "load", staticmethod(unavailable))
            if case == "snapshot_error":
                async def unavailable():
                    raise OSError("fake native snapshot unavailable")
                monkeypatch.setattr(source, "_checkpoint_snapshot", unavailable)
            if case == "cleanup_error":
                import sys
                async def unavailable():
                    if result_saved(source):
                        raise OSError("fake cleanup saver unavailable")
                    return saver
                monkeypatch.setattr(sys.modules["src.agent.checkpoint_storage"], "require_checkpoint_available", unavailable)
            expected = task.to_dict()["node_states"]["writer"]
            await manager._engine._save_task_state(task.workflow_id, task)
            assert manager._load_task(task.workflow_id, task.task_id).to_dict()["node_states"]["writer"] == expected
            if case == "exact":
                assert result_saved(source) and await saver.aget_tuple(source._checkpoint_config()) is None
            elif case == "cleanup_error":
                assert result_saved(source) and result_saved(AgentSession.load(source.session_id))
                assert await saver.aget_tuple(source._checkpoint_config()) == native
                assert any(record.levelno == logging.DEBUG and "清理未完成" in record.message for record in caplog.records)
            else:
                assert not result_saved(source)
                assert await saver.aget_tuple(source._checkpoint_config()) == native
                assert (tmp_path / f"{source.session_id}.json").read_bytes() == before_json
                assert any(record.levelno == logging.DEBUG and "保留原生检查点" in record.message for record in caplog.records)
    caplog.set_level(logging.DEBUG, logger="src.agent.checkpoint_turns")
    asyncio.run(scenario())


async def actual_agent_task(monkeypatch, tmp_path, model, *, complete_tool=True):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
    monkeypatch.setattr(AgentSession, "_check_and_compress_messages", lambda self: no_op())
    runtime = prepare_manager(monkeypatch, model, [])
    runtime._make_event_callback = lambda _: None
    tools = [create_complete_node_task_tool(runtime)] if complete_tool else []
    runtime._tool_assembler.build = lambda *args, **kwargs: tools
    manager = _manager(tmp_path, monkeypatch)
    manager._session_manager = runtime
    manager._engine._session_manager = runtime
    runtime._workflow_manager = manager
    node = WorkflowNode(id="writer", label="writer", agent_type="test", first_message="initial task input",
                        auto_flow=not complete_tool, enable_complete_node_task=complete_tool, output_variable="draft")
    task = _save_task(manager, task_status="running", node_status="pending", node=node)
    task.node_states["writer"].session_id = ""
    task.node_states["other"] = NodeExecutionState(node_id="other", status="running")
    async def checkpoint(state):
        task.node_states["writer"] = state
        await manager._engine._save_task_state(task.workflow_id, task)
    result = await manager._engine._execute_node(manager._task_definition(task), node, task.node_states["writer"], tmp_path,
        workflow_id=task.workflow_id, task_id=task.task_id, parameter_values=task.parameter_values,
        node_states=task.node_states, on_node_checkpoint=checkpoint)
    task.node_states["writer"] = result
    return runtime, manager, task, result


def completion(call_id, summary):
    return AIMessage(content="", tool_calls=[{"id": call_id, "name": "complete_node_task", "args": {"summary": summary}}])


@pytest.mark.parametrize("backend", ["sqlite"])
def test_real_http_rejects_original_sid_while_downstream_active_without_affecting_saved_result(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            model = ScriptedModel(responses=[completion("original", "Task summary"), AIMessage(content="original final"),
                completion("manual", "manual callback summary"), AIMessage(content="manual final")])
            runtime, manager, task, state = await actual_agent_task(monkeypatch, tmp_path, model)
            monkeypatch.setattr(manager, "get_workflow_execution_policy", lambda _wid: "public")
            source = runtime.get_session(state.session_id)
            turn = source.session_checkpoint["turn_id"]
            assert state.checkpoint_turn_id == turn
            await manager._engine._save_task_state(task.workflow_id, task)
            owner = runtime._sub_tasks.get(source.session_id)
            if owner:
                await owner
            assert result_saved(source)
            writer = task.to_dict()["node_states"]["writer"]
            before = manager._get_task_path(task.workflow_id, task.task_id).read_bytes()
            session_json = (tmp_path / f"{source.session_id}.json").read_bytes()
            app = FastAPI()
            app.include_router(router)
            app.state.session_manager = runtime
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post(f"/api/sessions/{source.session_id}/message", json={"message": "manual input"})
            assert response.status_code == 409 and response.json()["detail"]["code"] == "task_running", response.text
            assert model.position == 2 and source.session_checkpoint["turn_id"] == turn
            assert manager._get_task_path(task.workflow_id, task.task_id).read_bytes() == before
            native = deepcopy(await saver.aget_tuple(source._checkpoint_config()))
            assert native is None and result_saved(source)
            task.node_states["other"].stdout = "intermediate save"
            await manager._engine._save_task_state(task.workflow_id, task)
            assert manager._load_task(task.workflow_id, task.task_id).to_dict()["node_states"]["writer"] == writer
            assert result_saved(source) and await saver.aget_tuple(source._checkpoint_config()) == native
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == session_json
            assert [entry["content"] for entry in source.record if entry["type"] == "user"] == ["initial task input"]
            await source.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("complete_tool", [False, True])
def test_result_turn_freezes_before_later_session_reference_changes(monkeypatch, tmp_path, backend, complete_tool):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            responses = ([completion("original", "Task summary")] if complete_tool else []) + [AIMessage(content="original final")]
            model = ScriptedModel(responses=responses)
            original = AgentNode._get_latest_ai_message
            captured = {}
            def interleave(runtime, session_id):
                source = runtime.get_session(session_id)
                captured["turn"] = source.session_checkpoint["turn_id"]
                # Completion already fired; result construction must use its
                # frozen identity instead of the later mutable Session ref.
                source.session_checkpoint.update(turn_id="later-turn", thread_id=f"{session_id}:later-turn")
                return original(runtime, session_id)
            monkeypatch.setattr(AgentNode, "_get_latest_ai_message", staticmethod(interleave))
            runtime, manager, task, state = await actual_agent_task(monkeypatch, tmp_path, model, complete_tool=complete_tool)
            assert state.status == "completed" and state.checkpoint_turn_id == captured["turn"]
            assert state.checkpoint_turn_id != runtime.get_session(state.session_id).session_checkpoint["turn_id"]
            assert await saver.aget_tuple({"configurable": {"thread_id": f"{state.session_id}:{captured['turn']}"}}) is not None
            await runtime.get_session(state.session_id).stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_auto_result_freezes_before_queued_input_can_acquire_invocation(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            model = ScriptedModel(responses=[AIMessage(content="original final"), AIMessage(content="later final")])
            finish = AgentSession._finish_checkpoint_invocation
            captured, queued = {}, []
            async def interleave(source, events):
                await finish(source, events)
                if not captured:
                    captured["turn"] = source.session_checkpoint["turn_id"]
                    queued.append(asyncio.create_task(source.send_message("queued later input", checkpoint_recipient={"kind": "workflow"})))
                    await asyncio.sleep(0)
                    assert source._invoke_lock.locked() and not queued[0].done()
                    assert model.position == 1 and source.session_checkpoint["turn_id"] == captured["turn"]
            monkeypatch.setattr(AgentSession, "_finish_checkpoint_invocation", interleave)
            runtime, manager, task, state = await actual_agent_task(monkeypatch, tmp_path, model, complete_tool=False)
            await asyncio.gather(*queued, return_exceptions=True)
            assert state.checkpoint_turn_id == captured["turn"]
            await runtime.get_session(state.session_id).stop_consumer()
    asyncio.run(scenario())


# A later turn can arrive during refresh, save, saver acquisition or deletion.
# Test each await once.
@pytest.mark.parametrize("backend,phase", [
    ('sqlite', 'refresh'),
    ('sqlite', 'save'),
    ('sqlite', 'store'),
    ('sqlite', 'delete'),
])
def test_receipt_awaits_never_delete_a_later_turn(monkeypatch, tmp_path, backend, phase, caplog):
    from src.agent.checkpoint_turns import acknowledge_workflow_results
    import sys
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            first = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="accepted result")])
            first.runtime_scope = "workflow"
            first.workflow_id, first.task_id, first.node_id = "wf", "task", "writer"
            await first.send_message("original", checkpoint_recipient={"kind": "workflow"})
            original_ref = deepcopy(first.session_checkpoint)
            original_cfg = first._checkpoint_config()
            later = build_session(monkeypatch, tmp_path, session_id=first.session_id, responses=[AIMessage(content="later result")])
            # Same session id is intentional. `later` is the next turn of the
            # snapshot `first` already committed, not a second empty session.
            # Copying that committed revision makes the later save a legal
            # continuation. A fresh object would still report revision 0.
            later.storage_revision = first.storage_revision
            later.runtime_scope = "workflow"
            await later.send_message("later", checkpoint_recipient={"kind": "workflow"})
            later_ref, later_cfg = deepcopy(later.session_checkpoint), later._checkpoint_config()
            later_native = deepcopy(await saver.aget_tuple(later_cfg))
            # `first` reads the revision `later` just committed, then performs
            # the save this test already used to retain the later turn.
            first.storage_revision = later.storage_revision
            await first.async_save(force=True, strict=True)
            if phase == "refresh":
                refresh = first.refresh_checkpoint_projection
                async def interleave(**kwargs):
                    value = await refresh(**kwargs)
                    first.session_checkpoint = later_ref
                    return value
                monkeypatch.setattr(first, "refresh_checkpoint_projection", interleave)
            elif phase == "save":
                save = first.async_save
                async def interleave(**kwargs):
                    await save(**kwargs)
                    first.session_checkpoint = later_ref
                monkeypatch.setattr(first, "async_save", interleave)
            elif phase == "store":
                async def interleave():
                    if result_saved(first):
                        first.session_checkpoint = later_ref
                    return saver
                monkeypatch.setattr(sys.modules["src.agent.checkpoint_storage"], "require_checkpoint_available", interleave)
            else:
                delete = saver.adelete_thread
                async def interleave(thread):
                    assert thread == original_ref["thread_id"]
                    first.session_checkpoint = later_ref
                    await delete(thread)
                monkeypatch.setattr(saver, "adelete_thread", interleave)
            manager = SimpleNamespace(get_session=lambda _sid: first)
            task = {"workflow_id": "wf", "task_id": "task", "node_states": {"writer": {
                "node_id": "writer", "session_id": first.session_id, "status": "completed",
                "checkpoint_turn_id": original_ref["turn_id"], "summary": "accepted result"}}}
            before = deepcopy(task)
            await acknowledge_workflow_results(manager, task)
            assert task == before
            assert await saver.aget_tuple(later_cfg) == later_native
            assert (await saver.aget_tuple(original_cfg) is None) == (phase == "delete")
            assert first.session_checkpoint["turn_id"] == later_ref["turn_id"]
            if phase != "delete":
                assert any(record.levelno == logging.DEBUG and "保留原生检查点" in record.message for record in caplog.records)
    caplog.set_level(logging.DEBUG, logger="src.agent.checkpoint_turns")
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_nested_agent_result_turn_is_persisted_before_native_cleanup(monkeypatch, tmp_path, backend):
    from src.workflow.definition import WorkflowDef
    from src.workflow.nodes.subprocess import SubprocessNode
    from src.workflow.nodes.base import NodeContext
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", lambda self: no_op())
            runtime = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content="child final")]), [])
            runtime._make_event_callback = lambda _: None
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = runtime
            manager._engine._session_manager = runtime
            runtime._workflow_manager = manager
            parent = WorkflowNode(id="writer", node_type="subprocess", sub_workflow_id="child")
            child = WorkflowDef(workflow_id="child", nodes=[WorkflowNode(id="child-agent", agent_type="test",
                first_message="child input", auto_flow=True, enable_complete_node_task=False)])
            monkeypatch.setattr(SubprocessNode, "_load_child_definition", staticmethod(lambda _sid: child))
            task = _save_task(manager, task_status="running", node_status="running", node=parent)
            state = task.node_states["writer"]
            async def checkpoint():
                await manager._engine._save_task_state(task.workflow_id, task)
            result = await SubprocessNode().execute(NodeContext(definition=manager._task_definition(task), node_def=parent,
                node_state=state, shared_ws=tmp_path, session_manager=runtime, workflow_id=task.workflow_id,
                task_id=task.task_id, checkpoint=checkpoint))
            assert result.status == "success", result
            nested = state.child_states["child-agent"]
            source = runtime.get_session(nested.session_id)
            assert nested.checkpoint_turn_id == source.session_checkpoint["turn_id"]
            restored = manager._load_task(task.workflow_id, task.task_id).node_states["writer"].child_states["child-agent"]
            assert restored.checkpoint_turn_id == nested.checkpoint_turn_id
            assert result_saved(source) and await saver.aget_tuple(source._checkpoint_config()) is None
            await source.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("saved_turn", [None, "different-turn"])
def test_unbound_or_mismatched_old_task_keeps_existing_explicit_resume(monkeypatch, tmp_path, backend, saved_turn):
    from tests.test_checkpoint_recovery_entrypoints import interrupted_session
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            source, tool = await interrupted_session(monkeypatch, tmp_path, saver)
            source.runtime_scope = "workflow"
            source.workflow_id, source.task_id, source.node_id = "wf-retry", "task-retry", "writer"
            await source.send_message("interrupted original", checkpoint_recipient={"kind": "workflow"})
            runtime = SessionManager()
            runtime.register_runtime_session(source)
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = runtime
            task = _save_task(manager, task_status="failed", node_status="failed")
            task.node_states["writer"].session_id = source.session_id
            task.node_states["writer"].checkpoint_turn_id = saved_turn
            manager._save_task(task)
            native = deepcopy(await saver.aget_tuple(source._checkpoint_config()))
            runs = []
            async def resume(workflow_id, task_id):
                runs.append((workflow_id, task_id))
                return {"success": True}
            monkeypatch.setattr(manager, "run_task", resume)
            result = await manager.resume_checkpoint_session(task.workflow_id, task.task_id, "writer", source.session_id)
            assert result["success"] and runs == [(task.workflow_id, task.task_id)]
            restored = manager._load_task(task.workflow_id, task.task_id).node_states["writer"]
            assert restored.checkpoint_turn_id == saved_turn
            assert not result_saved(source) and await saver.aget_tuple(source._checkpoint_config()) == native
    asyncio.run(scenario())


# --- Merged from test_checkpoint_workflow_feedback.py ---
"""Real Main approval decisions receive each native Workflow feedback turn."""

import asyncio
from copy import deepcopy

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage

from src.agent.session import AgentSession
from src.agent.checkpoint_turns import result_saved
from src.tools.communication_tools import create_complete_node_task_tool
from src.web.api_routes import router
from src.workflow.definition import WorkflowNode
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_checkpoint_workflow_result_turn import completion
from tests.test_session_checkpoint import install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


async def until(predicate):
    async with asyncio.timeout(8):
        while not predicate():
            await asyncio.sleep(.005)


@pytest.mark.parametrize("backend", ["sqlite"])
def test_actual_approval_reject_feedback_complete_approve_receives_each_exact_turn(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))
            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", lambda self: no_op())
            model = ScriptedModel(responses=[completion("first-complete", "first summary"), AIMessage(content="first final"),
                completion("feedback-complete", "corrected summary"), AIMessage(content="corrected final")])
            runtime = prepare_manager(monkeypatch, model, [])
            runtime._tool_assembler.build = lambda *args, **kwargs: [create_complete_node_task_tool(runtime)]
            runtime._make_event_callback = lambda _sid: None
            main = AgentSession(session_type="main", system_prompt="approval receiver")
            main.setup_graph(ScriptedModel(responses=[]), [])
            main.model_id = "frozen-parent-model"
            runtime.register_runtime_session(main)
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = manager._engine._session_manager = runtime
            runtime._workflow_manager = manager
            monkeypatch.setattr(manager, "get_workflow_execution_policy", lambda _wid: "public")
            node = WorkflowNode(id="writer", agent_type="test", first_message="first task input")
            task = _save_task(manager, task_status="running", node_status="pending", node=node)
            task.node_states["writer"].session_id = ""
            async def checkpoint(state):
                task.node_states["writer"] = state
                await manager._engine._save_task_state(task.workflow_id, task)
            running = asyncio.create_task(manager._engine._execute_node(manager._task_definition(task), node,
                task.node_states["writer"], tmp_path, workflow_id=task.workflow_id, task_id=task.task_id,
                node_states=task.node_states, parent_id=main.session_id, needs_approval=True,
                on_node_checkpoint=checkpoint))
            key = (task.workflow_id, task.task_id, "writer")
            await until(lambda: key in manager._engine._pending_approvals and model.position == 2
                        and task.node_states["writer"].session_id and
                        not runtime.get_session(task.node_states["writer"].session_id).invocation_active)
            source = runtime.get_session(task.node_states["writer"].session_id)
            first = deepcopy(source._checkpoint_config())
            first_turn = source.session_checkpoint["turn_id"]
            assert task.node_states["writer"].checkpoint_turn_id == first_turn
            assert not (await source._checkpoint_snapshot()).next
            assert not result_saved(source) and await saver.aget_tuple(first) is not None
            before_task = manager._get_task_path(task.workflow_id, task.task_id).read_bytes()
            before_json = (tmp_path / f"{source.session_id}.json").read_bytes()
            app = FastAPI()
            app.include_router(router)
            app.state.session_manager = runtime
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post(f"/api/sessions/{source.session_id}/message", json={"message": "bypass approval"})
            assert response.status_code == 409 and response.json()["detail"]["code"] == "task_running"
            assert manager._get_task_path(task.workflow_id, task.task_id).read_bytes() == before_task
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before_json
            assert model.position == 2 and await saver.aget_tuple(first) is not None
            assert manager.approve_node(*key, False, "correct it")["success"]
            await until(lambda: model.position == 4 and key in manager._engine._pending_approvals
                        and task.node_states["writer"].rejection_count == 1 and not source.invocation_active)
            second = deepcopy(source._checkpoint_config())
            assert source.session_checkpoint["turn_id"] != first_turn
            assert await saver.aget_tuple(first) is None
            assert await saver.aget_tuple(second) is not None and not result_saved(source)
            assert task.node_states["writer"].checkpoint_turn_id == source.session_checkpoint["turn_id"]
            assert task.node_states["writer"].status == "waiting_approval"
            assert manager.approve_node(*key, True, "accepted")["success"]
            state = await asyncio.wait_for(running, 8)
            assert state.status == "completed" and state.summary == "corrected summary"
            assert state.checkpoint_turn_id == source.session_checkpoint["turn_id"]
            task.node_states["writer"] = state
            await manager._engine._save_task_state(task.workflow_id, task)
            assert await saver.aget_tuple(second) is None and result_saved(source)
            assert model.position == 4
            assert len([entry for entry in source.record if entry["type"] == "user"]) == 2
            assert len([entry for entry in source.record if entry["type"] == "tool"]) == 2
            await source.stop_consumer()
    asyncio.run(scenario())


# --- Merged from test_checkpoint_workflow_waiting.py ---
"""Native END with external tool waiting is not a completed Workflow result."""

import asyncio
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from src.agent.checkpoint_turns import result_saved
from src.core.tool_resolution import pending_tool_resolution
from src.workflow.checkpoint_recovery import RESUME_REQUIRED, pending_checkpoint_failure
from src.workflow.definition import WorkflowNode
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.base import NodeContext
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


@pytest.mark.parametrize("backend", ["sqlite"])
def test_end_waiting_keeps_original_session_and_blocks_retry_and_redelivery(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            async def wait():
                return pending_tool_resolution(tool_call_id="approval-call", name="wait", metadata={"kind": "approval"})
            tool = StructuredTool.from_function(coroutine=wait, name="wait", description="Await external result")
            source = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[{"id": "approval-call", "name": "wait", "args": {}}])])
            source.runtime_scope = "workflow"
            source.workflow_id, source.task_id, source.node_id = "wf-retry", "task-retry", "writer"
            await source.send_message("wait", max_rounds=3, checkpoint_recipient={"kind": "workflow"})
            assert (await source._checkpoint_snapshot()).next == ()
            assert source.status == "awaiting_tool_resolution"
            assert await pending_checkpoint_failure(source) == RESUME_REQUIRED
            runtime = prepare_manager(monkeypatch, ScriptedModel(responses=[]), [tool])
            runtime.register_runtime_session(source)
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = runtime
            runtime._workflow_manager = manager
            task = _save_task(manager, task_status="failed", node_status="failed")
            task.node_states["writer"].session_id = source.session_id
            task.node_states["writer"].error = RESUME_REQUIRED
            manager._save_task(task)
            task_path = manager._get_task_path(task.workflow_id, task.task_id)
            before = task_path.read_bytes()
            native = deepcopy(await saver.aget_tuple(source._checkpoint_config()))
            async def forbidden(*args, **kwargs):
                pytest.fail("waiting END cannot start a Task or new SID")
            monkeypatch.setattr(manager, "run_task", forbidden)
            retry = await manager.retry_node(task.workflow_id, task.task_id, "writer", task.node_states["writer"].attempt_count)
            assert retry["error"] == "checkpoint_resume_required"
            resume = await manager.resume_checkpoint_session(task.workflow_id, task.task_id, "writer", source.session_id)
            assert not resume["success"] and resume["error"] == "checkpoint_resume_required"
            completions = []
            direct = await runtime.create_sub_session(task_description="never new input", agent_type="test",
                is_workflow_node=True, workflow_id=source.workflow_id, task_id=source.task_id, node_id=source.node_id,
                resume_session_id=source.session_id, on_auto_complete=lambda *args: completions.append(args))
            assert not direct["success"] and direct["error"] == "checkpoint_resume_required"
            assert completions == [] and runtime._sub_tasks == {}
            assert task_path.read_bytes() == before
            assert not result_saved(source) and source.pending_tool_resolutions
            assert await saver.aget_tuple(source._checkpoint_config()) == native
            assert set(runtime.sessions) == {source.session_id}
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_actual_agent_node_keeps_tool_resolution_end_on_original_session(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            async def wait():
                return pending_tool_resolution(tool_call_id="node-approval", name="wait", metadata={"kind": "approval"})
            tool = StructuredTool.from_function(coroutine=wait, name="wait", description="Await external result")
            runtime = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content="", tool_calls=[
                {"id": "node-approval", "name": "wait", "args": {}}])]), [tool])
            runtime._make_event_callback = lambda _: None
            node = WorkflowNode(id="writer", label="writer", agent_type="test", auto_flow=True,
                                first_message="wait for result", enable_complete_node_task=False)
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = runtime
            manager._engine._session_manager = runtime
            runtime._workflow_manager = manager
            task = _save_task(manager, task_status="running", node_status="running", node=node)
            state = task.node_states["writer"]
            state.session_id = ""
            manager._save_task(task)
            async def checkpoint():
                await manager._engine._save_task_state(task.workflow_id, task)
            result = await AgentNode().execute(NodeContext(definition=manager._task_definition(task), node_def=node,
                node_state=state, parameter_values=task.parameter_values, session_manager=runtime,
                workflow_id=task.workflow_id, task_id=task.task_id, checkpoint=checkpoint))
            assert result.error == RESUME_REQUIRED and result.status == "failed"
            assert result.session_id == state.session_id
            source = runtime.get_session(result.session_id)
            assert source.status == "awaiting_tool_resolution" and source.pending_tool_resolutions
            assert not result_saved(source)
            assert await saver.aget_tuple(source._checkpoint_config()) is not None
            assert len(runtime.sessions) == 1
            await source.stop_consumer()
    asyncio.run(scenario())
