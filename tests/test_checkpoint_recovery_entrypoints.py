"""Existing Core owner/Workflow entrypoints keep checkpoint ownership intact."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.agent.session_lifecycle as lifecycle_module
from src.agent.checkpoint_branches import CheckpointBranchError
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.agent.session_checkpoint import CheckpointResumeRequired
from src.workflow.definition import WorkflowNode
from src.workflow.failure_policy import RECOVERY_REISSUE_TRIGGER, begin_node_attempt
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.base import NodeContext
from tests.test_session_checkpoint import native_saver, install_saver, build_session
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


async def interrupted_session(monkeypatch, tmp_path, saver):
    async def write():
        return "persisted effect"
    tool = StructuredTool.from_function(coroutine=write, name="write", description="A fake effect")
    session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[
        AIMessage(content="", tool_calls=[{"id": "effect", "name": "write", "args": {}}]),
    ])
    session._checkpoint_saver = saver
    session.compiled_graph = session._checkpoint_graph_builder.compile(
        checkpointer=saver, interrupt_after=["tools"],
    )
    return session, tool


@pytest.mark.parametrize("backend", ["sqlite"])
def test_workflow_crash_waits_for_explicit_owner_resume_and_reuses_session(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            session, tool = await interrupted_session(monkeypatch, tmp_path, saver)
            session.runtime_scope = "workflow"
            session.workflow_id, session.task_id, session.node_id = "wf-retry", "task-retry", "writer"
            await session.send_message("original input", max_rounds=4, checkpoint_recipient={"kind": "workflow"})
            await session.async_save(force=True, strict=True)
            with pytest.raises(CheckpointResumeRequired):
                await session.send_message("must not restart the node", checkpoint_recipient={"kind": "workflow"})
            manager = _manager(tmp_path, monkeypatch)
            node = WorkflowNode(id="writer", label="writer", agent_type="test", auto_flow=True,
                                first_message="must not become a second user turn",
                                auto_retry_count=4, fail_auto_skip=True)
            task = _save_task(manager, task_status="running", node_status="running", node=node)
            task.node_states["writer"].session_id = session.session_id
            manager._save_task(task)
            recovery = await manager.recover_workflow_tasks()
            assert recovery["failed"] == 1
            current = manager._load_task(task.workflow_id, task.task_id)
            state = current.node_states["writer"]
            assert current.status == state.status == "failed"
            assert state.session_id == session.session_id
            assert state.error.startswith("checkpoint_resume_required:")
            assert not manager._retry_timers
            rejected = await manager.retry_node(task.workflow_id, task.task_id, "writer", state.attempt_count)
            assert rejected["error"] == "checkpoint_resume_required"
            async def run_task(workflow_id, task_id):
                return {"success": True, "task_id": task_id}
            monkeypatch.setattr(manager, "run_task", run_task)
            result = await manager.resume_checkpoint_session(task.workflow_id, task.task_id, "writer", session.session_id)
            assert result["success"] is True
            current = manager._load_task(task.workflow_id, task.task_id)
            state = current.node_states["writer"]
            assert state.next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            assert state.session_id == session.session_id
            assert state.automatic_retry_count == task.node_states["writer"].automatic_retry_count

            # Re-enter the existing AgentNode wait/callback lifecycle, using the
            # original Session and a native None continuation inside it.
            runtime = SessionManager()
            runtime.register_runtime_session(AgentSession.load(session.session_id))
            runtime._prompt_builder = SimpleNamespace(build=lambda *a, **kw: "prompt")
            runtime._tool_assembler = SimpleNamespace(build=lambda *a, **kw: [tool])
            definition = SimpleNamespace(max_turns=4, model=None, model_params={},
                                         system_prompt_template="", prompt_template="subagent")
            monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _kind: definition)
            monkeypatch.setattr(runtime, "_refresh_agent_definitions_for_new_session", lambda: None)
            model = ScriptedModel(responses=[AIMessage(content="continued workflow")])
            monkeypatch.setattr("src.core.llm_client.create_llm", lambda **kw: model)
            async def forbidden_cleanup(*a, **kw):
                pytest.fail("continuation must not invalidate the completed tool's output")
            monkeypatch.setattr("src.workflow.output_artifacts.clear_output_before_attempt", forbidden_cleanup)
            active = begin_node_attempt(state, started_at="2026-10-17T00:00:00Z")
            result = await AgentNode().execute(NodeContext(
                definition=manager._task_definition(current), node_def=node, node_state=active,
                parameter_values=current.parameter_values, session_manager=runtime,
                workflow_id=task.workflow_id, task_id=task.task_id,
            ))
            assert result.status == "completed"
            assert result.session_id == session.session_id
            assert result.summary == "continued workflow"
            restored = runtime.get_session(session.session_id)
            assert sum(entry["type"] == "user" for entry in restored.record) == 1
            assert sum(entry["type"] == "tool" for entry in restored.record) == 1
            await restored.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_generic_resume_rejects_product_assistant_session(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            session, tool = await interrupted_session(monkeypatch, tmp_path, saver)
            await session.send_message("original")
            session.lifecycle_profile = "detached_conversation"
            session.resource_owner = "plugin-owner"
            session.external_ref = "opaque-conversation"
            await session.async_save(force=True, strict=True)
            runtime = SessionManager()
            runtime.register_runtime_session(session)
            persisted = (tmp_path / f"{session.session_id}.json").read_bytes()
            with pytest.raises(CheckpointBranchError, match="不支持产品助手会话"):
                await runtime.resume_checkpoint_session(session.session_id)
            assert (tmp_path / f"{session.session_id}.json").read_bytes() == persisted
    asyncio.run(scenario())


def test_workflow_http_preflight_does_not_accept_a_background_run_during_outage(monkeypatch):
    import sys
    import src.config as config
    from src.web import workflow_routes
    class Unavailable(RuntimeError):
        code = "checkpoint_unavailable"
    async def unavailable():
        raise Unavailable("checkpoint unavailable")
    async def forbidden(*a, **kw):
        pytest.fail("workflow must not be accepted before checkpoint readiness")
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True, raising=False)
    monkeypatch.setitem(sys.modules, "src.agent.checkpoint_storage", SimpleNamespace(require_checkpoint_available=unavailable))
    manager = SimpleNamespace(run_task=forbidden, run_workflow=forbidden, start_pre_running_task=forbidden)
    monkeypatch.setattr(workflow_routes, "_ensure_http_mutation_allowed", lambda *a: manager)
    async def scenario():
        with pytest.raises(Unavailable):
            await workflow_routes.run_task("wf", "task", object())
        with pytest.raises(Unavailable):
            await workflow_routes.run_workflow("wf", object())
        with pytest.raises(Unavailable):
            await workflow_routes.start_pre_running_task("wf", "task", object())
    asyncio.run(scenario())


@pytest.mark.parametrize("checkpoint_outage", [False, True])
def test_resume_ws_errors_do_not_expose_underlying_exception(monkeypatch, checkpoint_outage):
    from src.web import ws_handlers
    class Failure(RuntimeError):
        code = "checkpoint_unavailable" if checkpoint_outage else "private_database_exception"
    async def fail(*a, **kw):
        raise Failure("secret-dsn-and-private-model-content")
    events = []
    async def emit(event):
        events.append(event)
    monkeypatch.setattr(ws_handlers.event_bus, "emit_chat", emit)
    asyncio.run(ws_handlers._process_checkpoint_resume(SimpleNamespace(resume_checkpoint_session=fail), "test-session"))
    assert len(events) == 1
    assert "secret-dsn-and-private-model-content" not in json.dumps(events)
    assert events[0]["code"] == ("checkpoint_unavailable" if checkpoint_outage else "session_failed")


def test_durable_core_completion_rebinds_the_new_callback_without_replaying_tools():
    from langchain_core.messages import ToolMessage
    from src.workflow.checkpoint_recovery import restore_checkpoint_completion
    session = AgentSession(agent_type="test")
    session.session_checkpoint = {"message_offset": 0}
    session.lc_messages = [
        AIMessage(content="", tool_calls=[{
            "id": "done", "name": "complete_node_task",
            "args": {"summary": "work failed", "status": "failure", "error": "validation"},
        }]),
        ToolMessage(content='{"success": true}', tool_call_id="done"),
    ]
    signals = []
    session._on_node_complete = lambda *args: signals.append(args)
    restore_checkpoint_completion(session)
    assert signals == [(session.session_id, "work failed", "failure", "validation")]
