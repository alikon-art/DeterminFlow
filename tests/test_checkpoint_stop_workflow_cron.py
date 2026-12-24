"""Existing Agent and Cron owners do not finish until actual sync work exits."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.agent.session as session_module
from src.agent.session import AgentSession
from src.cron.runner import run_job
from src.workflow.definition import WorkflowNode
from src.workflow.failure_policy import can_auto_retry, should_auto_skip
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.base import NodeContext
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_checkpoint_stop import eventually
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


def prepare_subsessions(monkeypatch, tmp_path, model, tools):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))

    async def no_compression(self):
        return None

    monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compression)
    runtime = prepare_manager(monkeypatch, model, tools)
    events = []

    async def callback(event):
        events.append(event)

    monkeypatch.setattr(runtime, "_make_event_callback", lambda _id: callback)
    return runtime, events


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("outage", [False, True])
def test_workflow_timeout_keeps_original_session_until_drain_and_requires_resume(monkeypatch, tmp_path, backend, outage):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            # Leave saver/model preparation outside this test's target window;
            # the timeout must hit an already-running real synchronous tool.
            monkeypatch.setattr("src.workflow.nodes.agent.WORKFLOW_NODE_TIMEOUT_SECONDS", 1)
            started, release = threading.Event(), threading.Event()
            effects = []

            def slow_completion():
                from src.session.context import get_session_context
                callback = get_session_context()["on_node_complete"]
                session_id = get_session_context()["session_id"]
                started.set()
                assert release.wait(5)
                effects.append(session_id)
                callback(session_id, "late sync success", "success", "")
                return "late success"

            tool = StructuredTool.from_function(func=slow_completion, name="slow_completion", description="Fake delayed completion")
            model = ScriptedModel(responses=[AIMessage(content="", tool_calls=[{
                "id": "workflow-sync", "name": tool.name, "args": {},
            }])])
            runtime, events = prepare_subsessions(monkeypatch, tmp_path, model, [tool])
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = runtime
            node = WorkflowNode(id="writer", label="writer", agent_type="test", auto_flow=True,
                                first_message="original", auto_retry_count=3, fail_auto_skip=True,
                                enable_complete_node_task=False)
            task = _save_task(manager, task_status="running", node_status="running", node=node)
            state = task.node_states["writer"]
            state.session_id, state.summary, state.error = "", "", ""

            async def checkpoint():
                manager._save_task(task)

            running = asyncio.create_task(AgentNode().execute(NodeContext(
                definition=manager._task_definition(task), node_def=node, node_state=state,
                session_manager=runtime, workflow_id=task.workflow_id, task_id=task.task_id,
                checkpoint=checkpoint,
            )))
            try:
                await eventually(started.is_set)
                session = runtime.get_session(state.session_id)
                await eventually(lambda: session.checkpoint_stopping)
                import sys
                storage = sys.modules["src.agent.checkpoint_storage"]
                available = storage.require_checkpoint_available
                if outage:
                    async def unavailable():
                        error = RuntimeError("store down")
                        error.code = "checkpoint_unavailable"
                        raise error

                    monkeypatch.setattr(storage, "require_checkpoint_available", unavailable)
                assert not running.done() and session.invocation_active
                assert state.status == "running"
                assert not runtime._sub_tasks[session.session_id].done()
                control = await asyncio.wait_for(manager.checkpoint_session_status(task.workflow_id, task.task_id, "writer", session.session_id), .2)
                assert control["reason"] == "workflow_timeout"
                assert control["active_tools"][0]["name"] == "slow_completion"
                assert effects == []
                await eventually(lambda: any(event["type"] == "stream_end" for event in events))
                assert next(event for event in events if event["type"] == "stream_end")["outcome"] == "failed"
            finally:
                release.set()
                result = await asyncio.wait_for(running, 5)
                for session in list(runtime.sessions.values()):
                    await session.stop_consumer()
            assert result.status == "failed" and result.error.startswith("checkpoint_resume_required:")
            assert result.session_id == session.session_id and result.summary != "late sync success"
            assert effects == [session.session_id]
            state.status, state.error = result.status, result.error
            assert not can_auto_retry(node, state) and not should_auto_skip(node, state)
            assert sum(event["type"] == "stream_end" for event in events) == 1
            monkeypatch.setattr(storage, "require_checkpoint_available", available)
            assert (await session._checkpoint_snapshot()).next == ("tools",)
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("stop_mode", ["user", "cron_timeout"])
def test_cron_owner_keeps_job_open_until_true_thread_exit(monkeypatch, tmp_path, backend, stop_mode):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            started, release = threading.Event(), threading.Event()

            def slow():
                started.set()
                assert release.wait(5)
                return "late"

            tool = StructuredTool.from_function(func=slow, name="slow", description="Fake cron sync")
            model = ScriptedModel(responses=[AIMessage(content="", tool_calls=[{"id": "cron-sync", "name": "slow", "args": {}}])])
            runtime, events = prepare_subsessions(monkeypatch, tmp_path, model, [tool])
            results = []
            jobs = SimpleNamespace(mark_job_run=lambda job, status, output: results.append((status, output)))
            # Existing polling is two seconds; the fractional fixture budget
            # reaches the original Cron timeout branch after that first poll.
            job = SimpleNamespace(id="local-stop", prompt="original", agent_type="test", model_override=None,
                                  max_turns=.001 if stop_mode == "cron_timeout" else 1, silent_on_empty=True)
            running = asyncio.create_task(run_job(runtime, jobs, job))
            try:
                await eventually(started.is_set)
                session = next(iter(runtime.sessions.values()))
                if stop_mode == "user":
                    assert (await runtime.stop_checkpoint_session(session.session_id))["control_state"] == "stopping"
                await eventually(lambda: session.checkpoint_stopping)
                assert results == [] and not running.done()
                assert session.invocation_active and session.session_id in runtime._sub_tasks
                assert (await runtime.checkpoint_session_status(session.session_id))["active_tools"][0]["name"] == "slow"
            finally:
                release.set()
                await asyncio.wait_for(running, 5)
                for session in list(runtime.sessions.values()):
                    await session.stop_consumer()
            assert results[0][0] == ("timeout" if stop_mode == "cron_timeout" else "error")
            assert (await session._checkpoint_snapshot()).next == ("tools",)
            terminal = [event for event in events if event["type"] == "stream_end"]
            assert len(terminal) == 1
            assert terminal[0]["outcome"] == ("failed" if stop_mode == "cron_timeout" else "cancelled")
    asyncio.run(scenario())
