"""Exercise cold owner recovery with real Core completion and nested nodes."""
from __future__ import annotations

import asyncio
from collections import Counter
import json
import sys
from types import SimpleNamespace

import pytest
from copy import deepcopy

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

import src.agent.session_lifecycle as lifecycle_module
from src.agent.session import AgentSession
from src.session_index.journal import StaleSourceRevisionError
from src.tools.communication_tools import create_complete_node_task_tool, create_complete_task_tool
from src.workflow.checkpoint_recovery import RESUME_REQUIRED, pending_checkpoint_failure
from src.workflow.definition import WorkflowDef, WorkflowEdge, WorkflowNode, WorkflowTask
from src.workflow.failure_policy import MANUAL_RETRY_TRIGGER, RECOVERY_REISSUE_TRIGGER, begin_node_attempt
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.base import NodeContext
from src.workflow.nodes.subprocess import SubprocessNode
from src.workflow.runtime_models import NodeExecutionState
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_session_checkpoint import checkpoint_execution_reference
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("factory", [create_complete_task_tool, create_complete_node_task_tool])
def test_owner_restore_rebinds_durable_completion_pending_write(monkeypatch, tmp_path, backend, factory):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            calls = Counter()
            durable_completion = asyncio.Event()
            original_put, original_writes = saver.aput, saver.aput_writes
            baseline = {}
            first = None

            async def capture_input(config, checkpoint, metadata, versions):
                result = await original_put(config, checkpoint, metadata, versions)
                if metadata["source"] == "input":
                    baseline["json"] = (tmp_path / f"{first.session_id}.json").read_text()
                return result

            async def observe_writes(config, writes, task_id, task_path=""):
                await original_writes(config, writes, task_id, task_path)
                if any(channel == "messages" and any(
                    isinstance(item, ToolMessage) and item.tool_call_id == "completion-id"
                    for item in (value if isinstance(value, list) else [value])
                ) for channel, value in writes):
                    durable_completion.set()

            monkeypatch.setattr(saver, "aput", capture_input)
            monkeypatch.setattr(saver, "aput_writes", observe_writes)
            complete = factory(None)
            original_complete = complete.coroutine

            async def counted_complete(*args, **kwargs):
                calls["completion"] += 1
                return await original_complete(*args, **kwargs)

            monkeypatch.setattr(complete, "coroutine", counted_complete)

            async def sibling():
                calls["sibling"] += 1
                if calls["sibling"] == 1:
                    await asyncio.wait_for(durable_completion.wait(), timeout=5)
                    raise RuntimeError("fake sibling exhausted")
                return "sibling recovered"

            failing = StructuredTool.from_function(coroutine=sibling, name="sibling", description="Fake sibling")
            tools = [complete, failing]
            first = build_session(monkeypatch, tmp_path, tools=tools, responses=[AIMessage(content="", tool_calls=[
                {"id": "completion-id", "name": complete.name, "args": {"summary": "durable completion summary"}},
                {"id": "sibling-id", "name": failing.name, "args": {}},
            ])])
            first.runtime_scope = "workflow"
            first.workflow_id, first.task_id, first.node_id = "wf-retry", "task-retry", "writer"
            signals = []
            first._on_node_complete = lambda *args: signals.append(args)
            with pytest.raises(RuntimeError, match="fake sibling exhausted"):
                await first.send_message("original completion", max_rounds=4, checkpoint_recipient={"kind": "workflow"})
            assert calls == {"completion": 1, "sibling": 1}
            assert len(signals) == 1
            native = await saver.aget_tuple(first._checkpoint_config())
            assert any(channel == "messages" and any(
                isinstance(item, ToolMessage) and item.tool_call_id == "completion-id"
                for item in (value if isinstance(value, list) else [value])
            ) for _, channel, value in native.pending_writes)

            # Reproduce the last forced pre-run JSON surviving a crash. The
            # hot owner can have loaded it before the task owner repairs disk.
            assert "completion-id" not in baseline["json"]
            (tmp_path / f"{first.session_id}.json").write_text(baseline["json"])
            runtime = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content="ordinary final reply")]), tools)
            stale = AgentSession.load(first.session_id)
            assert not any(isinstance(item, ToolMessage) for item in stale.lc_messages)
            runtime.register_runtime_session(stale)
            manager = _manager(tmp_path, monkeypatch)
            node = WorkflowNode(id="writer", label="writer", agent_type="test", auto_flow=False)
            task = _save_task(manager, task_status="running", node_status="running", node=node)
            task.node_states["writer"].session_id = first.session_id
            manager._save_task(task)
            assert (await manager.recover_workflow_tasks())["failed"] == 1

            async def run_task(*args):
                return {"success": True}

            monkeypatch.setattr(manager, "run_task", run_task)
            result = await manager.resume_checkpoint_session(task.workflow_id, task.task_id, "writer", first.session_id)
            assert result["success"]
            # Cold task-owner projection must not be assumed to have updated
            # the SessionManager's already-loaded, still-stale Python object.
            assert not any(isinstance(item, ToolMessage) for item in stale.lc_messages)
            task = manager._load_task(task.workflow_id, task.task_id)
            active = begin_node_attempt(task.node_states["writer"], started_at="2026-10-17T00:00:00Z")
            result = await AgentNode().execute(NodeContext(
                definition=manager._task_definition(task), node_def=node, node_state=active,
                parameter_values=task.parameter_values, session_manager=runtime,
                workflow_id=task.workflow_id, task_id=task.task_id,
            ))
            assert result.status == "completed"
            assert result.session_id == first.session_id
            assert result.summary == "durable completion summary"
            assert calls == {"completion": 1, "sibling": 2}
            assert stale.get_last_assistant_message() == "ordinary final reply"
            assert sum(item["type"] == "user" for item in stale.record) == 1
            assert sum(item["type"] == "tool" for item in stale.record) == 2
            await stale.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_real_nested_checkpoint_and_approval_recovery_preserves_child_session(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))

            async def no_compression(self):
                pass

            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compression)
            model = ScriptedModel(responses=[AIMessage(content="nested writer finished")])
            runtime = prepare_manager(monkeypatch, model, [])
            manager = _manager(tmp_path, monkeypatch)
            grandchild = WorkflowDef(workflow_id="wf-grandchild", nodes=[
                WorkflowNode(id="writer", node_type="agent", agent_type="test", auto_flow=True, first_message="write"),
                WorkflowNode(id="review", node_type="approval"),
            ], edges=[WorkflowEdge(source="writer", target="review")])
            child = WorkflowDef(workflow_id="wf-child", nodes=[WorkflowNode(
                id="inner", node_type="subprocess", sub_workflow_id=grandchild.workflow_id,
            )])
            outer_node = WorkflowNode(id="outer", node_type="subprocess", sub_workflow_id=child.workflow_id)
            parent = WorkflowDef(workflow_id="wf-parent", nodes=[outer_node])
            for definition in (child, grandchild):
                directory = tmp_path / "workflows" / definition.workflow_id
                directory.mkdir(parents=True)
                (directory / "definition.json").write_text(json.dumps(definition.to_dict()))
            outer = NodeExecutionState(node_id="outer", status="running", attempt_count=1)
            task = WorkflowTask(task_id="nested-task", workflow_id=parent.workflow_id, status="running",
                                snapshot_definition=parent.to_dict(), node_states={"outer": outer})
            manager._save_task(task)
            waiting = asyncio.Event()

            async def emit(event):
                if event.get("type") == "wf_approval_required":
                    waiting.set()

            monkeypatch.setattr("src.web.event_bus.event_bus.emit_event", emit)

            async def checkpoint():
                manager._save_task(task)

            running = asyncio.create_task(SubprocessNode().execute(NodeContext(
                definition=parent, node_def=outer_node, node_state=outer, workflow_id=task.workflow_id,
                task_id=task.task_id, session_manager=runtime, checkpoint=checkpoint,
            )))
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
                interrupted = manager._load_task(task.workflow_id, task.task_id)
                inner = interrupted.node_states["outer"].child_states["inner"]
                writer, approval = inner.child_states["writer"], inner.child_states["review"]
                assert interrupted.node_states["outer"].session_id == inner.session_id == ""
                assert inner.status == "running"
                assert writer.status == "completed" and writer.session_id
                assert not writer.child_states
                assert approval.status == "waiting_approval"
                session = runtime.get_session(writer.session_id)
                await session.async_save(force=True, strict=True)
                reference = dict(session.session_checkpoint)
                assert not (await session._checkpoint_snapshot()).next
            finally:
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)

            async def run_task(*args):
                return {"success": True}

            monkeypatch.setattr(manager, "run_task", run_task)
            recovery = await manager.recover_workflow_tasks()
            assert recovery["resumed"] == 1 and recovery["failed"] == 0
            recovered = manager._load_task(task.workflow_id, task.task_id)
            outer_state = recovered.node_states["outer"]
            assert outer_state.status == "pending"
            assert outer_state.next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            assert not str(outer_state.error).startswith("checkpoint_resume_required:")
            inner = outer_state.child_states["inner"]
            assert inner.session_id == ""
            assert inner.next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            assert inner.child_states["writer"].session_id == writer.session_id
            assert inner.child_states["writer"].status == "completed"
            assert inner.child_states["writer"].attempt_count == 1
            assert inner.child_states["review"].status == "pending"
            assert inner.child_states["review"].next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            assert checkpoint_execution_reference(AgentSession.load(writer.session_id).session_checkpoint) == checkpoint_execution_reference(reference)
            assert model.position == 1

            resumed_waiting = asyncio.Event()

            async def emit_again(event):
                if event.get("type") == "wf_approval_required" and event.get("node_id") == "review":
                    resumed_waiting.set()

            monkeypatch.setattr("src.web.event_bus.event_bus.emit_event", emit_again)
            active = begin_node_attempt(outer_state, started_at="2026-10-17T00:02:00Z")
            recovered.node_states["outer"] = active

            async def checkpoint_again():
                manager._save_task(recovered)

            continued = asyncio.create_task(SubprocessNode().execute(NodeContext(
                definition=parent, node_def=outer_node, node_state=active, workflow_id=task.workflow_id,
                task_id=task.task_id, session_manager=runtime, checkpoint=checkpoint_again,
            )))
            try:
                await asyncio.wait_for(resumed_waiting.wait(), timeout=5)
                persisted = manager._load_task(task.workflow_id, task.task_id)
                resumed_inner = persisted.node_states["outer"].child_states["inner"]
                assert resumed_inner.child_states["writer"].session_id == writer.session_id
                assert resumed_inner.child_states["writer"].status == "completed"
                assert resumed_inner.child_states["review"].status == "waiting_approval"
                assert model.position == 1
            finally:
                continued.cancel()
                await asyncio.gather(continued, return_exceptions=True)
            await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_running_nested_owner_checkpoint_waits_for_explicit_resume(monkeypatch, tmp_path, backend):
    """A finished nested writer can still be `running` on disk after a crash.

    Sibling approval keeps its existing reissue. Startup recovery must not
    execute the writer, model, or tool. Explicit owner resume delivers the
    original result and reaches the same approval wait.
    """

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))

            async def no_compression(self):
                pass

            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compression)
            tool_calls = []

            async def write_note():
                tool_calls.append("write_note")
                return "noted"

            tool = StructuredTool.from_function(
                coroutine=write_note, name="write_note", description="Record one note",
            )
            model = ScriptedModel(responses=[
                AIMessage(content="", tool_calls=[{
                    "id": "note-1", "name": "write_note", "args": {},
                }]),
                AIMessage(content="nested writer finished"),
            ])
            runtime = prepare_manager(monkeypatch, model, [tool])
            manager = _manager(tmp_path, monkeypatch)
            grandchild = WorkflowDef(workflow_id="wf-grandchild", nodes=[
                WorkflowNode(id="writer", node_type="agent", agent_type="test", auto_flow=True, first_message="write"),
                WorkflowNode(id="review", node_type="approval"),
            ], edges=[WorkflowEdge(source="writer", target="review")])
            child = WorkflowDef(workflow_id="wf-child", nodes=[WorkflowNode(
                id="inner", node_type="subprocess", sub_workflow_id=grandchild.workflow_id,
            )])
            outer_node = WorkflowNode(id="outer", node_type="subprocess", sub_workflow_id=child.workflow_id)
            parent = WorkflowDef(workflow_id="wf-parent", nodes=[outer_node])
            for definition in (child, grandchild):
                directory = tmp_path / "workflows" / definition.workflow_id
                directory.mkdir(parents=True)
                (directory / "definition.json").write_text(json.dumps(definition.to_dict()))
            outer = NodeExecutionState(node_id="outer", status="running", attempt_count=1)
            task = WorkflowTask(
                task_id="nested-owner-task", workflow_id=parent.workflow_id, status="running",
                snapshot_definition=parent.to_dict(), node_states={"outer": outer},
            )
            manager._save_task(task)
            waiting = asyncio.Event()

            async def emit(event):
                if event.get("type") == "wf_approval_required":
                    waiting.set()

            monkeypatch.setattr("src.web.event_bus.event_bus.emit_event", emit)

            async def checkpoint():
                manager._save_task(task)

            running = asyncio.create_task(SubprocessNode().execute(NodeContext(
                definition=parent, node_def=outer_node, node_state=outer, workflow_id=task.workflow_id,
                task_id=task.task_id, session_manager=runtime, checkpoint=checkpoint,
            )))
            session = None
            writer_session_id = ""
            record_before = []
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
                persisted = manager._load_task(task.workflow_id, task.task_id)
                inner = persisted.node_states["outer"].child_states["inner"]
                writer = inner.child_states["writer"]
                approval = inner.child_states["review"]
                assert persisted.status == "running"
                assert persisted.node_states["outer"].status == "running"
                assert inner.status == "running"
                assert writer.status == "completed" and writer.session_id
                assert approval.status == "waiting_approval"
                assert writer.summary == "nested writer finished"
                assert tool_calls == ["write_note"]
                assert model.position == 2
                session = runtime.get_session(writer.session_id)
                await session.async_save(force=True, strict=True)
                assert not (await session._checkpoint_snapshot()).next
                writer_session_id = writer.session_id
                record_before = deepcopy(session.record)
            finally:
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)

            crashed = manager._load_task(task.workflow_id, task.task_id)
            crashed_inner = crashed.node_states["outer"].child_states["inner"]
            crashed_writer = crashed_inner.child_states["writer"]
            # The native graph is durable, but the task child is still running.
            crashed_writer.status = "running"
            crashed_writer.completed_at = None
            manager._save_task(crashed)
            crashed = manager._load_task(task.workflow_id, task.task_id)
            crashed_inner = crashed.node_states["outer"].child_states["inner"]
            crashed_writer = crashed_inner.child_states["writer"]
            crashed_approval = crashed_inner.child_states["review"]
            assert crashed.status == "running"
            assert crashed.node_states["outer"].status == "running"
            assert crashed_inner.status == "running"
            assert crashed_writer.status == "running"
            assert crashed_writer.session_id == writer_session_id
            assert crashed_approval.status == "waiting_approval"

            async def refuse_automatic_run(*_args):
                pytest.fail("startup recovery must not execute the nested writer")

            monkeypatch.setattr(manager, "run_task", refuse_automatic_run)
            recovery = await manager.recover_workflow_tasks()
            assert recovery["failed"] == 1 and recovery["resumed"] == 0 and recovery["scheduled"] == 0
            assert not manager._retry_timers
            recovered = manager._load_task(task.workflow_id, task.task_id)
            recovered_outer = recovered.node_states["outer"]
            recovered_inner = recovered_outer.child_states["inner"]
            recovered_writer = recovered_inner.child_states["writer"]
            recovered_approval = recovered_inner.child_states["review"]
            assert recovered.status == "failed"
            assert recovered_outer.status == "failed"
            assert str(recovered_outer.error).startswith("checkpoint_resume_required:")
            assert recovered_writer.status == "failed"
            assert recovered_writer.session_id == writer_session_id
            assert str(recovered_writer.error).startswith("checkpoint_resume_required:")
            assert recovered_writer.attempt_count == 1
            assert recovered_approval.status == "pending"
            assert recovered_approval.next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            assert model.position == 2
            assert tool_calls == ["write_note"]

            probe_inner = deepcopy(recovered_inner)
            probe = await SubprocessNode().execute(NodeContext(
                definition=child,
                node_def=child.nodes[0],
                node_state=probe_inner,
                workflow_id=task.workflow_id,
                task_id=task.task_id,
                session_manager=runtime,
            ))
            assert probe.status == "failed"
            assert str(probe.error).startswith("checkpoint_resume_required:")
            assert probe_inner.child_states["writer"].session_id == writer_session_id
            assert probe_inner.child_states["writer"].status == "failed"
            assert probe_inner.child_states["review"].status == "pending"
            assert probe_inner.child_states["review"].next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            assert model.position == 2
            assert tool_calls == ["write_note"]

            async def accept_explicit(*_args):
                return {"success": True}

            monkeypatch.setattr(manager, "run_task", accept_explicit)
            resumed = await manager.resume_checkpoint_session(
                task.workflow_id, task.task_id, "writer", writer_session_id,
            )
            assert resumed["success"] is True, resumed
            current = manager._load_task(task.workflow_id, task.task_id)
            active = begin_node_attempt(current.node_states["outer"], started_at="2026-10-17T00:05:00Z")
            current.node_states["outer"] = active
            resumed_waiting = asyncio.Event()

            async def emit_again(event):
                if event.get("type") == "wf_approval_required" and event.get("node_id") == "review":
                    resumed_waiting.set()

            monkeypatch.setattr("src.web.event_bus.event_bus.emit_event", emit_again)

            async def checkpoint_again():
                manager._save_task(current)

            continued = asyncio.create_task(SubprocessNode().execute(NodeContext(
                definition=parent, node_def=outer_node, node_state=active, workflow_id=task.workflow_id,
                task_id=task.task_id, session_manager=runtime, checkpoint=checkpoint_again,
            )))
            try:
                await asyncio.wait_for(resumed_waiting.wait(), timeout=5)
                delivered = manager._load_task(task.workflow_id, task.task_id)
                delivered_inner = delivered.node_states["outer"].child_states["inner"]
                delivered_writer = delivered_inner.child_states["writer"]
                assert delivered_writer.status == "completed"
                assert delivered_writer.session_id == writer_session_id
                assert delivered_writer.summary == "nested writer finished"
                assert delivered_inner.child_states["review"].status == "waiting_approval"
                assert model.position == 2
                assert tool_calls == ["write_note"]
                restored = AgentSession.load(writer_session_id)

                def stable(record):
                    return [
                        (item.get("type"), item.get("content"), item.get("tool_call_id"), item.get("status"))
                        for item in record
                    ]

                assert stable(restored.record) == stable(record_before)
                assert sum(item.get("type") == "user" for item in restored.record) == 1
                assert sum(item.get("type") == "tool" for item in restored.record) == 1
            finally:
                continued.cancel()
                await asyncio.gather(continued, return_exceptions=True)
            if session is not None:
                await session.stop_consumer()
    asyncio.run(scenario())


def _failed_validation_task(manager, node, session_id: str):
    # The running task file already has a committed revision for this same
    # workflow/task id. The rebuilt failed-validation body continues from
    # that legal snapshot; it does not start again at revision 0.
    current = manager._load_task("wf-retry", "task-retry")
    task = _save_task(
        manager, task_status="failed", node_status="failed", node=node,
        storage_revision=None if current is None else current.storage_revision,
    )
    state = task.node_states["writer"]
    state.session_id = session_id
    state.error = "LLM 输出校验失败 [invalid_json]: LLM 最终输出不是有效 JSON"
    state.attempt_count = 1
    state.summary = ""
    manager._save_task(task)
    return task


@pytest.mark.parametrize("backend", ["sqlite"])
def test_completed_graph_output_validation_uses_ordinary_manual_retry(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))
            model = ScriptedModel(responses=[
                AIMessage(content="not json"),
                AIMessage(content='{"body":"repaired output"}'),
            ])
            runtime = prepare_manager(monkeypatch, model, [])
            manager = _manager(tmp_path, monkeypatch)
            node = WorkflowNode(
                id="writer", label="writer", agent_type="test", auto_flow=True,
                first_message="write", json_output_field="body", enable_complete_node_task=False,
            )
            task = _save_task(manager, task_status="running", node_status="pending", node=node)
            active = begin_node_attempt(task.node_states["writer"], started_at="2026-10-17T00:00:00Z")
            failed = await AgentNode().execute(NodeContext(
                definition=manager._task_definition(task), node_def=node, node_state=active,
                parameter_values=task.parameter_values, session_manager=runtime,
                workflow_id=task.workflow_id, task_id=task.task_id,
            ))
            assert failed.status == "failed" and "[invalid_json]" in failed.error
            original = runtime.get_session(failed.session_id)
            assert not (await original._checkpoint_snapshot()).next
            saved = _failed_validation_task(manager, node, failed.session_id)

            async def run_task(*_args):
                return {"success": True}

            monkeypatch.setattr(manager, "run_task", run_task)
            retried = await manager.retry_node(
                saved.workflow_id, saved.task_id, "writer", saved.node_states["writer"].attempt_count,
            )
            assert retried["success"] is True and retried["trigger"] == MANUAL_RETRY_TRIGGER
            pending = manager._load_task(saved.workflow_id, saved.task_id).node_states["writer"]
            assert pending.session_id == ""
            assert pending.next_attempt_trigger == MANUAL_RETRY_TRIGGER
            second = await AgentNode().execute(NodeContext(
                definition=manager._task_definition(saved), node_def=node,
                node_state=begin_node_attempt(pending, started_at="2026-10-17T00:03:00Z"),
                parameter_values=saved.parameter_values, session_manager=runtime,
                workflow_id=saved.workflow_id, task_id=saved.task_id,
            ))
            assert second.status == "completed"
            assert second.session_id != failed.session_id
            assert "repaired output" in second.summary
            assert model.position == 2
            assert sum(item["type"] == "user" for item in original.record) == 1
            await original.stop_consumer()
            await runtime.get_session(second.session_id).stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_completed_graph_retry_fails_closed_when_checkpoint_store_is_down(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            model = ScriptedModel(responses=[AIMessage(content="not json")])
            runtime = prepare_manager(monkeypatch, model, [])
            manager = _manager(tmp_path, monkeypatch)
            node = WorkflowNode(
                id="writer", label="writer", agent_type="test", auto_flow=True,
                first_message="write", json_output_field="body", enable_complete_node_task=False,
                auto_retry_count=2,
            )
            task = _save_task(manager, task_status="running", node_status="pending", node=node)
            failed = await AgentNode().execute(NodeContext(
                definition=manager._task_definition(task), node_def=node,
                node_state=begin_node_attempt(task.node_states["writer"], started_at="2026-10-17T00:00:00Z"),
                parameter_values=task.parameter_values, session_manager=runtime,
                workflow_id=task.workflow_id, task_id=task.task_id,
            ))
            assert "[invalid_json]" in failed.error
            saved = _failed_validation_task(manager, node, failed.session_id)

            class Unavailable(RuntimeError):
                code = "checkpoint_unavailable"

            async def down():
                raise Unavailable("checkpoint store down")

            monkeypatch.setitem(sys.modules, "src.agent.checkpoint_storage", SimpleNamespace(
                get_checkpointer=down, require_checkpoint_available=down,
            ))

            async def forbidden(*_args):
                pytest.fail("ordinary retry must not start while the checkpoint store is unreadable")

            monkeypatch.setattr(manager, "run_task", forbidden)
            rejected = await manager.retry_node(
                saved.workflow_id, saved.task_id, "writer", saved.node_states["writer"].attempt_count,
            )
            assert rejected["error"] == "checkpoint_resume_required"
            current = manager._load_task(saved.workflow_id, saved.task_id)
            assert current.node_states["writer"].session_id == failed.session_id
            assert current.status == "failed"
            await runtime.get_session(failed.session_id).stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize(
    ("auto_retry_count", "fail_auto_skip"),
    [(3, False), (0, True)],
)
def test_explicit_owner_resume_delivers_persisted_graph_without_rerun(
    monkeypatch, tmp_path, backend, auto_retry_count, fail_auto_skip,
):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))
            model = ScriptedModel(responses=[AIMessage(content="durable final reply")])
            runtime = prepare_manager(monkeypatch, model, [])
            session = build_session(monkeypatch, tmp_path, tools=[], responses=[])
            session.setup_graph(model, [])
            session.runtime_scope = "workflow"
            session.workflow_id, session.task_id, session.node_id = "wf-retry", "task-retry", "writer"
            assert await session.send_message("write", max_rounds=4, checkpoint_recipient={"kind": "workflow"}) == "durable final reply"
            await session.async_save(force=True, strict=True)
            assert not (await session._checkpoint_snapshot()).next
            assert model.position == 1
            manager = _manager(tmp_path, monkeypatch)
            node = WorkflowNode(
                id="writer", label="writer", agent_type="test", auto_flow=True,
                first_message="write", enable_complete_node_task=False,
                auto_retry_count=auto_retry_count, fail_auto_skip=fail_auto_skip,
            )
            task = _save_task(manager, task_status="running", node_status="running", node=node)
            task.node_states["writer"].session_id = session.session_id
            manager._save_task(task)
            before_retry_count = task.node_states["writer"].automatic_retry_count

            async def not_during_scan(*_args):
                pytest.fail("a finished native graph must not continue automatically")

            monkeypatch.setattr(manager, "run_task", not_during_scan)
            recovery = await manager.recover_workflow_tasks()
            assert recovery["failed"] == 1 and recovery["resumed"] == 0 and recovery["scheduled"] == 0
            assert not manager._retry_timers
            crashed = manager._load_task(task.workflow_id, task.task_id)
            held = crashed.node_states["writer"]
            assert crashed.status == "failed"
            assert held.status == "failed"
            assert held.is_skipped is False
            assert held.session_id == session.session_id
            assert held.next_retry_at is None
            assert held.next_attempt_trigger != "auto_retry"
            assert held.automatic_retry_count == before_retry_count
            assert held.error.startswith("checkpoint_resume_required:")
            assert model.position == 1

            async def accept_explicit(*_args):
                return {"success": True}

            monkeypatch.setattr(manager, "run_task", accept_explicit)
            resumed = await manager.resume_checkpoint_session(
                task.workflow_id, task.task_id, "writer", session.session_id,
            )
            assert resumed["success"] is True, resumed
            assert resumed["session_id"] == session.session_id
            current = manager._load_task(task.workflow_id, task.task_id)
            state = current.node_states["writer"]
            assert state.next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            assert state.session_id == session.session_id
            runtime.register_runtime_session(AgentSession.load(session.session_id))
            delivered = await AgentNode().execute(NodeContext(
                definition=manager._task_definition(current), node_def=node,
                node_state=begin_node_attempt(state, started_at="2026-10-17T00:04:00Z"),
                parameter_values=current.parameter_values, session_manager=runtime,
                workflow_id=task.workflow_id, task_id=task.task_id,
            ))
            assert delivered.status == "completed"
            assert delivered.session_id == session.session_id
            assert delivered.summary == "durable final reply"
            assert model.position == 1
            restored = runtime.get_session(session.session_id)
            assert sum(item["type"] == "user" for item in restored.record) == 1
            await restored.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_missing_native_snapshot_blocks_ordinary_retry(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))
            model = ScriptedModel(responses=[AIMessage(content="durable final reply")])
            session = build_session(monkeypatch, tmp_path, tools=[], responses=[])
            session.setup_graph(model, [])
            session.runtime_scope = "workflow"
            session.workflow_id, session.task_id, session.node_id = "wf-retry", "task-retry", "writer"
            assert await session.send_message("write", max_rounds=4, checkpoint_recipient={"kind": "workflow"}) == "durable final reply"
            await session.async_save(force=True, strict=True)
            present = await session._checkpoint_snapshot()
            assert present is not None and not present.next
            await saver.adelete_thread(session._checkpoint_config()["configurable"]["thread_id"])
            missing = AgentSession.load(session.session_id)
            assert missing.session_checkpoint and await missing._checkpoint_snapshot() is None
            assert await pending_checkpoint_failure(missing) == RESUME_REQUIRED

            manager = _manager(tmp_path, monkeypatch)
            node = WorkflowNode(
                id="writer", label="writer", agent_type="test", auto_flow=True,
                first_message="write", enable_complete_node_task=False,
                auto_retry_count=3, fail_auto_skip=True,
            )
            saved = _failed_validation_task(manager, node, missing.session_id)

            async def forbidden(*_args):
                pytest.fail("a missing native snapshot must not open an ordinary retry")

            monkeypatch.setattr(manager, "run_task", forbidden)
            rejected = await manager.retry_node(
                saved.workflow_id, saved.task_id, "writer", saved.node_states["writer"].attempt_count,
            )
            assert rejected["error"] == "checkpoint_resume_required"
            current = manager._load_task(saved.workflow_id, saved.task_id)
            assert current.status == "failed"
            assert current.node_states["writer"].session_id == missing.session_id
            assert model.position == 1
            await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_complete_task_before_graph_end_still_requires_explicit_resume(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            complete = create_complete_task_tool(None)
            session = build_session(monkeypatch, tmp_path, tools=[complete], responses=[AIMessage(
                content="", tool_calls=[{"id": "completion-id", "name": complete.name, "args": {"summary": "early summary"}}],
            )])
            session._checkpoint_saver = saver
            session.compiled_graph = session._checkpoint_graph_builder.compile(
                checkpointer=saver, interrupt_after=["tools"],
            )
            session.runtime_scope = "workflow"
            session.workflow_id, session.task_id, session.node_id = "wf-retry", "task-retry", "writer"
            await session.send_message("original", max_rounds=4, checkpoint_recipient={"kind": "workflow"})
            await session.async_save(force=True, strict=True)
            snapshot = await session._checkpoint_snapshot()
            assert snapshot.next

            def _has_completion(value) -> bool:
                items = value if isinstance(value, list) else [value]
                return any(isinstance(item, ToolMessage) and item.tool_call_id == "completion-id" for item in items)

            assert any(_has_completion(message) for message in snapshot.values.get("messages") or []) or any(
                channel == "messages" and _has_completion(value)
                for _task, channel, value in (snapshot.pending_writes or [])
            )
            manager = _manager(tmp_path, monkeypatch)
            node = WorkflowNode(
                id="writer", label="writer", agent_type="test", auto_flow=False,
                auto_retry_count=3, fail_auto_skip=True,
            )
            task = _save_task(manager, task_status="running", node_status="running", node=node)
            task.node_states["writer"].session_id = session.session_id
            task.node_states["writer"].summary = "early summary"
            task.node_states["writer"].status = "running"
            manager._save_task(task)

            async def forbidden(*_args):
                pytest.fail("unfinished native graph must not auto-resume")

            monkeypatch.setattr(manager, "run_task", forbidden)
            recovery = await manager.recover_workflow_tasks()
            assert recovery["failed"] == 1 and recovery["resumed"] == 0
            assert not manager._retry_timers
            current = manager._load_task(task.workflow_id, task.task_id)
            state = current.node_states["writer"]
            assert state.session_id == session.session_id
            assert state.error.startswith("checkpoint_resume_required:")
            rejected = await manager.retry_node(task.workflow_id, task.task_id, "writer", state.attempt_count)
            assert rejected["error"] == "checkpoint_resume_required"
            await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_projection_refresh_rejects_stale_overwrite_of_a_different_turn(monkeypatch, tmp_path, backend):
    """A refreshed projection may adopt only the same native turn's revision."""
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            hot = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="original result")])
            hot.runtime_scope = "workflow"
            hot.workflow_id, hot.task_id, hot.node_id = "wf", "task", "writer"
            await hot.send_message("original", checkpoint_recipient={"kind": "workflow"})
            original_turn = hot.session_checkpoint["turn_id"]
            stale_revision = hot.storage_revision
            writer = AgentSession.load(hot.session_id)
            writer.session_checkpoint["turn_id"] = "later-turn"
            writer.session_checkpoint["thread_id"] = f"{hot.session_id}:later-turn"
            writer.status = "later-turn-kept"
            await writer.async_save(force=True, strict=True)
            assert writer.storage_revision > stale_revision
            hot.status = "stale-overwrite"
            with pytest.raises(StaleSourceRevisionError):
                await hot.async_save(force=True, strict=True)
            path = tmp_path / f"{hot.session_id}.json"

            def kept_turn():
                kept = json.loads(path.read_text())
                return kept["status"], kept["session_checkpoint"]["turn_id"], kept["storage_revision"]

            assert kept_turn() == ("later-turn-kept", "later-turn", writer.storage_revision)
            with pytest.raises(StaleSourceRevisionError):
                await hot.refresh_checkpoint_projection()
            assert kept_turn() == ("later-turn-kept", "later-turn", writer.storage_revision)
            assert original_turn != "later-turn"
            assert await saver.aget_tuple(hot._checkpoint_config()) is not None
            await hot.stop_consumer()
    asyncio.run(scenario())


# --- Merged from test_checkpoint_revision_owner_guard.py ---
"""Recovery must not adopt a newer token for unrelated durable source state."""
import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

from src.agent.session import AgentSession
from src.session_index.journal import StaleSourceRevisionError
from tests.test_session_checkpoint import build_session, install_saver, native_saver


async def _finished_turn(monkeypatch, tmp_path, saver):
    install_saver(monkeypatch, saver)
    hot = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="result")])
    hot.runtime_scope = "workflow"
    hot.resource_owner = "old-owner"
    await hot.send_message("input", checkpoint_recipient={"kind": "workflow"})
    return hot


async def _reject_same_turn_source_change(hot, tmp_path, mutate, checks):
    writer = AgentSession.load(hot.session_id)
    assert writer.session_checkpoint["turn_id"] == hot.session_checkpoint["turn_id"]
    mutate(writer)
    await writer.async_save(force=True, strict=True)
    path = tmp_path / f"{hot.session_id}.json"
    before = path.read_bytes()
    try:
        with pytest.raises(StaleSourceRevisionError):
            await hot.refresh_checkpoint_projection()
        assert path.read_bytes() == before
        saved = json.loads(before)
        assert saved["session_checkpoint"]["turn_id"] == hot.session_checkpoint["turn_id"]
        checks(saved)
    finally:
        await hot.stop_consumer()


@pytest.mark.parametrize("backend", ["sqlite"])
def test_same_turn_projection_keeps_newer_owner(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            hot = await _finished_turn(monkeypatch, tmp_path, saver)

            def mutate(writer):
                writer.resource_owner = "new-owner"

            def checks(saved):
                assert saved["resource_owner"] == "new-owner"

            await _reject_same_turn_source_change(hot, tmp_path, mutate, checks)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_same_turn_projection_keeps_newer_scope_configuration_and_identity(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            hot = await _finished_turn(monkeypatch, tmp_path, saver)

            def mutate(writer):
                writer.runtime_scope = "interactive"
                writer.scope_hash = "scope-b"
                writer.model_params = {"temperature": 0.2}
                writer.external_ref = "external-b"
                writer.lifecycle_profile = "delegated"

            def checks(saved):
                assert saved["runtime_scope"] == "interactive"
                assert saved["scope_hash"] == "scope-b"
                assert saved["model_params"] == {"temperature": 0.2}
                assert saved["external_ref"] == "external-b"
                assert saved["lifecycle_profile"] == "delegated"
                assert saved["resource_owner"] == "old-owner"

            await _reject_same_turn_source_change(hot, tmp_path, mutate, checks)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_same_turn_projection_keeps_newer_history_and_display_metadata(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            hot = await _finished_turn(monkeypatch, tmp_path, saver)
            assert hot.session_checkpoint["record_offset"] >= 1

            def mutate(writer):
                # The current user message is already below the turn offset.
                writer.record[0]["client_timeline"] = "kept-history"
                writer.record.append({
                    "id": "evt_display",
                    "type": "compression_divider",
                    "content": "kept-display",
                })

            def checks(saved):
                assert saved["record"][0]["client_timeline"] == "kept-history"
                assert saved["record"][0]["content"] == "input"
                assert saved["record"][-1] == {
                    "id": "evt_display",
                    "type": "compression_divider",
                    "content": "kept-display",
                }
                assert saved["resource_owner"] == "old-owner"

            await _reject_same_turn_source_change(hot, tmp_path, mutate, checks)

    asyncio.run(scenario())
