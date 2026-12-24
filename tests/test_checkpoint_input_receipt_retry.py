"""A parked input failure reissues lost approvals only on explicit retry."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agent.session import AgentSession
from src.workflow.definition import WorkflowDef, WorkflowNode
from src.workflow.runtime_models import NodeExecutionState
from tests.test_checkpoint_input_receipt_startup import kill_workflow
from tests.test_checkpoint_stop_workflow_cron import prepare_subsessions
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


# Cold startup after a real interrupted Workflow must preserve exactly one
# approval waiter.
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("nested", [False, True])
def test_startup_parked_input_explicit_retry_and_approve_registers_one_waiter(monkeypatch, tmp_path, backend, nested):
    async def scenario():
        path = tmp_path / "retry"
        original_id = kill_workflow(path, backend, True, "preparing")
        async with native_saver(backend, path) as saver:
            install_saver(monkeypatch, saver)
            model = ScriptedModel(responses=[AIMessage(content="explicitly resent")])
            runtime, _events = prepare_subsessions(monkeypatch, path, model, [])
            manager = _manager(path, monkeypatch)
            manager._session_manager = manager._engine._session_manager = runtime
            task = manager._load_task("receipt-workflow", "receipt-task")
            parent = task.node_states["subflow"]
            approval = NodeExecutionState(node_id="approval", status="waiting_approval", attempt_count=2,
                                          summary="stored review", outputs={"draft": "kept"},
                                          rejection_history=[{"reason": "preserved"}])
            parent.child_states["approval"] = deepcopy(approval)
            terminal = deepcopy(parent.child_states["done"])
            key = "__ai_company_subprocess_checkpoint_v1__"
            # Extend the persisted snapshot with a lost approval. Startup reads
            # this snapshot; the explicit retry executes the real node plugins.
            child = WorkflowDef.from_dict(parent.input_snapshot[key]["child_definition"])
            child.nodes.append(WorkflowNode(id="approval", node_type="approval"))
            parent.input_snapshot[key]["child_definition"] = child.to_dict()
            if nested:
                wrapper = WorkflowDef(workflow_id="receipt-wrapper", nodes=[WorkflowNode(
                    id="inner", node_type="subprocess", sub_workflow_id=child.workflow_id,
                )])
                snapshot = deepcopy(parent.input_snapshot)
                snapshot[key].update(sub_workflow_id=wrapper.workflow_id, child_definition=wrapper.to_dict())
                task.node_states["subflow"] = NodeExecutionState(
                    node_id="subflow", status="running", attempt_count=1, input_snapshot=snapshot,
                    child_states={"inner": replace(parent, node_id="inner")},
                )
                definition = manager._task_definition(task)
                definition.get_node("subflow").sub_workflow_id = wrapper.workflow_id
                task.snapshot_definition = definition.to_dict()
            manager._save_task(task)
            run_task, calls = manager.run_task, []

            async def no_dispatch(*args, **kwargs):
                calls.append((args, kwargs))
                return {"success": True}

            monkeypatch.setattr(manager, "run_task", no_dispatch)
            summary = await manager.recover_workflow_tasks()
            assert summary["failed"] == 1 and summary["errors"] == 0
            assert not calls and not manager._retry_timers and model.position == 0
            recovered = manager._load_task(task.workflow_id, task.task_id)
            subtree = recovered.node_states["subflow"]
            if nested:
                subtree = subtree.child_states["inner"]
            assert subtree.child_states["approval"] == approval
            assert subtree.child_states["done"] == terminal
            assert subtree.child_states["writer"].session_id == original_id
            assert not manager._engine._pending_approvals
            assert not manager.approve_node(task.workflow_id, task.task_id, "approval", True)["success"]

            monkeypatch.setattr(manager, "run_task", run_task)
            waiting, approvals = asyncio.Event(), []

            async def emit(event):
                if event.get("type") == "wf_approval_required":
                    approvals.append(event)
                    waiting.set()

            monkeypatch.setattr("src.web.event_bus.event_bus.emit_event", emit)
            runner = None
            try:
                attempt = recovered.node_states["subflow"].attempt_count
                result = await manager.retry_node(task.workflow_id, task.task_id, "subflow", attempt)
                assert result["success"]
                runner = manager._running_tasks[task.task_id]
                await asyncio.wait_for(waiting.wait(), 5)
                approval_key = (task.workflow_id, task.task_id, "approval")
                waiter = manager._engine._pending_approvals[approval_key]
                duplicate = await asyncio.gather(*(manager.retry_node(
                    task.workflow_id, task.task_id, "subflow", attempt,
                ) for _ in range(2)))
                assert all(item["error"] == "node_control_conflict" for item in duplicate)
                assert manager._engine._pending_approvals == {approval_key: waiter}
                assert len(approvals) == 1 and model.position == 1
                assert manager.approve_node(task.workflow_id, task.task_id, "approval", True)["success"]
                await asyncio.wait_for(runner, 5)
                finished = manager._load_task(task.workflow_id, task.task_id)
                assert finished.status == "completed" and not manager._engine._pending_approvals
                subtree = finished.node_states["subflow"]
                if nested:
                    subtree = subtree.child_states["inner"]
                assert subtree.child_states["done"] == terminal
                assert subtree.child_states["approval"].status == "completed"
                assert subtree.child_states["writer"].session_id != original_id
                assert AgentSession.load(original_id).record[-1]["input_receipt"]["state"] == "not_received"
                assert sum(isinstance(item, HumanMessage) and item.content == "crashed workflow input"
                           for item in model.received_messages[-1]) == 1
            finally:
                if runner is not None and not runner.done():
                    runner.cancel()
                    await asyncio.gather(runner, return_exceptions=True)
                await manager.shutdown_task_recovery()
                for session in list(runtime.sessions.values()):
                    await session.stop_consumer()
    asyncio.run(scenario())


def test_ordinary_manual_retry_preserves_existing_child_approval_semantics(monkeypatch, tmp_path):
    manager = _manager(tmp_path, monkeypatch)
    task = _save_task(manager)
    approval = NodeExecutionState(node_id="approval", status="waiting_approval", attempt_count=2,
                                  summary="stored review", outputs={"draft": "kept"})
    task.node_states["writer"].child_states["approval"] = deepcopy(approval)
    manager._save_task(task)
    calls = []

    async def no_dispatch(*args, **kwargs):
        calls.append((args, kwargs))
        return {"success": True}

    monkeypatch.setattr(manager, "run_task", no_dispatch)
    result = asyncio.run(manager.retry_node(task.workflow_id, task.task_id, "writer", 1))
    assert result["success"] and len(calls) == 1
    saved = manager._load_task(task.workflow_id, task.task_id)
    assert saved.node_states["writer"].child_states["approval"] == approval
    assert not manager._engine._pending_approvals
