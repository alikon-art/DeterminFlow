"""Plugin startup can stop old Tasks without gaining execution authority."""

import asyncio
import json

import pytest
from test_workflow_executor_protocol import _Delegate, _manager, _PoolDelegate

from src.extension_host.manager import ExtensionManager
from src.workflow.definition import (
    NodeExecutionState,
    WorkflowDef,
    WorkflowNode,
    WorkflowTask,
)
from src.workflow.executor_protocol import ExecutorIdentity


def starting_owner(manager, tmp_path):
    # Exercise the actual ExtensionManager owner marker/state gate.
    extensions = ExtensionManager(
        tmp_path / "host", enabled=[], discover_entry_points=False
    )
    extensions._states["example-plugin"] = {"status": "starting", "error": ""}
    manager._extension_manager = extensions
    marker = manager._resolve_wf_dir("wf-1") / ".extension.json"
    marker.write_text(
        json.dumps({"owner": "example-plugin", "active": True}), encoding="utf-8"
    )
    assert manager.is_workflow_owner_enabled("wf-1") is False


def old_task(
    manager, status="running", epoch="old-epoch", executor="workflow-executor-0"
):
    definition = WorkflowDef(
        workflow_id="wf-1", nodes=[WorkflowNode(id="writer", auto_retry_count=1)]
    )
    task = WorkflowTask(
        workflow_id="wf-1",
        task_id="task-interrupted",
        status=status,
        executor_id=executor,
        executor_epoch=epoch,
        snapshot_definition=definition.to_dict(),
        node_states={
            "writer": NodeExecutionState(
                node_id="writer", status="running", attempt_count=1
            )
        },
    )
    manager._save_task(task)
    return task


@pytest.mark.parametrize(
    "status", ["running", "retry_waiting", "resume_pending", "pre_running", "pending"]
)
def test_starting_plugin_stops_persisted_task_before_cold_recovery(
    tmp_path, monkeypatch, status
):
    manager = _manager(tmp_path, monkeypatch)
    task = old_task(manager, status)
    starting_owner(manager, tmp_path)
    assert (
        manager._execution_delegate is None and manager._local_executor_identity is None
    )
    assert manager._running_tasks == {}

    async def scenario():
        assert (await manager.stop_task(task.workflow_id, task.task_id))["success"]
        persisted = manager._load_task(task.workflow_id, task.task_id)
        if status == "pending":
            assert persisted is None
        else:
            assert persisted.status == "stopped"
            assert persisted.node_states["writer"].attempt_count == 1
            assert persisted.executor_epoch == "old-epoch"
        summary = await manager.recover_workflow_tasks()
        assert summary["resumed"] == summary["scheduled"] == 0
        assert not manager._running_tasks
        assert manager.create_task("wf-1") is None
        assert (await manager.run_task("wf-1", task.task_id))["success"] is False

    asyncio.run(scenario())


def test_starting_owner_stop_still_routes_to_matching_live_executor(
    tmp_path, monkeypatch
):
    manager = _manager(tmp_path, monkeypatch)
    task = old_task(manager)
    delegate = _Delegate(ExecutorIdentity(task.executor_id, task.executor_epoch))
    manager.attach_execution_delegate(_PoolDelegate(delegate))
    starting_owner(manager, tmp_path)
    assert asyncio.run(manager.stop_task("wf-1", task.task_id))["success"]
    assert [call[0] for call in delegate.calls] == ["stop_task"]
    # Only the owning Executor may publish its stop result.
    assert manager._load_task("wf-1", task.task_id).status == "running"


@pytest.mark.parametrize("failure", ["stale", "unavailable"])
def test_starting_owner_does_not_bypass_delegate_epoch_or_availability(
    tmp_path, monkeypatch, failure
):
    manager = _manager(tmp_path, monkeypatch)
    task = old_task(manager)
    delegate = _Delegate(ExecutorIdentity("workflow-executor-0", "new-epoch"))
    manager.attach_execution_delegate(
        _PoolDelegate(delegate) if failure == "stale" else _PoolDelegate()
    )
    starting_owner(manager, tmp_path)
    result = asyncio.run(manager.stop_task("wf-1", task.task_id))
    assert result["error"] == (
        "executor_epoch_stale" if failure == "stale" else "executor_unavailable"
    )
    assert manager._load_task("wf-1", task.task_id).status == "running"
    assert delegate.calls == []


def test_starting_owner_does_not_bypass_local_executor_epoch(tmp_path, monkeypatch):
    manager = _manager(tmp_path, monkeypatch)
    task = old_task(manager)
    manager.set_local_executor_identity(ExecutorIdentity(task.executor_id, "new-epoch"))
    starting_owner(manager, tmp_path)
    result = asyncio.run(manager.stop_task("wf-1", task.task_id))
    assert result["error"] == "executor_epoch_stale"
    assert manager._load_task("wf-1", task.task_id).status == "running"
