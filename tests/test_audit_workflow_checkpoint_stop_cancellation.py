"""A disconnected stop caller must not orphan an in-flight Task checkpoint."""

import asyncio
import threading

from test_workflow_task_recovery import _manager

import src.core.llm_client as llm_client
import src.workflow.task_persistence as persistence
from src.workflow.definition import WorkflowDef, WorkflowNode, WorkflowTask
from src.workflow.nodes import BaseNodePlugin, NodeResult, registry


def test_cancelling_stop_caller_does_not_leave_running_task_without_runner(tmp_path, monkeypatch):
    """初始 running 检查点持有 source lock、尚未 rename 时 stop 取消 runner。

    再取消正在等待 stop 的调用方，第二次取消穿透 shield 收尾；提前写 stopped
    与旧检查点竞争版本，任务留在 running 却没有 runner，用户停止后永远等不到完成。
    位置：engine.py::_save_task_state 的第二次 shield await；
    manager.py::stop_task/_run_task_coroutine。仅临时 JSON 和受控线程，无数据库。
    """
    monkeypatch.setattr(llm_client, "create_llm", lambda **_kwargs: object())
    checkpoint_entered = threading.Event()
    release_checkpoint = threading.Event()
    checkpoint_finished = threading.Event()
    early_terminal_writes = []

    class Writer(BaseNodePlugin):
        node_type = "audit_checkpoint_stop_writer"

        async def execute(self, _ctx):
            return NodeResult(status="success", summary="done")

    monkeypatch.setitem(registry._plugins, Writer.node_type, Writer)
    manager = _manager(tmp_path, monkeypatch)
    monkeypatch.setattr(manager, "_push_task_update", lambda *_args: None)
    monkeypatch.setattr(manager._engine, "_push_wf_task_update", lambda *_args: None)
    definition = WorkflowDef(
        workflow_id="wf-checkpoint-stop-cancel",
        nodes=[WorkflowNode(id="writer", node_type=Writer.node_type)],
    )
    task = WorkflowTask(
        workflow_id=definition.workflow_id,
        task_id="task-checkpoint-stop-cancel",
        status="pending",
        snapshot_definition=definition.to_dict(),
    )
    manager._save_task(task)
    original_replace = persistence._replace_with_retry
    original_checkpoint = manager._engine._do_save_task_state
    original_save = manager._save_task

    def gated_replace(source, target):
        if threading.current_thread() is not threading.main_thread() and not checkpoint_entered.is_set():
            checkpoint_entered.set()
            if not release_checkpoint.wait(timeout=3):
                raise AssertionError("test did not release its checkpoint barrier")
        original_replace(source, target)

    def checkpoint(*args):
        try:
            return original_checkpoint(*args)
        finally:
            checkpoint_finished.set()

    def save(current):
        if current.status == "stopped" and not checkpoint_finished.is_set():
            early_terminal_writes.append(current.status)
            # Keep the failing implementation from blocking the event loop on
            # the source lock. A correct writer never reaches this early path.
            release_checkpoint.set()
        return original_save(current)

    monkeypatch.setattr(persistence, "_replace_with_retry", gated_replace)
    monkeypatch.setattr(manager._engine, "_do_save_task_state", checkpoint)
    monkeypatch.setattr(manager, "_save_task", save)

    async def scenario():
        started = await manager.run_task(task.workflow_id, task.task_id)
        assert started["success"], started
        runner = manager._running_tasks[task.task_id]
        stopper = None
        try:
            assert await asyncio.to_thread(checkpoint_entered.wait, 2)
            stopper = asyncio.create_task(manager.stop_task(task.workflow_id, task.task_id))
            # Scheduler turns deliver the first cancellation into shield's
            # cleanup wait, then emulate a stop requester disconnecting.
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            stopper.cancel()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        finally:
            release_checkpoint.set()
            await asyncio.gather(
                *(entry for entry in (stopper, runner) if entry is not None),
                return_exceptions=True,
            )
            assert await asyncio.to_thread(checkpoint_finished.wait, 2)
            await manager.shutdown_task_recovery()

        persisted = manager._load_task(task.workflow_id, task.task_id)
        assert persisted.status == "stopped", (
            "停止调用方取消后仍须收完检查点并保存停止终态，不能遗留无 runner 的 running；"
            f"实际状态={persisted.status}，runner_done={runner.done()}，"
            f"仍登记运行={task.task_id in manager._running_tasks}，"
            f"检查点完成前写终态={early_terminal_writes}"
        )

    asyncio.run(scenario())
