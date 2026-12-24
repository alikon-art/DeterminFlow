"""Task success must survive cancellation of auxiliary finalization."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import src.config as config
import src.core.llm_client as llm_client
import src.workflow.manager as manager_module
from src.core.workspace_manager import WorkspaceManager
from src.workflow.definition import WorkflowDef, WorkflowNode, WorkflowTask
from src.workflow.manager import WorkflowManager
from src.workflow.nodes import BaseNodePlugin, NodeResult, registry


def test_stop_during_main_finalization_preserves_successful_task_result(
    tmp_path, monkeypatch,
):
    """所有节点成功后在 Main.async_save 阻塞，再调用 stop_task。

    用户已生成的成功结果不得因辅助会话收尾被取消而改为 stopped。
    位置：engine.py::_execute_task_with_budget/_finalize_workflow_main；
    manager.py::_run_task_coroutine 的 CancelledError 分支。
    """
    monkeypatch.setattr(config, "WORKFLOWS_DIR", tmp_path / "workflows")
    monkeypatch.setattr(manager_module, "WORKFLOWS_DIR", tmp_path / "workflows")
    monkeypatch.setattr(manager_module, "DATA_DIR", tmp_path)
    monkeypatch.setattr(llm_client, "create_llm", lambda **_kwargs: object())

    async def scenario():
        finalizing = asyncio.Event()
        release_finalizer = asyncio.Event()

        class MainSession:
            session_id = "workflow-main-audit"
            status = "running"

            async def async_save(self):
                finalizing.set()
                await release_finalizer.wait()

        class Sessions:
            sessions = {}

            async def init_workflow_main(self, **_kwargs):
                return MainSession()

        class Writer(BaseNodePlugin):
            node_type = "audit_success_writer"

            async def execute(self, _ctx):
                return NodeResult(
                    status="success", summary="章节已完成", outputs={"chapter": "完整正文"},
                )

        monkeypatch.setitem(registry._plugins, Writer.node_type, Writer)
        manager = WorkflowManager(Sessions())
        manager._ws_manager = WorkspaceManager(base_dir=str(tmp_path / "workspaces"))
        manager._engine.set_workspace_manager(manager._ws_manager)
        monkeypatch.setattr(manager, "_push_task_update", lambda *_args: None)
        monkeypatch.setattr(manager._engine, "_push_wf_task_update", lambda *_args: None)
        definition = WorkflowDef(
            workflow_id="wf-success-stop",
            nodes=[WorkflowNode(id="writer", node_type=Writer.node_type)],
        )
        task = WorkflowTask(
            workflow_id=definition.workflow_id,
            task_id="task-success-stop",
            status="pending",
            snapshot_definition=definition.to_dict(),
        )
        manager._save_task(task)
        started = await manager.run_task(task.workflow_id, task.task_id)
        assert started["success"], started
        runner = manager._running_tasks[task.task_id]
        try:
            await asyncio.wait_for(finalizing.wait(), timeout=2)
            before_stop = manager._load_task(task.workflow_id, task.task_id)
            assert before_stop.node_states["writer"].status == "completed"
            assert before_stop.node_states["writer"].outputs == {"chapter": "完整正文"}
            stopped = await manager.stop_task(task.workflow_id, task.task_id)
            assert stopped["success"], stopped
        finally:
            release_finalizer.set()
            if not runner.done():
                runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
            await manager.shutdown_task_recovery()

        persisted = manager._load_task(task.workflow_id, task.task_id)
        assert persisted.status == "completed", (
            "节点已全部成功，停止辅助 Main 收尾不得把成功任务改为停止；"
            f"实际状态={persisted.status}，节点状态={persisted.node_states['writer'].status}"
        )

    asyncio.run(scenario())
