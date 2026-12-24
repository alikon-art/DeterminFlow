"""Replaying crash handoff must not interrupt work already resumed in that epoch."""

import asyncio

from test_workflow_task_recovery import _manager

import src.core.llm_client as llm_client
from src.workflow.definition import NodeExecutionState, WorkflowDef, WorkflowNode, WorkflowTask
from src.workflow.executor_protocol import ExecutorIdentity
from src.workflow.executor_server import WorkflowExecutorServer
from src.workflow.failure_policy import RECOVERY_REISSUE_TRIGGER
from src.workflow.nodes import BaseNodePlugin, NodeResult, registry


def test_replayed_recover_owned_tasks_preserves_live_runner_in_same_epoch(tmp_path, monkeypatch):
    """崩溃交接先恢复 Task，回复丢失后原世代重发 recover_owned_tasks。

    第二次扫描把已在本成员运行的节点当成上次崩溃节点收尾，用户任务被误判失败。
    位置：task_recovery.py::recover_workflow_tasks/_recover_task，
    executor_supervisor.py::_monitor 的交接重试；RPC 直调，不启动服务。
    """
    monkeypatch.setattr(llm_client, "create_llm", lambda **_kwargs: object())

    async def scenario():
        entered = asyncio.Event()
        release = asyncio.Event()

        class HeldWriter(BaseNodePlugin):
            node_type = "audit_recovery_writer"

            async def execute(self, _ctx):
                entered.set()
                await release.wait()
                return NodeResult(status="success", outputs={"chapter": "正文"})

        monkeypatch.setitem(registry._plugins, HeldWriter.node_type, HeldWriter)
        manager = _manager(tmp_path, monkeypatch)
        monkeypatch.setattr(manager, "_push_task_update", lambda *_args: None)
        monkeypatch.setattr(manager._engine, "_push_wf_task_update", lambda *_args: None)
        identity = ExecutorIdentity("workflow-executor-0", "restarted-epoch")
        manager.set_local_executor_identity(identity)
        definition = WorkflowDef(
            workflow_id="wf-recovery-replay",
            nodes=[WorkflowNode(id="writer", node_type=HeldWriter.node_type)],
        )
        task = WorkflowTask(
            workflow_id=definition.workflow_id,
            task_id="task-recovery-replay",
            status="resume_pending",
            executor_id=identity.executor_id,
            executor_epoch=identity.epoch,
            snapshot_definition=definition.to_dict(),
            node_states={"writer": NodeExecutionState(
                node_id="writer", status="pending",
                next_attempt_trigger=RECOVERY_REISSUE_TRIGGER,
            )},
        )
        manager._save_task(task)
        server = WorkflowExecutorServer(tmp_path / "unused.sock", identity, manager)
        first = await server._dispatch("recover_owned_tasks", {})
        assert first["resumed"] == 1, first
        runner = manager._running_tasks[task.task_id]
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            before = manager._load_task(task.workflow_id, task.task_id)
            assert before.status == "running"
            assert before.node_states["writer"].status == "running"
            replay = await server._dispatch("recover_owned_tasks", {})
            after = manager._load_task(task.workflow_id, task.task_id)
        finally:
            release.set()
            await asyncio.gather(runner, return_exceptions=True)
            await manager.shutdown_task_recovery()

        assert after.status == "running" and after.node_states["writer"].status == "running", (
            "同一世代恢复请求重放不得终止本成员已有的活动 runner；"
            f"Task={after.status}，node={after.node_states['writer'].status}，"
            f"replay={replay}，错误={after.node_states['writer'].error}"
        )

    asyncio.run(scenario())
