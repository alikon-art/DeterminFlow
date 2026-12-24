"""恢复同一循环迭代时必须继续已经选定的条件分支。"""

from __future__ import annotations

import asyncio
from collections import Counter
from types import SimpleNamespace

from src.workflow.definition import (
    WorkflowDef,
    WorkflowEdge,
    WorkflowGateway,
    WorkflowNode,
    WorkflowTask,
)
from src.workflow.engine import WorkflowEngine
from src.workflow.failure_policy import activate_scheduled_retry
from src.workflow.nodes import BaseNodePlugin, NodeResult, registry


def test_retrying_loop_iteration_preserves_branch_selected_before_failure(monkeypatch):
    """路径：循环选 preferred，分支写入新 route，校验节点失败等待重试。

    恢复时 _execute_loop_body 用分支输出重算选择，改走 fallback，漏跑待重试校验。
    后果：同一迭代执行两条互斥分支，任务显示完成但原分支校验从未完成。
    产品位置：src/workflow/execution_loop.py::_execute_loop_body 的 condition 分支。
    不变量：同一迭代恢复须保留选择，成功前缀不重跑，失败校验必须继续完成。
    """
    calls = Counter()
    branch_writes = []

    class BranchWriter(BaseNodePlugin):
        node_type = "audit_loop_branch_writer"

        async def execute(self, ctx):
            node_id = ctx.node_def.id
            calls[node_id] += 1
            if node_id == "preferred":
                branch_writes.append(node_id)
                return NodeResult(status="success", outputs={"route": "fallback"})
            if node_id == "fallback":
                branch_writes.append(node_id)
            if node_id == "validate" and calls[node_id] == 1:
                return NodeResult(status="failed", error="temporary validation outage")
            return NodeResult(status="success")

    monkeypatch.setitem(registry._plugins, BranchWriter.node_type, BranchWriter)
    engine = WorkflowEngine(SimpleNamespace(sessions={}))

    async def no_save(*_args):
        pass

    monkeypatch.setattr(engine, "_save_task_state", no_save)
    monkeypatch.setattr(engine, "_push_wf_task_update", lambda *_args: None)
    body_ids = ["entry", "preferred", "validate", "fallback", "join"]
    definition = WorkflowDef(
        workflow_id="audit-loop-branch-recovery",
        nodes=[
            WorkflowNode(id=node_id, node_type=BranchWriter.node_type,
                         auto_retry_count=1 if node_id == "validate" else 0)
            for node_id in [*body_ids, "done"]
        ],
        gateways=[
            WorkflowGateway(id="loop", gateway_type="loop"),
            WorkflowGateway(id="choice", gateway_type="condition"),
        ],
        edges=[
            WorkflowEdge(source="__start__", target="loop"),
            WorkflowEdge(source="loop", target="entry", condition={"expression": "for i in range(1)"}),
            WorkflowEdge(source="loop", target="done", condition={"is_default": True}),
            WorkflowEdge(source="entry", target="choice"),
            WorkflowEdge(source="choice", target="preferred", condition={"expression": "{{route}} == preferred"}),
            WorkflowEdge(source="choice", target="fallback", condition={"is_default": True}),
            WorkflowEdge(source="preferred", target="validate"),
            WorkflowEdge(source="validate", target="join"),
            WorkflowEdge(source="fallback", target="join"),
            WorkflowEdge(source="join", target="loop"),
            WorkflowEdge(source="done", target="__end__"),
        ],
    )
    definition._rebuild_caches()
    task = WorkflowTask(
        workflow_id=definition.workflow_id, status="running",
        parameter_values={"route": "preferred"},
        snapshot_definition=definition.to_dict(),
    )
    step = {"gateway_id": "loop", "loop_body_nodes": body_ids,
            "continue_target": "entry", "exit_target": "done"}

    async def run_iteration():
        return await engine._execute_loop_gateway(
            definition, task, step, set(), None, "main", lambda _state: None, False,
        )

    assert asyncio.run(run_iteration()) == "retry_waiting"
    assert branch_writes == ["preferred"]
    # Round-trip the real checkpoint schema before the retry activation, as on
    # a timer/restart resume. This also proves no choice was persisted for it.
    task = WorkflowTask.from_dict(task.to_dict())
    task.node_states["validate"] = activate_scheduled_retry(task.node_states["validate"])

    assert asyncio.run(run_iteration()) == "completed"
    assert branch_writes == ["preferred"], (
        f"同一迭代恢复后执行了第二条互斥分支：{branch_writes}；"
        f"原校验节点状态={task.node_states['validate'].status}"
    )
    assert task.node_states["validate"].status == "completed"
    assert calls["validate"] == 2
    assert calls["preferred"] == 1
