"""循环体的并行工作也必须服从 Workflow 的停止边界。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from src.workflow.definition import (
    WorkflowDef,
    WorkflowEdge,
    WorkflowGateway,
    WorkflowNode,
    WorkflowTask,
)
from src.workflow.engine import WorkflowEngine
from src.workflow.nodes import BaseNodePlugin, NodeResult, registry


def test_cancelling_loop_waits_for_parallel_children_and_prevents_late_writes(monkeypatch):
    """路径：循环入口后启动两条并行分支，两者阻塞时取消 Workflow 协程。

    后果：_execute_loop_body 没有取消/回收分支，停止返回后仍产生章节写入。
    产品位置：src/workflow/execution_loop.py::_execute_loop_body 的 parallel 分支。
    不变量：父执行器的取消已返回时，子分支不得继续提交结果。
    """
    writes = []
    branch_owners = []

    class BlockingWriter(BaseNodePlugin):
        node_type = "audit_loop_blocking_writer"

        async def execute(self, ctx):
            if ctx.node_def.id in {"left", "right"}:
                branch_owners.append(asyncio.current_task())
                if len(branch_owners) == 2:
                    all_started.set()
                await permit_write.wait()
                writes.append(ctx.node_def.id)
            return NodeResult(status="success")

    monkeypatch.setitem(registry._plugins, BlockingWriter.node_type, BlockingWriter)
    engine = WorkflowEngine(SimpleNamespace(sessions={}))

    async def no_save(*_args):
        pass

    monkeypatch.setattr(engine, "_save_task_state", no_save)
    monkeypatch.setattr(engine, "_push_wf_task_update", lambda *_args: None)
    definition = WorkflowDef(
        workflow_id="audit-loop-cancel",
        nodes=[
            WorkflowNode(id=node_id, node_type=BlockingWriter.node_type)
            for node_id in ("entry", "left", "right", "done")
        ],
        gateways=[
            WorkflowGateway(id="loop", gateway_type="loop"),
            WorkflowGateway(id="parallel", gateway_type="parallel", converge_gateway_id="join"),
            WorkflowGateway(id="join", gateway_type="converge"),
        ],
        edges=[
            WorkflowEdge(source="__start__", target="loop"),
            WorkflowEdge(source="loop", target="entry", condition={"expression": "for i in range(1)"}),
            WorkflowEdge(source="loop", target="done", condition={"is_default": True}),
            WorkflowEdge(source="entry", target="parallel"),
            WorkflowEdge(source="parallel", target="left"),
            WorkflowEdge(source="parallel", target="right"),
            WorkflowEdge(source="left", target="join"),
            WorkflowEdge(source="right", target="join"),
            WorkflowEdge(source="join", target="loop"),
            WorkflowEdge(source="done", target="__end__"),
        ],
    )
    definition._rebuild_caches()
    task = WorkflowTask(workflow_id=definition.workflow_id, status="running")

    async def scenario():
        nonlocal all_started, permit_write
        all_started, permit_write = asyncio.Event(), asyncio.Event()
        parent = asyncio.create_task(engine._execute_loop_gateway(
            definition, task,
            {"gateway_id": "loop", "loop_body_nodes": ["entry", "left", "right"],
             "continue_target": "entry", "exit_target": "done"},
            set(), None, "main", lambda _state: None, False,
        ))
        try:
            await asyncio.wait_for(all_started.wait(), timeout=1)
            parent.cancel()
            try:
                await parent
            except asyncio.CancelledError:
                pass
            # The stop boundary has returned. Release any incorrectly surviving
            # writers and observe their actual side effects, not private flags.
            permit_write.set()
            await asyncio.gather(*branch_owners, return_exceptions=True)
        finally:
            parent.cancel()
            for owner in branch_owners:
                owner.cancel()
            await asyncio.gather(parent, *branch_owners, return_exceptions=True)

    all_started = permit_write = None
    asyncio.run(scenario())

    assert writes == [], f"Workflow 停止完成后，循环内并行分支仍写入了结果：{writes}"
