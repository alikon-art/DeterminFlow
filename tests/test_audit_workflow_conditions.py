"""合法边界数值不得让条件网关静默进入错误分支。"""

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


def test_negative_numeric_value_in_compound_condition_routes_to_matching_branch(monkeypatch):
    """路径：变量 delta=-1，条件 delta<0 AND enabled==true，数学上为真。

    复合表达式词法器把负号拆成独立字符串，解析报错被网关捕获后选择默认分支。
    后果：本应进入修订的章节进入发布路径，Task 仍正常完成，无显式错误。
    产品位置：src/workflow/condition_parser.py::_TOKEN_RE/_lex，
    经 src/workflow/execution_flow.py::_evaluate_condition_gateway 调用。
    不变量：加上恒真的 AND 子句不得改变负数比较的分支结果。
    """
    executed = []

    class RouteProbe(BaseNodePlugin):
        node_type = "audit_condition_route"

        async def execute(self, ctx):
            executed.append(ctx.node_def.id)
            return NodeResult(status="success")

    monkeypatch.setitem(registry._plugins, RouteProbe.node_type, RouteProbe)
    engine = WorkflowEngine(SimpleNamespace(sessions={}))

    async def no_save(*_args):
        pass

    monkeypatch.setattr(engine, "_save_task_state", no_save)
    monkeypatch.setattr(engine, "_push_wf_task_update", lambda *_args: None)
    definition = WorkflowDef(
        workflow_id="audit-compound-negative",
        nodes=[WorkflowNode(id=node_id, node_type=RouteProbe.node_type)
               for node_id in ("revise", "publish")],
        gateways=[WorkflowGateway(id="choice", gateway_type="condition")],
        edges=[
            WorkflowEdge(source="__start__", target="choice"),
            WorkflowEdge(source="choice", target="revise",
                         condition={"expression": "{{delta}} < 0 AND {{enabled}} == true"}),
            WorkflowEdge(source="choice", target="publish", condition={"is_default": True}),
            WorkflowEdge(source="revise", target="__end__"),
            WorkflowEdge(source="publish", target="__end__"),
        ],
    )
    definition._rebuild_caches()
    task = WorkflowTask(
        workflow_id=definition.workflow_id, status="running",
        parameter_values={"delta": "-1", "enabled": "true"},
    )

    outcome = asyncio.run(engine._execute_plan_segment(
        definition=definition, task=task, execution_plan=definition.get_execution_plan(),
        disabled_ids=set(), shared_ws=None, parent_id="main",
        on_node_started=lambda _state: None, needs_approval=False,
    ))

    assert outcome == "completed"
    assert executed == ["revise"], (
        f"-1 < 0 AND true == true 应进入修订分支，实际执行了 {executed}"
    )
    assert task.node_states["publish"].status == "skipped"
