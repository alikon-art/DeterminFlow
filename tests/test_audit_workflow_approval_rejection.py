"""A human rejection must use the upstream Agent's original-session correction."""

import asyncio
from types import SimpleNamespace

import pytest

from src.web.event_bus import event_bus
from src.workflow.definition import WorkflowDef, WorkflowEdge, WorkflowNode, WorkflowTask
from src.workflow.engine import WorkflowEngine
from src.workflow.nodes import BaseNodePlugin, NodeResult, registry


def _run_review(monkeypatch, *, decisions, entry):
    """串行 writer→approval；按 decisions 依次审批，返回结果与上游收到的修正反馈。"""
    received = []

    class Writer(BaseNodePlugin):
        node_type = "agent"

        async def execute(self, _ctx, repair_feedback=None):
            if repair_feedback is not None:
                received.append(repair_feedback)
            return NodeResult(
                status="success", session_id="writer-session", summary="待审核章节",
            )

    async def no_save(*_args):
        return None

    # 替换 Agent 插件：只模拟“在原会话按反馈重交”，不调用模型。
    monkeypatch.setitem(registry._plugins, "agent", Writer)
    sessions = SimpleNamespace(
        sessions={"writer-session": SimpleNamespace()},
        main_session_id="",
        _make_event_callback=lambda _sid: None,
    )
    engine = WorkflowEngine(sessions)
    monkeypatch.setattr(engine, "_save_task_state", no_save)
    monkeypatch.setattr(engine, "_push_wf_task_update", lambda *_args: None)
    approvals = []
    definition = WorkflowDef(
        workflow_id="wf-human-rejection",
        nodes=[
            WorkflowNode(id="writer", node_type="agent"),
            WorkflowNode(id="review", node_type="approval", label="章节审核"),
        ],
        edges=[WorkflowEdge(source="writer", target="review")],
    )
    task = WorkflowTask(workflow_id=definition.workflow_id, task_id="task-human-rejection")

    async def emit_event(event):
        if event.get("type") == "wf_approval_required":
            approved = decisions[len(approvals)]
            approvals.append(approved)
            response = engine.resolve_approval(
                definition.workflow_id, task.task_id, "review",
                approved=approved, feedback="" if approved else "请补齐章节结尾",
            )
            assert response["success"], response

    monkeypatch.setattr(event_bus, "emit_event", emit_event)
    common = dict(
        definition=definition, task=task, disabled_ids=set(), shared_ws=None,
        parent_id="main", on_node_started=lambda _state: None, needs_approval=False,
    )

    async def scenario():
        if entry == "root_plan":
            run = engine._execute_plan_segment(
                execution_plan=definition.get_execution_plan(), **common,
            )
        else:
            run = engine._execute_node_sequence(node_ids=["writer", "review"], **common)
        return await asyncio.wait_for(run, timeout=1)

    outcome = asyncio.run(scenario())
    return outcome, approvals, received, task


# root_plan：根计划逐个节点调度，审批是本次序列的第一个节点，上游来自前一步。
# in_sequence：并行分支或循环体内，上游与审批在同一序列。
@pytest.mark.parametrize("entry", ["root_plan", "in_sequence"])
def test_first_human_rejection_revises_upstream_instead_of_exhausting_limit(monkeypatch, entry):
    """第一次驳回、下一次批准：上游在原会话按审批意见修正，任务完成。

    原实现把驳回塞进上游会话后回头重跑上游，会被“未收尾 running 节点”守卫判失败；
    根计划中审批位于序列首位时更是直接报达到上限。
    """
    outcome, approvals, repair_feedback, task = _run_review(
        monkeypatch, decisions=[False, True], entry=entry,
    )

    assert outcome == "completed", (
        "首次人工驳回应允许上游按反馈修订并再次审核；"
        f"实际 outcome={outcome}，审核次数={len(approvals)}，"
        f"错误={task.node_states['review'].error}"
    )
    assert approvals == [False, True]
    assert len(repair_feedback) == 1 and "请补齐章节结尾" in repair_feedback[0]
    assert task.node_states["writer"].output_repair_history[-1]["resolution"] == "passed"


def test_third_human_rejection_fails_at_the_limit(monkeypatch):
    """前两次驳回各修正一次，第三次驳回达到上限，任务失败。"""
    outcome, approvals, repair_feedback, task = _run_review(
        monkeypatch, decisions=[False, False, False], entry="root_plan",
    )

    assert outcome == "failed"
    assert approvals == [False, False, False]
    assert len(repair_feedback) == 2
    assert task.node_states["review"].error == "审批驳回已达到上限: 请补齐章节结尾"
