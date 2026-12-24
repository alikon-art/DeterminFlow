"""循环重置子流程运行状态时，不得丢失此前迭代的模型用量。"""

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
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.subprocess import SubprocessNode
from src.workflow.token_usage import aggregate_token_usage


def test_loop_subprocess_keeps_usage_and_call_ledger_from_all_completed_iterations(monkeypatch):
    """路径：两轮循环各运行一次子流程 Agent，分别消耗 5 和 7 Token。

    第二轮清空父节点 child_states，第一轮用量没有归档/汇总；任务仅报告 7。
    后果：多章节循环的 Core 用量和调用账本漏掉此前已经完成的章节。
    产品位置：src/workflow/execution_loop.py::_reset_node_for_loop_iteration，
    与 src/workflow/token_usage.py::_iter_node_states 的累计契约不一致。
    不变量：Task 的用量必须包含全部已执行迭代，每个真实 call_id 恰好一次。
    """
    calls = []

    class SessionManager:
        def __init__(self):
            self.sessions = {}

        def get_session(self, session_id):
            return self.sessions.get(session_id)

        async def create_sub_session(self, **kwargs):
            session_id = f"audit-loop-child-{len(calls) + 1}"
            total = 5 if not calls else 7
            call = {
                "call_id": f"{session_id}:1", "session_id": session_id,
                "model_id": "audit:model", "provider": "audit", "model": "model",
                "timestamp": "2026-12-04T00:00:00+00:00",
                "prompt_tokens": total - 1, "completion_tokens": 1,
                "total_tokens": total, "call_count": 1,
            }
            calls.append(call)
            usage = {"audit:model": {
                key: call[key] for key in
                ("prompt_tokens", "completion_tokens", "total_tokens", "call_count")
            }}
            self.sessions[session_id] = SimpleNamespace(
                record=[{"type": "assistant", "content": "chapter complete"}],
                get_cumulative_token_usage=lambda: usage,
                get_token_usage_calls=lambda: [call],
            )
            kwargs["on_auto_complete"](session_id, "done", "success", "")
            return {"success": True, "session_id": session_id}

    child = WorkflowDef(
        workflow_id="audit-loop-child",
        nodes=[WorkflowNode(id="writer", node_type="agent", first_message="write")],
    )
    parent = WorkflowDef(
        workflow_id="audit-loop-parent",
        nodes=[
            WorkflowNode(id="subflow", node_type="subprocess", sub_workflow_id=child.workflow_id),
            WorkflowNode(id="done"),
        ],
        gateways=[WorkflowGateway(id="loop", gateway_type="loop")],
        edges=[
            WorkflowEdge(source="__start__", target="loop"),
            WorkflowEdge(source="loop", target="subflow", condition={"expression": "for i in range(2)"}),
            WorkflowEdge(source="subflow", target="loop"),
            WorkflowEdge(source="loop", target="done", condition={"is_default": True}),
            WorkflowEdge(source="done", target="__end__"),
        ],
    )
    parent._rebuild_caches()
    monkeypatch.setattr(SubprocessNode, "_load_child_definition", staticmethod(lambda _workflow_id: child))
    monkeypatch.setattr(SubprocessNode, "_push_child_node_status", staticmethod(lambda *_args: None))
    monkeypatch.setattr(AgentNode, "_push_node_status", staticmethod(lambda *_args: None))
    engine = WorkflowEngine(SessionManager())

    async def no_save(*_args):
        pass

    monkeypatch.setattr(engine, "_save_task_state", no_save)
    monkeypatch.setattr(engine, "_push_wf_task_update", lambda *_args: None)
    task = WorkflowTask(workflow_id=parent.workflow_id, status="running")
    outcome = asyncio.run(engine._execute_loop_gateway(
        parent, task,
        {"gateway_id": "loop", "loop_body_nodes": ["subflow"],
         "continue_target": "subflow", "exit_target": "done"},
        {"done"}, None, "main", lambda _state: None, False,
    ))

    assert outcome == "completed"
    assert len(calls) == 2
    restored = WorkflowTask.from_dict(task.to_dict())
    usage = aggregate_token_usage(
        restored.node_states, {"writer": "audit.writer"},
        pricing_config={"version": "audit", "currency": "USD", "timezone": "UTC",
                        "unit_tokens": 1_000_000, "rules": []},
    )
    assert usage["total"]["total_tokens"] == 12, (
        f"已完成两次调用共 12 Token，Task 聚合却为 {usage['total']['total_tokens']}；"
        f"账本只剩 {[call['call_id'] for call in usage['calls']]}"
    )
    assert usage["total"]["call_count"] == 2
    assert {call["call_id"] for call in usage["calls"]} == {call["call_id"] for call in calls}
