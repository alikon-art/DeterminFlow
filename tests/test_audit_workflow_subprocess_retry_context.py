"""子流程内的 Agent 也须保留显式启用的失败候选修复上下文。"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from src.workflow.definition import WorkflowDef, WorkflowNode, WorkflowTask
from src.workflow.engine import WorkflowEngine
from src.workflow.failure_policy import activate_scheduled_retry
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.subprocess import SubprocessNode


def test_subprocess_agent_retry_carries_rejected_candidate_and_validation_feedback(monkeypatch):
    """路径：子 Agent 开启 retry_with_output，首次 JSON 正文不足，父节点自动重试。

    AgentNode 返回候选和反馈，但 SubprocessNode 未把它们写入 child_state；
    新会话只收到原任务，无法保留原候选中的正确内容或按反馈定向修复。
    产品位置：src/workflow/nodes/subprocess.py::_execute_child_plan 的 NodeResult 回写。
    不变量：子流程重试与顶层一样，须把上次失败候选及校验反馈送入下一 attempt。
    """
    messages = []
    candidate = json.dumps({"title": "必须保留的章节标题", "body": "短"}, ensure_ascii=False)

    class SessionManager:
        def __init__(self):
            self.sessions = {}

        def get_session(self, session_id):
            return self.sessions.get(session_id)

        async def create_sub_session(self, **kwargs):
            messages.append(kwargs["task_description"])
            session_id = f"audit-child-{len(messages)}"
            output = candidate if len(messages) == 1 else '{"title":"必须保留的章节标题","body":"合格的完整正文内容"}'
            self.sessions[session_id] = SimpleNamespace(
                record=[{"type": "assistant", "content": output}],
                get_cumulative_token_usage=lambda: None,
            )
            kwargs["on_auto_complete"](session_id, "done", "success", "")
            return {"success": True, "session_id": session_id}

    child = WorkflowDef(
        workflow_id="audit-validation-child",
        nodes=[WorkflowNode(
            id="writer", node_type="agent", first_message="写出章节 JSON",
            json_output_field="body", json_output_field_min_chars=5,
            output_variable="draft", node_params={"retry_with_output": True},
        )],
    )
    parent = WorkflowDef(
        workflow_id="audit-validation-parent",
        nodes=[WorkflowNode(
            id="subflow", node_type="subprocess", sub_workflow_id=child.workflow_id,
            auto_retry_count=1,
        )],
    )
    monkeypatch.setattr(SubprocessNode, "_load_child_definition", staticmethod(lambda _workflow_id: child))
    monkeypatch.setattr(SubprocessNode, "_push_child_node_status", staticmethod(lambda *_args: None))
    monkeypatch.setattr(AgentNode, "_push_node_status", staticmethod(lambda *_args: None))
    engine = WorkflowEngine(SessionManager())

    async def no_save(*_args):
        pass

    monkeypatch.setattr(engine, "_save_task_state", no_save)
    monkeypatch.setattr(engine, "_push_wf_task_update", lambda *_args: None)
    task = WorkflowTask(
        workflow_id=parent.workflow_id, status="running", snapshot_definition=parent.to_dict(),
    )

    async def run_subflow():
        return await engine._execute_node_sequence(
            parent, task, ["subflow"], set(), None, "main", lambda _state: None, False,
        )

    assert asyncio.run(run_subflow()) == "retry_waiting"
    task = WorkflowTask.from_dict(task.to_dict())
    task.node_states["subflow"] = activate_scheduled_retry(task.node_states["subflow"])
    assert asyncio.run(run_subflow()) == "completed"
    assert len(messages) == 2
    assert "必须保留的章节标题" in messages[1], (
        "retry_with_output 已开启，子 Agent 的第二次请求必须带回失败候选；"
        f"实际请求：{messages[1]!r}"
    )
    assert "json_field_too_short" in messages[1]
