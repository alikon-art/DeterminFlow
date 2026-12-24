"""下游校验只修正紧邻 Agent，正式 attempt 和原会话轮次各守自己的预算。"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

import src.config as config
from src.workflow.definition import WorkflowDef, WorkflowEdge, WorkflowNode
from src.workflow.engine import WorkflowEngine
from src.workflow.failure_policy import activate_scheduled_retry
from src.workflow.nodes import BaseNodePlugin, NodeResult, registry
from src.workflow.runtime_models import NodeExecutionState, WorkflowTask


class RepairSessions:
    """可控会话替身，真实 AgentNode 负责所有回调、门禁和文件发布。"""
    def __init__(self, responses, *, workspace):
        self.responses = iter(responses)
        self.workspace = workspace
        self.sessions = {}
        self._sub_tasks = {}
        self.sent = []
        self.started = asyncio.Event()
        self.late_callbacks = []

    def get_session(self, sid):
        return self.sessions.get(sid)

    def _make_event_callback(self, _sid):
        return None

    async def create_sub_session(self, **kwargs):
        manager = self
        sid = f"session-{len(self.sessions) + 1}"

        class Session:
            session_id = sid
            invocation_active = False
            session_checkpoint = None
            moderation_recovery = None
            status = "completed"

            def __init__(self):
                self.record = [{"type": "assistant", "content": next(manager.responses)}]
                self._on_node_complete = kwargs["on_node_complete"]
                self._on_auto_complete = kwargs["on_auto_complete"]

            def get_last_assistant_message(self):
                return self.record[-1]["content"]

            def current_input_not_received_error(self):
                return None

            def get_cumulative_token_usage(self):
                return None

            async def async_save(self):
                pass

            async def send_message(self, content, **fields):
                # 被拒绝的变量/文件必须在追加反馈之前撤回。
                assert not (manager.workspace / "draft.txt").exists()
                manager.sent.append((sid, fields["checkpoint_recipient"], content))
                manager.late_callbacks.append(self._on_auto_complete)
                manager.started.set()
                response = next(manager.responses)
                if response == "cancel":
                    await asyncio.Event().wait()
                if isinstance(response, Exception):
                    # 工具先报成功，随后的 graph 异常仍必须覆盖成功。
                    self._on_node_complete(sid, "premature success", "success", "")
                    raise response
                self.record.append({"type": "assistant", "content": response})
                self.status = "completed"

        session = Session()
        self.sessions[sid] = session
        asyncio.get_running_loop().call_soon(
            kwargs["on_auto_complete"], sid, "initial", "success", "",
        )
        return {"success": True, "session_id": sid}


@pytest.fixture
def repair_case(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    checks = []

    class Validator(BaseNodePlugin):
        async def execute(self, ctx):
            value = ctx.parameter_values.get("draft", "")
            checks.append(value)
            if value == "valid":
                return NodeResult(status="completed")
            request = ctx.on_reject_upstream("validator-session", "必须为 valid", "writer")
            await ctx.checkpoint()
            return NodeResult(status="completed" if request["success"] else "failed", error=request.get("message", ""))

    monkeypatch.setitem(registry._plugins, "repair_validator", Validator)
    writer = WorkflowNode(id="writer", first_message="write", auto_flow=True,
                          output_variable="draft", save_output_to_file=True, output_file_path="draft.txt")
    validator = WorkflowNode(id="validator", node_type="repair_validator")
    definition = WorkflowDef(workflow_id="wf-repair", nodes=[writer, validator], edges=[
        WorkflowEdge(source="writer", target="validator"),
    ])
    task = WorkflowTask(workflow_id=definition.workflow_id, status="running")
    snapshots = []

    def build(responses):
        sessions = RepairSessions(responses, workspace=tmp_path)
        engine = WorkflowEngine(sessions)

        async def save(_wid, task):
            snapshots.append(deepcopy(task.node_states))
        engine._save_task_state = save
        engine._push_wf_task_update = lambda *_args: None

        async def run():
            return await engine._execute_plan_segment(
                definition=definition, task=task,
                execution_plan=[{"type": "node", "node_id": node.id} for node in definition.nodes],
                disabled_ids=set(), shared_ws=tmp_path, parent_id="main",
                on_node_started=lambda _state: None, needs_approval=False,
            )
        return sessions, run

    return SimpleNamespace(writer=writer, definition=definition, task=task, build=build,
                           checks=checks, snapshots=snapshots, workspace=tmp_path)


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_configured_repair_budget_controls_same_session_and_attempt(repair_case, budget):
    case = repair_case
    case.writer.output_repair_max_count = budget
    sessions, run = case.build(["invalid"] * budget + ["valid"] if budget else ["invalid"])
    outcome = asyncio.run(run())
    writer = case.task.node_states["writer"]
    assert outcome == ("completed" if budget else "failed")
    assert writer.attempt_count == 1
    assert writer.automatic_retry_count == 0
    assert writer.output_repair_count == budget
    assert list(sessions.sessions) == ["session-1"]
    assert len(sessions.sent) == budget
    assert [recipient["output_repair_count"] for _, recipient, _ in sessions.sent] == list(range(1, budget + 1))
    if budget:
        assert case.task.parameter_values["draft"] == "valid"
        assert (case.workspace / "draft.txt").read_text() == "valid"
        assert writer.output_repair_history[-1]["resolution"] == "passed"
        assert all(snapshot["writer"].status != "failed" for snapshot in case.snapshots)
        assert any(snapshot["writer"].status == "running" and snapshot["writer"].outputs.get("draft") == "invalid"
                   for snapshot in case.snapshots)
        assert case.checks == ["invalid"] * budget + ["valid"]
    else:
        assert "draft" not in case.task.parameter_values
        assert not (case.workspace / "draft.txt").exists()


def test_exhausted_repair_budget_uses_new_session_and_resets_per_attempt(repair_case):
    case = repair_case
    case.writer.auto_retry_count = 1
    sessions, run = case.build(["invalid"] * 4)

    async def scenario():
        assert await run() == "retry_waiting"
        first = case.task.node_states["writer"]
        assert first.output_repair_count == 1 and first.attempt_count == 1
        assert first.attempt_history[-1]["status"] == "failed"
        case.task.node_states["writer"] = activate_scheduled_retry(first)
        assert await run() == "failed"
    asyncio.run(scenario())
    writer = case.task.node_states["writer"]
    assert writer.attempt_count == 2 and writer.automatic_retry_count == 1
    assert writer.output_repair_count == 1
    assert [sid for sid, _, _ in sessions.sent] == ["session-1", "session-2"]
    assert [item["attempt_number"] for item in writer.output_repair_history] == [1, 2]
    assert [item["status"] for item in writer.attempt_history] == ["failed", "failed"]
    assert len(case.checks) == 4
    assert "draft" not in case.task.parameter_values
    assert not (case.workspace / "draft.txt").exists()


@pytest.mark.parametrize("initial,expected_repairs", [('{}', 1), ('{', 0)])
def test_core_invalid_json_fails_without_spending_remaining_repair_budget(repair_case, initial, expected_repairs):
    case = repair_case
    case.writer.output_repair_max_count = 2
    case.writer.output_file_path = "draft.json"
    case.writer.node_params = {"json_repair_policy": "validate_only"}
    sessions, run = case.build([initial, "{"])
    assert asyncio.run(run()) == "failed"
    writer = case.task.node_states["writer"]
    assert "[invalid_json]" in writer.error
    assert writer.output_repair_count == expected_repairs
    assert len(sessions.sent) == expected_repairs
    assert writer.attempt_count == 1 and writer.outputs == {}
    assert "draft" not in case.task.parameter_values
    assert not (case.workspace / "draft.json").exists()


def test_repair_exception_cannot_replay_old_or_premature_success(repair_case):
    case = repair_case
    sessions, run = case.build(["invalid", RuntimeError("repair failed")])
    assert asyncio.run(run()) == "failed"
    writer = case.task.node_states["writer"]
    assert writer.status == "failed" and writer.outputs == {}
    assert "repair failed" in writer.error
    assert case.checks == ["invalid"]
    for callback in sessions.late_callbacks:
        callback("session-1", "late success", "success", "")
    assert writer.status == "failed" and "draft" not in case.task.parameter_values


def test_cancelling_repair_stops_before_validator_and_closes_callbacks(repair_case):
    case = repair_case
    sessions, run = case.build(["invalid", "cancel"])

    async def scenario():
        runner = asyncio.create_task(run())
        await sessions.started.wait()
        runner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await runner
        assert not sessions._sub_tasks
        for callback in sessions.late_callbacks:
            callback("session-1", "late success", "success", "")
    asyncio.run(scenario())
    assert case.checks == ["invalid"]
    assert "draft" not in case.task.parameter_values
    assert not (case.workspace / "draft.txt").exists()
    assert case.task.node_states["validator"].status == "pending"


@pytest.mark.parametrize("nodes,target", [(["validator"], "writer"), (["writer", "near", "validator"], "writer")])
def test_reject_never_chooses_first_node_remote_target_or_other_branch(monkeypatch, nodes, target):
    requests = []

    class Rejector(BaseNodePlugin):
        async def execute(self, ctx):
            requests.append(ctx.on_reject_upstream("sid", "invalid", target))
            return NodeResult(status="failed", error=requests[-1]["message"])
    monkeypatch.setitem(registry._plugins, "rejector", Rejector)
    definition = WorkflowDef(workflow_id="wf-boundary", nodes=[
        WorkflowNode(id=nid, node_type="rejector" if nid == "validator" else "agent")
        for nid in {"writer", "near", "validator"}
    ], edges=[WorkflowEdge(source="writer", target="validator")])
    task = WorkflowTask(workflow_id=definition.workflow_id, node_states={
        nid: NodeExecutionState(node_id=nid, status="completed") for nid in ("writer", "near")
    })
    before = deepcopy(task.node_states)
    engine = WorkflowEngine(SimpleNamespace(sessions={}))
    async def save(*_args):
        pass
    engine._save_task_state = save
    engine._push_wf_task_update = lambda *_args: None
    assert asyncio.run(engine._execute_node_sequence(
        definition, task, nodes, set(), None, "main", lambda _state: None, False,
    )) == "failed"
    assert requests[0]["success"] is False
    assert task.node_states["writer"] == before["writer"]
    assert task.node_states["near"] == before["near"]
