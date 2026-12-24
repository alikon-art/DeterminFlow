"""Structured node failures use synthetic sessions; no models or stores are opened."""
from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace

import httpx
from langgraph.errors import GraphRecursionError
from openai import APIStatusError, BadRequestError
import pytest

from src.agent.session_errors import normalize_workflow_error_info, workflow_agent_failure_info
from src.core.model_output_integrity import ModelOutputIntegrityError
from src.core.task_execution_budget import TaskExecutionBudgetExhaustedError
from src.workflow.checkpoint_results import notify_auto_completion
from src.workflow.definition import WorkflowDef, WorkflowNode
from src.workflow.engine import WorkflowEngine
from src.workflow.failure_policy import (
    AUTO_RETRY_TRIGGER, RECOVERY_REISSUE_TRIGGER, begin_node_attempt,
    can_auto_retry, prepare_node_retry, record_attempt,
)
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes import BaseNodePlugin, registry
from src.workflow.nodes.base import NodeContext, NodeResult
from src.workflow.runtime_models import NodeExecutionState, WorkflowTask


# Input, prompt, output exhaustion and reservation, total and call limits,
# invalid count, multiple candidates, internal retries and multi-prompt
# generation expose stable classifications.
@pytest.mark.parametrize(("message", "reason"), [
    ("本调用保守输入 42 超过单次输入上限 40", "input_limit"),
    ("本调用保守输入 42 超过剩余 prompt 40", "prompt_limit"),
    ("剩余输出 Token 不足，无法再发起模型调用", "output_limit"),
    ("本调用输出预留 42 超过剩余 completion 40", "output_limit"),
    ("本调用预留 42 超过剩余 total 40", "total_limit"),
    ("已用调用 4 达到上限 4", "calls_limit"),
    ("预算任务的 n 必须为正整数", "unsupported_invocation"),
    ("预算任务不支持 n=2 的多候选补全；单次输出上限按每个候选生效，无法覆盖全部候选", "unsupported_invocation"),
    ("模型客户端包含不可计量的内部重试，请在任务预算上下文中创建客户端", "unsupported_invocation"),
    ("预算任务只允许一次 agenerate 一个 prompt", "unsupported_invocation"),
])
def test_budget_errors_preserve_only_the_stable_reason(message, reason):
    error = TaskExecutionBudgetExhaustedError(message)
    expected = {"code": "task_execution_budget_exhausted", "reason": reason}

    assert workflow_agent_failure_info(exception=error) == expected
    assert workflow_agent_failure_info(error=str(error)) == expected


@pytest.mark.parametrize("code", [
    "model_output_empty", "model_output_truncated", "model_output_abnormal",
    "model_output_invalid_tool_call",
])
def test_model_integrity_exception_and_legacy_public_message_keep_the_code(code):
    error = ModelOutputIntegrityError(code)

    assert workflow_agent_failure_info(exception=error) == {"code": code}
    assert workflow_agent_failure_info(error=str(error)) == {"code": code}


@pytest.mark.parametrize(("status", "body_code", "expected"), [
    (400, "insufficient_user_quota", "provider_quota_exhausted"),
    (400, "invalid_request_error", "provider_bad_request"),
    (401, "invalid_api_key", "provider_auth_failed"),
    (403, "permission_denied", "provider_permission_denied"),
    (429, "rate_limit_exceeded", "rate_limited"),
    (503, "service_unavailable", "service_unavailable"),
])
def test_provider_errors_use_public_classifier_codes_without_the_body(status, body_code, expected):
    error = APIStatusError(
        "private upstream request and credentials",
        response=httpx.Response(status, request=httpx.Request("POST", "https://synthetic.invalid")),
        body={"error": {"code": body_code, "message": "private body"}},
    )
    info = workflow_agent_failure_info(exception=error)

    assert info["code"] == expected
    assert set(info) <= {"code", "provider_error_code"}
    if expected.startswith("provider_"):
        assert info["provider_error_code"] == expected
    assert "private" not in json.dumps(info)


@pytest.mark.parametrize(("error", "expected"), [
    (TimeoutError("private timeout diagnostics"), {"code": "timeout"}),
    (GraphRecursionError("private graph state"), {"code": "workflow_interrupted"}),
    (ValueError("动态上下文与当前消息超过模型上下文窗口"), {"code": "context_limit_exceeded"}),
    (ValueError("quoted 动态上下文与当前消息超过模型上下文窗口"), {}),
    (RuntimeError("insufficient quota, timeout, 401, provider_bad_request"), {}),
    (RuntimeError("body: {'error': {'code': 'invalid_api_key'}}"), {}),
])
def test_only_reliable_exception_or_owned_template_signals_are_classified(error, expected):
    assert workflow_agent_failure_info(exception=error) == expected


def test_unknown_budget_details_and_metadata_never_become_public_fields():
    error = TaskExecutionBudgetExhaustedError("private invocation details")
    assert workflow_agent_failure_info(exception=error) == {"code": "task_execution_budget_exhausted"}
    assert normalize_workflow_error_info({
        "code": "task_execution_budget_exhausted", "reason": "private limit",
        "provider_error_code": "raw-provider-private-code", "body": "private body",
        "stack": "private stack", "credential": "private credential",
    }) == {"code": "task_execution_budget_exhausted"}
    assert normalize_workflow_error_info({"code": "private provider diagnostic"}) == {}
    assert normalize_workflow_error_info({"code": "checkpoint_resume_required",
        "provider_error_code": "provider_bad_request"}) == {"code": "checkpoint_resume_required"}


@pytest.mark.parametrize(("error", "code"), [
    ("LLM 输出校验失败 [json_field_too_short] field_path=body: 失败详情", "json_field_too_short"),
    ("JSON 输出校验失败 [invalid_json]: 失败详情", "invalid_json"),
    ("checkpoint_resume_required: 原会话存在原生检查点，请显式恢复", "checkpoint_resume_required"),
    ("input_not_received: 本次输入未被接收，需要重新发送 (message_id=synthetic)", "input_not_received"),
    ("workflow_process_interrupted: 服务重启时节点仍处于 running", "workflow_interrupted"),
])
def test_owned_failure_replaces_incompatible_older_metadata(error, code):
    previous = {"code": "provider_bad_request", "provider_error_code": "provider_bad_request"}
    result = NodeResult(status="failed", error=error, error_info=previous)

    assert result.error_info == {"code": code}


def _session(error: BaseException | None = None):
    return SimpleNamespace(
        session_id="synthetic-session", status="error" if error else "completed",
        moderation_recovery={}, session_checkpoint=None, record=[],
        current_input_not_received_error=lambda: None,
        get_last_assistant_message=lambda: "synthetic output",
    )


def test_four_argument_callback_gets_scoped_metadata_even_when_it_raises():
    error = ModelOutputIntegrityError("model_output_empty")
    session = _session(error)
    observed = []

    def callback(session_id, summary, status, message):
        observed.append((session_id, summary, status, message, session._workflow_completion_error[1]))
        raise RuntimeError("synthetic callback failure")

    session._on_auto_complete = callback
    with pytest.raises(RuntimeError, match="synthetic callback failure"):
        notify_auto_completion(session, exception=error)

    assert observed[0][2] == "failure"
    assert observed[0][4] == {"code": "model_output_empty"}
    assert session._workflow_completion_error is None


def test_success_callback_keeps_the_original_session_unchanged():
    session = _session()
    before = vars(session).copy()
    observed = []
    session._on_auto_complete = lambda *arguments: observed.append(arguments)
    before["_on_auto_complete"] = session._on_auto_complete

    notify_auto_completion(session)

    assert observed == [(session.session_id, "synthetic output", "success", "")]
    assert vars(session) == before


class _SyntheticManager:
    def __init__(self, error, input_error=None):
        self.error = error
        self.session = _session(error)
        self.session.current_input_not_received_error = lambda: input_error
        self.sessions = {self.session.session_id: self.session}

    def get_session(self, session_id):
        return self.sessions.get(session_id)

    async def create_sub_session(self, **arguments):
        self.session._on_auto_complete = arguments["on_auto_complete"]
        notify_auto_completion(self.session, exception=self.error)
        return {"success": True, "session_id": self.session.session_id}


@pytest.mark.parametrize(("kind", "expected"), [
    ("model", {"code": "model_output_empty"}),
    ("budget", {"code": "task_execution_budget_exhausted", "reason": "prompt_limit"}),
    ("provider", {"code": "provider_bad_request", "provider_error_code": "provider_bad_request"}),
    ("checkpoint", {"code": "checkpoint_resume_required"}),
    ("input", {"code": "input_not_received"}),
    ("success", {}),
])
def test_session_agent_state_json_and_retry_history_preserve_the_current_failure(monkeypatch, kind, expected):
    provider = BadRequestError("private provider body", response=httpx.Response(
        400, request=httpx.Request("POST", "https://synthetic.invalid")), body={"private": "secret"})
    error = (ModelOutputIntegrityError("model_output_empty") if kind == "model"
             else TaskExecutionBudgetExhaustedError("本调用保守输入 42 超过剩余 prompt 40") if kind == "budget"
             else None if kind == "success" else provider)
    input_error = SimpleNamespace(code="input_not_received", message_id="synthetic-input") if kind == "input" else None
    manager = _SyntheticManager(error, input_error=input_error)

    async def pending(_session):
        return "checkpoint_resume_required: 原会话存在原生检查点，请显式恢复" if kind == "checkpoint" else None

    monkeypatch.setattr("src.workflow.checkpoint_recovery.pending_checkpoint_failure", pending)
    monkeypatch.setattr(AgentNode, "_push_node_status", lambda *_args: None)
    node = WorkflowNode(id="writer", agent_type="synthetic", first_message="write", auto_flow=True, auto_retry_count=2)
    definition = WorkflowDef(workflow_id="synthetic-workflow", nodes=[node])
    engine = WorkflowEngine(manager)
    state = asyncio.run(engine._execute_node(definition, node, NodeExecutionState(node_id="writer"),
        shared_ws=None, parameter_values={}, workflow_id=definition.workflow_id, task_id="synthetic-task"))
    task = WorkflowTask(workflow_id=definition.workflow_id, node_states={"writer": state})
    restored = WorkflowTask.from_dict(json.loads(json.dumps(task.to_dict()))).node_states["writer"]

    assert state.error_info == expected
    assert restored.error_info == expected
    assert restored.attempt_history[-1]["error_info"] == expected
    assert getattr(manager.session, "_workflow_completion_error", None) is None
    assert "private" not in json.dumps(restored.error_info)
    if kind == "success":
        assert state.status == "completed"
    else:
        assert state.status == "failed"
        assert can_auto_retry(node, state) == can_auto_retry(node, replace(state, error_info={}))
        retry = prepare_node_retry(restored, trigger=AUTO_RETRY_TRIGGER)
        running = begin_node_attempt(retry, started_at="synthetic-later-time")
        assert running.error_info == retry.error_info == {}
        assert running.attempt_history[-1]["error_info"] == expected
        state.error_info.clear()
        assert restored.attempt_history[-1]["error_info"] == expected


def test_old_task_and_nested_failure_metadata_remain_compatible_without_aliasing():
    assert WorkflowTask.from_dict({"node_states": {"writer": {"status": "failed"}}}).node_states["writer"].error_info == {}
    child = NodeExecutionState(node_id="child", status="failed", error="provider failure",
        error_info={"code": "provider_auth_failed", "provider_error_code": "provider_auth_failed", "body": "secret"})
    serialized = WorkflowTask(node_states={"parent": NodeExecutionState(child_states={"child": child})}).to_dict()
    restored = WorkflowTask.from_dict(serialized).node_states["parent"].child_states["child"]
    serialized["node_states"]["parent"]["child_states"]["child"]["error_info"].clear()

    assert restored.error_info == {"code": "provider_auth_failed", "provider_error_code": "provider_auth_failed"}


def test_accepted_validator_clears_current_classification_but_keeps_previous_failed_attempt():
    info = {"code": "provider_bad_request", "provider_error_code": "provider_bad_request"}
    first = record_attempt(NodeExecutionState(node_id="validator", status="failed",
        error="first failed attempt", error_info=info, attempt_count=1))
    latest = record_attempt(replace(first, attempt_count=2, error="latest attempt failure"))

    # execution_flow accepts reject_upstream and records this same attempt as completed.
    completed = record_attempt(replace(latest, status="completed", error=""), status="completed")
    restored = WorkflowTask.from_dict(WorkflowTask(node_states={"validator": completed}).to_dict()).node_states["validator"]

    assert completed.error_info == restored.error_info == {}
    assert restored.attempt_history[0]["status"] == "failed"
    assert restored.attempt_history[0]["error_info"] == info
    assert restored.attempt_history[1]["status"] == "completed"
    assert restored.attempt_history[1]["error_info"] == {}


def test_recovery_reissue_clears_current_classification_but_keeps_interruption_history():
    from src.workflow.task_recovery import WorkflowTaskRecoveryMixin

    interrupted = WorkflowTaskRecoveryMixin._interrupted_state(
        NodeExecutionState(node_id="approval", status="waiting_approval", session_id="original-session"),
        completed_at="synthetic-interruption-time")
    reissued = WorkflowTaskRecoveryMixin._prepare_recovery_reissue(interrupted, preserve_result=True)

    assert interrupted.error_info == {"code": "workflow_interrupted"}
    assert reissued.status == "pending" and reissued.error == ""
    assert reissued.error_info == {}
    assert reissued.attempt_history[-1]["error_info"] == {"code": "workflow_interrupted"}


def test_current_error_clear_is_respected_by_persistence_and_explicit_attempt_status():
    info = {"code": "provider_auth_failed", "provider_error_code": "provider_auth_failed"}
    state = NodeExecutionState(node_id="writer", status="failed", error_info=info)
    completed = record_attempt(state, status="completed")
    assert completed.error_info == completed.attempt_history[-1]["error_info"] == {}
    assert state.error_info == info

    # Some existing paths update fields in place instead of dataclasses.replace.
    state.status = "running"
    serialized = WorkflowTask(node_states={"writer": state}).to_dict()
    assert serialized["node_states"]["writer"]["error_info"] == {}
    serialized["node_states"]["writer"]["error_info"] = info
    restored = WorkflowTask.from_dict(serialized).node_states["writer"]
    assert restored.error_info == {}


@pytest.mark.parametrize(("status", "error"), [("failed", ""), ("retry_waiting", "provider failed")])
def test_active_failure_metadata_survives_even_when_failed_message_is_empty(status, error):
    info = {"code": "provider_auth_failed", "provider_error_code": "provider_auth_failed"}
    state = NodeExecutionState(node_id="writer", status=status, error=error, error_info=info)
    restored = WorkflowTask.from_dict(WorkflowTask(node_states={"writer": state}).to_dict()).node_states["writer"]

    assert state.error_info == restored.error_info == info


def test_engine_exception_boundary_preserves_a_typed_failure(monkeypatch):
    class FailedNode(BaseNodePlugin):
        node_type = "synthetic_failure"

        async def execute(self, _ctx):
            raise ModelOutputIntegrityError("model_output_truncated")

    monkeypatch.setitem(registry._plugins, FailedNode.node_type, FailedNode)
    node = WorkflowNode(id="failed", node_type=FailedNode.node_type)
    engine = WorkflowEngine(SimpleNamespace(sessions={}))
    state = asyncio.run(engine._execute_node(WorkflowDef(nodes=[node]), node,
        NodeExecutionState(node_id=node.id), shared_ws=None, parameter_values={}))

    assert state.error_info == {"code": "model_output_truncated"}
    assert state.attempt_history[-1]["error_info"] == state.error_info


def test_historical_checkpoint_delivery_never_reads_the_sessions_later_failure(monkeypatch):
    session = _session()
    session.session_checkpoint = {"turn_id": "later-turn"}
    old_error = "historical node failure without a stable code"
    session._workflow_completion_error = (old_error, {"code": "provider_bad_request"})
    snapshot = SimpleNamespace(values={"metadata": {"checkpoint_turn_id": "historical-turn"}})

    async def find_turn(*_args, **_kwargs):
        return snapshot

    monkeypatch.setattr("src.workflow.checkpoint_recovery.checkpointed_session", lambda _sid: session)
    monkeypatch.setattr("src.agent.checkpoint_native_turns.find_workflow_turn", find_turn)
    monkeypatch.setattr("src.agent.checkpoint_native_turns.native_graph_complete", lambda _snapshot: True)
    monkeypatch.setattr("src.agent.checkpoint_native_turns.completion_calls", lambda _snapshot: [{"status": "failure", "error": old_error}])
    monkeypatch.setattr("src.agent.checkpoint_native_turns.snapshot_output", lambda _snapshot: "historical output")
    monkeypatch.setattr(AgentNode, "_push_node_status", lambda *_args: None)
    manager = SimpleNamespace(sessions={session.session_id: session})
    node = WorkflowNode(id="writer", agent_type="synthetic")
    state = NodeExecutionState(node_id="writer", session_id=session.session_id,
        next_attempt_trigger=RECOVERY_REISSUE_TRIGGER)
    result = asyncio.run(AgentNode().execute(NodeContext(definition=WorkflowDef(nodes=[node]),
        node_def=node, node_state=state, session_manager=manager)))

    assert result.status == "failed"
    assert result.error == old_error
    assert result.error_info == {}
    assert result.checkpoint_turn_id == "historical-turn"
