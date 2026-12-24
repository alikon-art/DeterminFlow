from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
import shlex
import sys
from types import SimpleNamespace

import pytest

import src.config as config
from src.workflow.definition import (
    NodeExecutionState,
    WorkflowDef,
    WorkflowEdge,
    WorkflowNode,
    WorkflowTask,
)
from src.workflow.engine import WorkflowEngine
from src.workflow.execution_flow import _retract_rejected_node_outputs
from src.workflow.failure_policy import activate_scheduled_retry
from src.workflow.nodes.base import NodeContext
from src.workflow.nodes.script import (
    ScriptNode,
    _parse_reject_upstream,
    _terminate_process_tree,
)
from src.workflow.token_usage import aggregate_token_usage


class _RetrySessionManager:
    def __init__(self):
        self.sessions: dict[str, SimpleNamespace] = {}
        self.task_descriptions: list[str] = []

    async def create_sub_session(self, task_description: str, **kwargs):
        self.task_descriptions.append(task_description)
        attempt = len(self.task_descriptions)
        session_id = f"session-{attempt}"
        manager = self

        class Session:
            def __init__(self):
                self.record = [{
                    "type": "assistant",
                    "content": "invalid" if attempt == 1 else "valid",
                }]
                self.calls = 1

            async def send_message(self, *_args, **_kwargs):
                raise AssertionError("输出校验失败不得在原 Session 追加模型调用")

            def get_cumulative_token_usage(self):
                return {
                    "test-model": {
                        "prompt_tokens": self.calls * 10,
                        "completion_tokens": self.calls * 5,
                        "total_tokens": self.calls * 15,
                        "call_count": self.calls,
                    }
                }

            def get_token_usage_calls(self):
                return [{
                    "call_id": f"{session_id}:{index}",
                    "timestamp": "2026-07-18T04:00:00+00:00",
                    "provider": "test",
                    "model": "model",
                    "model_id": "test-model",
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "cached_tokens": 0,
                    "reasoning_tokens": 0,
                    "call_count": 1,
                    "call_index": index,
                    "session_id": session_id,
                } for index in range(1, self.calls + 1)]

        self.sessions[session_id] = Session()

        loop = asyncio.get_running_loop()
        on_node_complete = kwargs["on_node_complete"]
        on_auto_complete = kwargs["on_auto_complete"]
        loop.call_soon(
            on_node_complete, session_id, f"attempt {attempt}", "success", "",
        )
        loop.call_soon(
            on_auto_complete, session_id, f"attempt {attempt}", "success", "",
        )
        return {"success": True, "session_id": session_id}


class _DoubleRejectEngine(WorkflowEngine):
    def __init__(self):
        super().__init__(SimpleNamespace(sessions={}))
        self.agent_attempts = 0
        self.validator_attempts = 0
        self.reject_results: list[dict] = []

    async def _save_task_state(self, _workflow_id, _task):
        return None

    def _push_wf_task_update(self, _workflow_id, _task):
        return None

    async def _execute_node(
        self, _definition, node_def, node_state, _shared_ws, **kwargs,
    ):
        if node_def.id == "agent_l1":
            self.agent_attempts += 1
            node_state.attempt_count += 1
            node_state.status = "success"
            node_state.session_id = f"session-{self.agent_attempts}"
            return node_state

        self.validator_attempts += 1
        if self.validator_attempts % 2 == 1:
            on_reject = kwargs["on_reject_upstream"]
            self.reject_results.append(on_reject(
                "validator-session", "[anchor_invalid] 第一次打回", "agent_l1",
            ))
            self.reject_results.append(on_reject(
                "validator-session", "[schema_invalid] 重复打回", "agent_l1",
            ))
            node_state.status = "failed"
            node_state.error = "validator requested retry"
        else:
            node_state.status = "success"
            node_state.error = ""
        return node_state


class _NonAgentRejectEngine(WorkflowEngine):
    def __init__(self):
        super().__init__(SimpleNamespace(sessions={}))
        self.upstream_calls = 0
        self.validator_attempts = 0

    async def _save_task_state(self, _workflow_id, _task):
        return None

    def _push_wf_task_update(self, _workflow_id, _task):
        return None

    async def _execute_node(
        self, _definition, node_def, node_state, _shared_ws, **kwargs,
    ):
        if node_def.id == "prepare":
            self.upstream_calls += 1
            node_state.attempt_count += 1
            node_state.status = "completed"
            return node_state

        self.validator_attempts += 1
        if self.validator_attempts == 1:
            kwargs["on_reject_upstream"](
                "validator-session", "需要重新准备", "prepare",
            )
            node_state.status = "failed"
        else:
            node_state.status = "completed"
        return node_state


class _AlwaysRejectEngine(_DoubleRejectEngine):
    async def _execute_node(
        self, definition, node_def, node_state, shared_ws, **kwargs,
    ):
        if node_def.id == "agent_l1":
            return await super()._execute_node(
                definition, node_def, node_state, shared_ws, **kwargs,
            )
        self.validator_attempts += 1
        node_state.attempt_count += 1
        self.reject_results.append(kwargs["on_reject_upstream"](
            "validator-session",
            "[schema_invalid] 输出持续不合规",
            "agent_l1",
        ))
        node_state.status = "failed"
        node_state.error = "validator requested retry"
        return node_state


def test_reject_upstream_uses_failure_policy_for_non_agent_upstream() -> None:
    definition = WorkflowDef(
        workflow_id="wf-non-agent-reject",
        nodes=[
            WorkflowNode(
                id="prepare",
                node_type="script",
                auto_retry_count=1,
            ),
            WorkflowNode(id="validate", node_type="script"),
        ],
        edges=[WorkflowEdge(source="prepare", target="validate")],
    )
    definition._rebuild_caches()
    task = WorkflowTask(workflow_id=definition.workflow_id, status="running")
    engine = _NonAgentRejectEngine()

    first_result = asyncio.run(engine._execute_node_sequence(
        definition=definition,
        task=task,
        node_ids=["prepare", "validate"],
        disabled_ids=set(),
        shared_ws=None,
        parent_id="workflow-main",
        on_node_started=lambda _state: None,
        needs_approval=False,
    ))

    assert first_result == "retry_waiting"
    waiting = task.node_states["prepare"]
    assert waiting.status == "retry_waiting"
    assert waiting.automatic_retry_count == 1
    task.node_states["prepare"] = activate_scheduled_retry(waiting)

    result = asyncio.run(engine._execute_node_sequence(
        definition=definition,
        task=task,
        node_ids=["prepare", "validate"],
        disabled_ids=set(),
        shared_ws=None,
        parent_id="workflow-main",
        on_node_started=lambda _state: None,
        needs_approval=False,
    ))

    assert result == "completed"
    assert engine.upstream_calls == 2
    assert task.node_states["prepare"].attempt_count == 2
    assert task.node_states["prepare"].next_attempt_trigger == "auto_retry"


def test_one_downstream_execution_accepts_only_first_reject_upstream():
    workflow_id = "wf-reject-once"
    definition = WorkflowDef(
        workflow_id=workflow_id,
        nodes=[
            WorkflowNode(
                id="agent_l1",
                node_type="agent",
                auto_retry_count=1,
            ),
            WorkflowNode(
                id="script_validate",
                node_type="script",
                node_params={"max_reject_count": 3},
            ),
        ],
        edges=[WorkflowEdge(source="agent_l1", target="script_validate")],
    )
    definition._rebuild_caches()
    task = WorkflowTask(workflow_id=workflow_id, status="running")
    engine = _DoubleRejectEngine()

    first_result = asyncio.run(engine._execute_node_sequence(
        definition=definition,
        task=task,
        node_ids=["agent_l1", "script_validate"],
        disabled_ids=set(),
        shared_ws=None,
        parent_id="workflow-main",
        on_node_started=lambda _state: None,
        needs_approval=False,
    ))

    assert first_result == "retry_waiting"
    assert engine.reject_results[0]["success"] is True
    assert engine.reject_results[1] == {
        "success": False,
        "conflict": True,
        "error_code": "reject_upstream_conflict",
        "message": (
            "reject_upstream conflict: 当前下游节点的本次执行"
            "已接受对上游节点 agent_l1 的打回请求"
        ),
    }
    waiting = task.node_states["agent_l1"]
    assert waiting.status == "retry_waiting"
    assert waiting.attempt_count == 1
    assert task.node_states["script_validate"].status == "pending"
    task.node_states["agent_l1"] = activate_scheduled_retry(waiting)

    result = asyncio.run(engine._execute_node_sequence(
        definition=definition,
        task=task,
        node_ids=["agent_l1", "script_validate"],
        disabled_ids=set(),
        shared_ws=None,
        parent_id="workflow-main",
        on_node_started=lambda _state: None,
        needs_approval=False,
    ))

    assert result == "completed"
    upstream_state = task.node_states["agent_l1"]
    assert engine.agent_attempts == 2
    assert upstream_state.status == "success"
    assert upstream_state.reject_upstream_count == 1
    assert len(upstream_state.rejection_history) == 1
    assert upstream_state.rejection_history[0]["error_codes"] == ["anchor_invalid"]
    assert upstream_state.rejection_history[0]["resolution"] == "passed"
    assert all(
        state.status != "waiting_retry" for state in task.node_states.values()
    )
    assert all(
        event["resolution"] != "retrying"
        for state in task.node_states.values()
        for event in state.rejection_history
    )


def test_repeated_validation_failures_consume_only_node_retry_budget():
    workflow_id = "wf-reject-node-budget"
    definition = WorkflowDef(
        workflow_id=workflow_id,
        nodes=[
            WorkflowNode(
                id="agent_l1",
                node_type="agent",
                auto_retry_count=1,
            ),
            WorkflowNode(id="script_validate", node_type="script"),
        ],
        edges=[WorkflowEdge(source="agent_l1", target="script_validate")],
    )
    definition._rebuild_caches()
    task = WorkflowTask(workflow_id=workflow_id, status="running")
    engine = _AlwaysRejectEngine()

    first_result = asyncio.run(engine._execute_node_sequence(
        definition=definition,
        task=task,
        node_ids=["agent_l1", "script_validate"],
        disabled_ids=set(),
        shared_ws=None,
        parent_id="workflow-main",
        on_node_started=lambda _state: None,
        needs_approval=False,
    ))

    assert first_result == "retry_waiting"
    task.node_states["agent_l1"] = activate_scheduled_retry(
        task.node_states["agent_l1"]
    )
    second_result = asyncio.run(engine._execute_node_sequence(
        definition=definition,
        task=task,
        node_ids=["agent_l1", "script_validate"],
        disabled_ids=set(),
        shared_ws=None,
        parent_id="workflow-main",
        on_node_started=lambda _state: None,
        needs_approval=False,
    ))

    failed = task.node_states["agent_l1"]
    assert second_result == "failed"
    assert failed.status == "failed"
    assert failed.attempt_count == 2
    assert failed.automatic_retry_count == 1
    assert failed.reject_upstream_count == 2
    assert [item["status"] for item in failed.attempt_history] == [
        "failed",
        "failed",
    ]
    validator = task.node_states["script_validate"]
    assert validator.status == "pending"
    assert [item["status"] for item in validator.attempt_history] == [
        "completed",
        "completed",
    ]


class _RejectThenTransientFailureEngine(WorkflowEngine):
    def __init__(self):
        super().__init__(SimpleNamespace(sessions={}))
        self.agent_attempts = 0
        self.validator_attempts = 0
        self.after_attempts = 0
        self.agent_messages: list[str] = []
        self.agent_sessions: list[str] = []

    async def _save_task_state(self, _workflow_id, _task):
        return None

    def _push_wf_task_update(self, _workflow_id, _task):
        return None

    async def _execute_node(
        self, _definition, node_def, node_state, _shared_ws, **kwargs,
    ):
        if node_def.id == "agent_l1":
            node_state.attempt_count += 1
            self.agent_attempts += 1
            self.agent_messages.append(node_def.first_message)
            if self.agent_attempts == 1:
                node_state.input_snapshot = {"frozen": "original"}
                node_state.session_id = "session-initial"
            else:
                node_state.session_id = f"session-retry-{self.agent_attempts - 1}"
            self.agent_sessions.append(node_state.session_id)
            attempt_record = {
                "attempt_number": node_state.attempt_count,
                "status": "completed",
            }
            node_state.attempt_history.append(attempt_record)
            node_state.status = "completed"
            node_state.error = ""
            return node_state

        if node_def.id == "after":
            self.after_attempts += 1
            node_state.status = "completed"
            node_state.error = ""
            return node_state

        self.validator_attempts += 1
        if self.validator_attempts == 1:
            kwargs["on_reject_upstream"](
                "validator-session",
                "[schema_invalid] 缺少字段",
                "agent_l1",
            )
            node_state.status = "failed"
            node_state.error = "validator requested retry"
        else:
            node_state.status = "completed"
            node_state.error = ""
        return node_state


class _SimulatedProcessCrash(BaseException):
    pass


class _RejectRetryCheckpointCrashEngine(_RejectThenTransientFailureEngine):
    def __init__(self):
        super().__init__()
        self.saved_states: list[dict] = []

    async def _save_task_state(self, _workflow_id, task):
        self.saved_states.append(deepcopy(task.node_states))

    async def _execute_node(
        self, definition, node_def, node_state, shared_ws, **kwargs,
    ):
        if node_def.id == "agent_l1" and self.agent_attempts == 1:
            self.agent_attempts += 1
            node_state.attempt_count += 1
            node_state.session_id = "session-retry-crash"
            node_state.status = "running"
            await kwargs["on_node_checkpoint"](node_state)
            raise _SimulatedProcessCrash()
        return await super()._execute_node(
            definition,
            node_def,
            node_state,
            shared_ws,
            **kwargs,
        )


def test_rejected_upstream_retry_checkpoints_before_process_crash():
    workflow_id = "wf-reject-checkpoint-crash"
    definition = WorkflowDef(
        workflow_id=workflow_id,
        nodes=[
            WorkflowNode(
                id="agent_l1",
                node_type="agent",
                first_message="生成 L1 结果",
                auto_retry_count=1,
            ),
            WorkflowNode(
                id="script_validate",
                node_type="script",
                node_params={"max_reject_count": 2},
            ),
        ],
        edges=[WorkflowEdge(source="agent_l1", target="script_validate")],
    )
    definition._rebuild_caches()
    task = WorkflowTask(workflow_id=workflow_id, status="running")
    engine = _RejectRetryCheckpointCrashEngine()

    first_result = asyncio.run(
        engine._execute_node_sequence(
            definition=definition,
            task=task,
            node_ids=["agent_l1", "script_validate"],
            disabled_ids=set(),
            shared_ws=None,
            parent_id="workflow-main",
            on_node_started=lambda _state: None,
            needs_approval=False,
        )
    )
    assert first_result == "retry_waiting"
    task.node_states["agent_l1"] = activate_scheduled_retry(
        task.node_states["agent_l1"]
    )

    with pytest.raises(_SimulatedProcessCrash):
        asyncio.run(
            engine._execute_node_sequence(
                definition=definition,
                task=task,
                node_ids=["agent_l1", "script_validate"],
                disabled_ids=set(),
                shared_ws=None,
                parent_id="workflow-main",
                on_node_started=lambda _state: None,
                needs_approval=False,
            )
        )

    persisted_retry = next(
        states["agent_l1"]
        for states in reversed(engine.saved_states)
        if states.get("agent_l1", {}).status == "running"
    )
    assert persisted_retry.session_id == "session-retry-crash"
    assert persisted_retry.attempt_count == 2


def test_rejected_upstream_enters_normal_retry_engine():
    workflow_id = "wf-reject-provider-retry"
    agent = WorkflowNode(
        id="agent_l1",
        node_type="agent",
        first_message="生成 L1 结果",
        auto_retry_count=1,
        auto_retry_interval_seconds=30,
    )
    validator = WorkflowNode(
        id="script_validate",
        node_type="script",
        node_params={"max_reject_count": 2},
    )
    definition = WorkflowDef(
        workflow_id=workflow_id,
        nodes=[agent, validator],
        edges=[WorkflowEdge(source="agent_l1", target="script_validate")],
    )
    definition._rebuild_caches()
    task = WorkflowTask(workflow_id=workflow_id, status="running")
    engine = _RejectThenTransientFailureEngine()

    first_result = asyncio.run(
        engine._execute_node_sequence(
            definition=definition,
            task=task,
            node_ids=["agent_l1", "script_validate"],
            disabled_ids=set(),
            shared_ws=None,
            parent_id="workflow-main",
            on_node_started=lambda _state: None,
            needs_approval=False,
        )
    )

    assert first_result == "retry_waiting"
    waiting = task.node_states["agent_l1"]
    assert waiting.status == "retry_waiting"
    assert waiting.automatic_retry_count == 1
    assert waiting.attempt_count == 1
    assert len(waiting.attempt_history) == 1
    assert waiting.input_snapshot == {"frozen": "original"}
    assert task.node_states["script_validate"].status == "pending"
    assert engine.agent_sessions == ["session-initial"]
    assert waiting.rejection_history[-1]["resolution"] == "retrying"

    task.node_states["agent_l1"] = activate_scheduled_retry(waiting)
    resumed_result = asyncio.run(
        engine._execute_node_sequence(
            definition=definition,
            task=task,
            node_ids=["agent_l1", "script_validate"],
            disabled_ids=set(),
            shared_ws=None,
            parent_id="workflow-main",
            on_node_started=lambda _state: None,
            needs_approval=False,
        )
    )

    assert resumed_result == "completed"
    completed = task.node_states["agent_l1"]
    assert completed.attempt_count == 2
    assert len(completed.attempt_history) == 2
    assert "下游校验反馈" in engine.agent_messages[1]
    assert engine.agent_sessions == ["session-initial", "session-retry-1"]
    assert completed.rejection_history[-1]["resolution"] == "passed"


def test_rejected_upstream_auto_skip_skips_bound_validator_and_continues():
    workflow_id = "wf-reject-provider-skip"
    agent = WorkflowNode(
        id="agent_l1",
        node_type="agent",
        first_message="生成 L1 结果",
        fail_auto_skip=True,
    )
    validator = WorkflowNode(
        id="script_validate",
        node_type="script",
        node_params={"max_reject_count": 2},
    )
    after = WorkflowNode(id="after", node_type="script")
    definition = WorkflowDef(
        workflow_id=workflow_id,
        nodes=[agent, validator, after],
        edges=[
            WorkflowEdge(source="agent_l1", target="script_validate"),
            WorkflowEdge(source="script_validate", target="after"),
        ],
    )
    definition._rebuild_caches()
    task = WorkflowTask(workflow_id=workflow_id, status="running")
    engine = _RejectThenTransientFailureEngine()

    result = asyncio.run(
        engine._execute_node_sequence(
            definition=definition,
            task=task,
            node_ids=["agent_l1", "script_validate", "after"],
            disabled_ids=set(),
            shared_ws=None,
            parent_id="workflow-main",
            on_node_started=lambda _state: None,
            needs_approval=False,
        )
    )

    assert result == "completed"
    assert task.node_states["agent_l1"].status == "skipped"
    assert task.node_states["script_validate"].status == "skipped"
    assert task.node_states["after"].status == "completed"
    assert engine.after_attempts == 1


def test_three_loop_items_keep_unique_rejection_ids_and_complete_audit():
    workflow_id = "wf-reject-three-loop-items"
    definition = WorkflowDef(
        workflow_id=workflow_id,
        nodes=[
            WorkflowNode(
                id="agent_l1",
                node_type="agent",
                auto_retry_count=1,
            ),
            WorkflowNode(
                id="script_validate",
                node_type="script",
                node_params={"max_reject_count": 2},
            ),
        ],
        edges=[WorkflowEdge(source="agent_l1", target="script_validate")],
    )
    definition._rebuild_caches()
    task = WorkflowTask(workflow_id=workflow_id, status="running")
    engine = _DoubleRejectEngine()

    async def run_three_items():
        for iteration in range(1, 4):
            if iteration > 1:
                for node_id in ("agent_l1", "script_validate"):
                    state = task.node_states[node_id]
                    engine._snapshot_node_for_iteration(
                        state, iteration - 1, task.parameter_values
                    )
                    state.status = "pending"
                    state.session_id = ""
                    state.error = ""
                    state.automatic_retry_count = 0
                    state.next_retry_at = None
                    state.next_attempt_trigger = "initial"
                    engine._reset_rejection_state_for_iteration(state)
            result = await engine._execute_node_sequence(
                definition=definition,
                task=task,
                node_ids=["agent_l1", "script_validate"],
                disabled_ids=set(),
                shared_ws=None,
                parent_id="workflow-main",
                on_node_started=lambda _state: None,
                needs_approval=False,
            )
            assert result == "retry_waiting"
            task.node_states["agent_l1"] = activate_scheduled_retry(
                task.node_states["agent_l1"]
            )
            resumed_result = await engine._execute_node_sequence(
                definition=definition,
                task=task,
                node_ids=["agent_l1", "script_validate"],
                disabled_ids=set(),
                shared_ws=None,
                parent_id="workflow-main",
                on_node_started=lambda _state: None,
                needs_approval=False,
            )
            assert resumed_result == "completed"

    asyncio.run(run_three_items())

    aggregate = aggregate_token_usage(
        task.node_states,
        {"agent_l1": "test.agent", "script_validate": "test.validator"},
        pricing_config={
            "version": "test",
            "currency": "USD",
            "timezone": "UTC",
            "unit_tokens": 1_000_000,
            "rules": [],
        },
    )
    assert [event["rejection_id"] for event in aggregate["rejections"]] == [
        f"{task.task_id}:script_validate:agent_l1:1",
        f"{task.task_id}:script_validate:agent_l1:2",
        f"{task.task_id}:script_validate:agent_l1:3",
    ]


@pytest.mark.parametrize("with_candidate", [False, True])
def test_reject_upstream_retries_agent_in_new_session(tmp_path, monkeypatch, with_candidate):
    workflow_id = "wf-reject-original-session"
    workflows_dir = tmp_path / "workflows"
    script_dir = workflows_dir / workflow_id / "script"
    script_dir.mkdir(parents=True)
    (script_dir / "validate.py").write_text(
        "from pathlib import Path\n"
        "value = Path('l1.txt').read_text(encoding='utf-8')\n"
        "if value != 'valid':\n"
        "    print('<WF_REJECT_UPSTREAM target=\"agent_l1\">输出必须为 valid</WF_REJECT_UPSTREAM>')\n"
        "else:\n"
        "    print('ok')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "WORKFLOWS_DIR", workflows_dir)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    agent_node = WorkflowNode(
        id="agent_l1",
        node_type="agent",
        first_message="生成 L1 结果",
        node_params={"retry_with_output": with_candidate},
        output_variable="l1_output",
        save_output_to_file=True,
        output_file_path="l1.txt",
        auto_retry_count=1,
        auto_retry_interval_seconds=0,
        output_repair_max_count=0,
    )
    validator_node = WorkflowNode(
        id="script_validate",
        node_type="script",
        node_params={
            "script_type": "python",
            "script_name": "validate",
            "enable_reject_upstream": True,
            "max_reject_count": 2,
        },
    )
    definition = WorkflowDef(
        workflow_id=workflow_id,
        nodes=[agent_node, validator_node],
        edges=[WorkflowEdge(source="agent_l1", target="script_validate")],
    )
    definition._rebuild_caches()
    task = WorkflowTask(
        workflow_id=workflow_id,
        status="running",
        snapshot_definition=definition.to_dict(),
        node_states={
            "agent_l1": NodeExecutionState(
                node_id="agent_l1",
                status="pending",
                iteration_history=[{
                    "iteration": 1,
                    "rejection_history": [{
                        "rejection_id": "prior-loop-rejection",
                        "reason": "上一轮校验失败",
                    }],
                }],
            )
        },
    )
    session_manager = _RetrySessionManager()
    engine = WorkflowEngine(session_manager)

    first_result = asyncio.run(engine._execute_node_sequence(
        definition=definition,
        task=task,
        node_ids=["agent_l1", "script_validate"],
        disabled_ids=set(),
        shared_ws=workspace,
        parent_id="workflow-main",
        on_node_started=lambda _state: None,
        needs_approval=False,
    ))

    assert first_result == "retry_waiting"
    first_attempt = task.node_states["agent_l1"]
    assert first_attempt.status == "retry_waiting"
    assert first_attempt.attempt_count == 1
    assert first_attempt.attempt_history[-1]["status"] == "failed"
    assert task.node_states["script_validate"].status == "pending"
    assert task.node_states["script_validate"].attempt_history[-1][
        "status"
    ] == "completed"
    assert not (workspace / "l1.txt").exists()

    task.node_states["agent_l1"] = activate_scheduled_retry(first_attempt)
    result = asyncio.run(engine._execute_node_sequence(
        definition=definition,
        task=task,
        node_ids=["agent_l1", "script_validate"],
        disabled_ids=set(),
        shared_ws=workspace,
        parent_id="workflow-main",
        on_node_started=lambda _state: None,
        needs_approval=False,
    ))

    assert result == "completed"
    assert list(session_manager.sessions) == ["session-1", "session-2"]
    assert "下游校验反馈" not in session_manager.task_descriptions[0]
    assert ("输出校验修复" if with_candidate else "下游校验反馈") in session_manager.task_descriptions[1]
    if with_candidate:
        assert '"candidate": "invalid"' in session_manager.task_descriptions[1]
    assert "输出必须为 valid" in session_manager.task_descriptions[1]
    assert len(session_manager.task_descriptions) == 2
    assert task.node_states["agent_l1"].session_id == "session-2"
    assert task.node_states["agent_l1"].attempt_count == 2
    assert task.node_states["agent_l1"].automatic_retry_count == 1
    assert task.node_states["agent_l1"].output_repair_count == 0
    assert task.node_states["agent_l1"].reject_upstream_count == 1
    assert task.node_states["agent_l1"].outputs["l1_output"] == "valid"
    assert task.node_states["agent_l1"].token_usage == {
        "test-model": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
            "call_count": 2,
        }
    }
    assert [
        call["call_id"] for call in task.node_states["agent_l1"].token_usage_calls
    ] == ["session-1:1", "session-2:1"]
    assert task.node_states["agent_l1"].rejection_history == [
        {
            "rejection_id": (
                f"{task.task_id}:script_validate:agent_l1:2"
            ),
            "occurred_at": task.node_states["agent_l1"].rejection_history[0][
                "occurred_at"
            ],
            "validator_node_id": "script_validate",
            "target_node_id": "agent_l1",
            "retry_index": 1,
            "max_retries": 1,
            "error_codes": ["unclassified"],
            "reason": "输出必须为 valid",
            "resolution": "passed",
            "resolved_at": task.node_states["agent_l1"].rejection_history[0][
                "resolved_at"
            ],
            "retry_session_id": "session-2",
            "retry_call_ids": ["session-2:1"],
        }
    ]
    assert task.node_states["script_validate"].status == "completed"
    assert [
        item["status"]
        for item in task.node_states["script_validate"].attempt_history
    ] == ["completed", "completed"]
    assert (workspace / "l1.txt").read_text(encoding="utf-8") == "valid"
