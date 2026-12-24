from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from httpx import Request
from langchain_core.messages import AIMessage
from openai import APIConnectionError

import src.config as config_module
import src.core.llm_client as llm_client_module
import src.workflow.manager as workflow_manager_module
from src.core.llm_client import _wrap_llm_with_retry
from src.core.provider_errors import is_permanent_provider_error
from src.core.task_execution_budget import (
    TASK_EXECUTION_BUDGET_SCHEMA,
    TaskExecutionBudgetExhaustedError,
    estimate_provider_input,
    extract_provider_usage,
    seed_execution_budget_context,
    wrap_llm_with_execution_budget,
)
from src.core.workspace_manager import WorkspaceManager
from src.workflow.definition import WorkflowNode, WorkflowTask
from src.workflow.execution_budget import (
    WorkflowTaskExecutionBudget,
    bind_task_execution_budget,
    parse_execution_budget,
    reset_task_execution_budget,
)
from src.workflow.failure_policy import can_auto_retry
from src.workflow.manager import WorkflowManager
from src.workflow.nodes import NodeResult, registry
from src.workflow.nodes.base import BaseNodePlugin
from src.workflow.runtime_models import NodeExecutionState
from src.workflow.task_overrides import TaskOverrideValidationError


def _usage_message(prompt: int, completion: int, content: str = "ok") -> AIMessage:
    return AIMessage(
        content=content,
        response_metadata={
            "token_usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            }
        },
    )


class FakeProvider:
    def __init__(
        self,
        responses: list[AIMessage] | None = None,
        errors: list[Exception] | None = None,
        max_tokens: int | None = 32768,
    ):
        self.responses = list(responses or [])
        self.errors = list(errors or [])
        self.max_tokens = max_tokens
        self.calls: list[dict] = []
        self.in_call = asyncio.Event()
        self.release = asyncio.Event()
        self.block_until_release = False

    async def ainvoke(self, llm_input, *args, **kwargs):
        self.calls.append({
            "input": llm_input,
            "max_tokens": self.max_tokens,
            "kwargs": kwargs,
        })
        if self.block_until_release:
            self.in_call.set()
            await self.release.wait()
        if self.errors:
            raise self.errors.pop(0)
        if self.responses:
            return self.responses.pop(0)
        return _usage_message(1, 1)

    async def astream(self, llm_input, *args, **kwargs):
        result = await self.ainvoke(llm_input, *args, **kwargs)
        yield result


class _WorkflowMainSession:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.status = "running"

    async def async_save(self):
        return None


class _SessionManager:
    def __init__(self):
        self.sessions = {}

    def get_session(self, _session_id: str):
        return None

    async def init_workflow_main(self, **_kwargs):
        return _WorkflowMainSession(f"wf-main-{len(self.sessions) + 1}")


def _manager(tmp_path: Path, monkeypatch) -> WorkflowManager:
    workflows_dir = tmp_path / "workflows"
    monkeypatch.setattr(config_module, "WORKFLOWS_DIR", workflows_dir)
    monkeypatch.setattr(workflow_manager_module, "WORKFLOWS_DIR", workflows_dir)
    manager = WorkflowManager(_SessionManager())
    manager._ws_manager = WorkspaceManager(base_dir=str(tmp_path / "workspace-root"))
    manager._engine.set_workspace_manager(manager._ws_manager)
    return manager


def _limits(**kwargs) -> dict:
    return {
        "schema": TASK_EXECUTION_BUDGET_SCHEMA,
        "limits": kwargs,
    }


async def _bind_and_wrap(task: WorkflowTask, llm, persist=None):
    token = bind_task_execution_budget(task, persist=persist)
    try:
        wrap_llm_with_execution_budget(llm)
        return await llm.ainvoke("hello")
    finally:
        reset_task_execution_budget(token)


def test_parse_execution_budget_accepts_limits_and_rejects_unknown_fields():
    parsed = parse_execution_budget(_limits(max_calls=2, max_total_tokens=100))
    assert parsed["schema"] == TASK_EXECUTION_BUDGET_SCHEMA
    assert parsed["limits"] == {"max_calls": 2, "max_total_tokens": 100}
    assert parsed["consumed"] == {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    assert parse_execution_budget(None) is None
    assert parse_execution_budget({}) is None
    with pytest.raises(TaskOverrideValidationError) as captured:
        parse_execution_budget(_limits(max_calls=1) | {"consumed": {"calls": 9}})
    assert captured.value.code == "workflow_execution_budget_invalid"
    with pytest.raises(TaskOverrideValidationError):
        parse_execution_budget({"limits": {"max_calls": -1}})
    with pytest.raises(TaskOverrideValidationError):
        parse_execution_budget({"limits": {"max_calls": True}})
    with pytest.raises(TaskOverrideValidationError):
        parse_execution_budget({"limits": {"max_calls": 1, "novel_tier": "pro"}})


def test_create_task_persists_execution_budget(
    tmp_path, monkeypatch,
):
    manager = _manager(tmp_path, monkeypatch)
    workflow_id = "wf-budget"
    manager.create_workflow({
        "workflow_id": workflow_id,
        "name": "Budget",
        "nodes": [],
        "edges": [],
    })
    created = manager.create_task(
        workflow_id,
        execution_budget=_limits(max_calls=4, max_output_tokens_per_call=16),
    )
    assert created["execution_budget"]["limits"]["max_calls"] == 4
    loaded = manager._load_task(workflow_id, created["task_id"])
    assert loaded.execution_budget["limits"]["max_output_tokens_per_call"] == 16
    assert loaded.execution_budget["consumed"]["calls"] == 0


def test_create_task_without_budget_does_not_change_snapshot(tmp_path, monkeypatch):
    manager = _manager(tmp_path, monkeypatch)
    workflow_id = "wf-budget-off"
    manager.create_workflow({
        "workflow_id": workflow_id,
        "name": "Off",
        "nodes": [],
        "edges": [],
    })
    created = manager.create_task(workflow_id)
    assert "execution_budget" not in created
    loaded = manager._load_task(workflow_id, created["task_id"])
    assert loaded.execution_budget is None


def test_fake_provider_integration_caps_output_and_reconciles_actual_usage():
    task = WorkflowTask(
        task_id="task-int",
        execution_budget=parse_execution_budget(
            _limits(max_calls=5, max_output_tokens_per_call=8, max_total_tokens=1000)
        ),
    )
    llm = FakeProvider(responses=[_usage_message(4, 2)])

    async def scenario():
        token = bind_task_execution_budget(task)
        try:
            wrap_llm_with_execution_budget(llm)
            result = await llm.ainvoke("hello")
            return result
        finally:
            reset_task_execution_budget(token)

    result = asyncio.run(scenario())
    assert result.content == "ok"
    assert llm.calls[0]["kwargs"]["max_tokens"] == 8
    assert llm.max_tokens == 32768
    assert task.execution_budget["consumed"]["calls"] == 1
    assert task.execution_budget["consumed"]["prompt_tokens"] == 4
    assert task.execution_budget["consumed"]["completion_tokens"] == 2
    assert task.execution_budget["consumed"]["total_tokens"] == 6


def test_call_only_budget_does_not_rewrite_model_output_cap():
    task = WorkflowTask(
        task_id="task-calls-only",
        execution_budget=parse_execution_budget(_limits(max_calls=3)),
    )
    llm = FakeProvider(responses=[_usage_message(2, 2)], max_tokens=111)

    asyncio.run(_bind_and_wrap(task, llm))

    assert llm.calls[0]["max_tokens"] == 111
    assert task.execution_budget["consumed"]["calls"] == 1
    assert task.execution_budget["consumed"]["completion_tokens"] == 2


def test_disabled_budget_does_not_change_fake_provider_behavior():
    task = WorkflowTask(task_id="task-off")
    llm = FakeProvider(responses=[_usage_message(9, 9)], max_tokens=111)

    asyncio.run(_bind_and_wrap(task, llm))

    assert llm.calls[0]["max_tokens"] == 111
    assert task.execution_budget is None


def test_unknown_usage_is_not_treated_as_free():
    task = WorkflowTask(
        task_id="task-unknown",
        execution_budget=parse_execution_budget(
            _limits(max_prompt_tokens=1000, max_completion_tokens=50)
        ),
    )
    llm = FakeProvider(responses=[AIMessage(content="no-usage")])

    asyncio.run(_bind_and_wrap(task, llm))

    consumed = task.execution_budget["consumed"]
    assert consumed["calls"] == 1
    assert consumed["prompt_tokens"] == estimate_provider_input("hello", {}, llm).tokens > 0
    assert consumed["completion_tokens"] == 50
    assert consumed["total_tokens"] == consumed["prompt_tokens"] + 50


def test_retry_still_counts_failed_unknown_usage(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("src.core.llm_client.asyncio.sleep", fake_sleep)
    task = WorkflowTask(
        task_id="task-retry",
        execution_budget=parse_execution_budget(_limits(
            max_calls=5,
            max_total_tokens=10_000,
            max_output_tokens_per_call=16,
        )),
    )
    error = APIConnectionError(
        request=Request("POST", "https://example.com/v1/chat/completions"),
    )
    llm = FakeProvider(
        errors=[error],
        responses=[_usage_message(3, 1)],
    )

    async def scenario():
        token = bind_task_execution_budget(task)
        try:
            wrap_llm_with_execution_budget(llm)
            _wrap_llm_with_retry(llm, {"max_retries": 1, "delays": [0]})
            return await llm.ainvoke("hello")
        finally:
            reset_task_execution_budget(token)

    result = asyncio.run(scenario())
    assert result.content == "ok"
    assert len(llm.calls) == 2
    assert sleeps == [0]
    consumed = task.execution_budget["consumed"]
    assert consumed["calls"] == 2
    assert consumed["prompt_tokens"] >= estimate_provider_input("hello", {}, llm).tokens + 3
    assert consumed["completion_tokens"] >= 1


def test_parallel_reservations_cannot_both_overspend():
    task = WorkflowTask(
        task_id="task-parallel",
        execution_budget=parse_execution_budget(
            _limits(max_total_tokens=12, max_output_tokens_per_call=4)
        ),
    )
    llm = FakeProvider(
        responses=[_usage_message(1, 1), _usage_message(1, 1)],
    )
    llm.block_until_release = True

    async def scenario():
        token = bind_task_execution_budget(task)
        try:
            wrap_llm_with_execution_budget(llm)
            first = asyncio.create_task(llm.ainvoke("hello"))
            await llm.in_call.wait()
            with pytest.raises(TaskExecutionBudgetExhaustedError):
                await llm.ainvoke("hello")
            llm.release.set()
            await first
        finally:
            reset_task_execution_budget(token)

    asyncio.run(scenario())
    assert task.execution_budget["consumed"]["calls"] == 1


def test_restart_and_resume_do_not_reset_limits_or_usage():
    original = WorkflowTask(
        task_id="task-restart",
        workflow_id="wf-restart",
        execution_budget=parse_execution_budget(_limits(max_calls=3, max_total_tokens=500)),
    )
    llm = FakeProvider(responses=[_usage_message(6, 2)])
    asyncio.run(_bind_and_wrap(original, llm))
    persisted = json.loads(json.dumps(original.to_dict()))
    restored = WorkflowTask.from_dict(persisted)
    assert restored.execution_budget["limits"]["max_calls"] == 3
    assert restored.execution_budget["consumed"]["calls"] == 1

    async def second_process():
        token = bind_task_execution_budget(restored)
        try:
            controller = WorkflowTaskExecutionBudget(restored.execution_budget)
            remaining_calls = controller.remaining("max_calls")
            llm2 = FakeProvider(responses=[_usage_message(1, 1)])
            wrap_llm_with_execution_budget(llm2)
            await llm2.ainvoke("next")
            return remaining_calls, restored.execution_budget["consumed"]["calls"]
        finally:
            reset_task_execution_budget(token)

    remaining_before, calls_after = asyncio.run(second_process())
    assert remaining_before == 2
    assert calls_after == 2

    retried_state = NodeExecutionState(
        node_id="writer",
        status="failed",
        error="timeout",
        attempt_count=1,
    )
    restored.node_states["writer"] = retried_state
    round_trip = WorkflowTask.from_dict(restored.to_dict())
    assert round_trip.execution_budget["consumed"]["calls"] == 2
    assert round_trip.execution_budget["limits"]["max_calls"] == 3


def test_in_flight_reservation_survives_crash_before_reconcile():
    snapshots: list[dict] = []

    async def persist():
        snapshots.append(json.loads(json.dumps(task.execution_budget)))

    task = WorkflowTask(
        task_id="task-crash",
        execution_budget=parse_execution_budget(
            _limits(max_completion_tokens=20, max_output_tokens_per_call=20)
        ),
    )
    llm = FakeProvider(errors=[RuntimeError("boom")])

    async def scenario():
        token = bind_task_execution_budget(task, persist=persist)
        try:
            wrap_llm_with_execution_budget(llm)
            with pytest.raises(RuntimeError):
                await llm.ainvoke("hello")
        finally:
            reset_task_execution_budget(token)

    asyncio.run(scenario())
    crashed = WorkflowTask.from_dict({
        "task_id": "task-crash",
        "execution_budget": snapshots[0],
    })
    assert crashed.execution_budget["consumed"]["calls"] == 1
    assert crashed.execution_budget["consumed"]["completion_tokens"] == 20


def test_budget_exhaustion_is_permanent_and_non_retryable():
    error = TaskExecutionBudgetExhaustedError("已用调用 1 达到上限 1")
    assert is_permanent_provider_error(error) is True
    node = WorkflowNode(id="writer", auto_retry_count=2)
    state = NodeExecutionState(status="failed", error=str(error))
    assert can_auto_retry(node, state) is False


def test_engine_integration_with_fake_provider_and_restart(
    tmp_path, monkeypatch,
):
    manager = _manager(tmp_path, monkeypatch)
    monkeypatch.setattr(llm_client_module, "create_llm", lambda **_kwargs: object())
    provider = FakeProvider(responses=[_usage_message(2, 1)])
    wrap_llm_with_execution_budget(provider)

    class _ProbeNode(BaseNodePlugin):
        node_type = "budget_probe"
        label = "probe"

        async def execute(self, ctx):
            try:
                await provider.ainvoke("hello")
            except TaskExecutionBudgetExhaustedError as exc:
                return NodeResult(status="failed", error=str(exc))
            return NodeResult(status="success", summary="ok")

    registry.register(_ProbeNode, owner="test-budget")
    try:
        workflow_id = "wf-budget-engine"
        manager.create_workflow({
            "workflow_id": workflow_id,
            "name": "Engine budget",
            "nodes": [{
                "id": "probe",
                "node_type": "budget_probe",
                "auto_retry_count": 3,
            }],
            "edges": [],
        })
        created = manager.create_task(
            workflow_id,
            execution_budget=_limits(max_calls=1, max_output_tokens_per_call=9),
        )

        async def run_until_idle(task_id: str):
            started = await manager.run_task(workflow_id, task_id)
            running = manager._running_tasks.get(task_id)
            if running is not None:
                await running
            return started

        result = asyncio.run(run_until_idle(created["task_id"]))
        assert result.get("success") is True
        live = manager._load_task(workflow_id, created["task_id"])
        assert live.status == "completed"
        assert live.execution_budget["consumed"]["calls"] == 1
        assert provider.calls[0]["kwargs"]["max_tokens"] == 9

        restored = WorkflowTask.from_dict(json.loads(json.dumps(live.to_dict())))
        assert restored.execution_budget["consumed"]["calls"] == 1

        created_blocked = manager.create_task(
            workflow_id,
            execution_budget=_limits(max_calls=0),
        )
        blocked = asyncio.run(run_until_idle(created_blocked["task_id"]))
        assert blocked.get("success") is True
        failed = manager._load_task(workflow_id, created_blocked["task_id"])
        assert failed.status == "failed"
        assert failed.status != "retry_waiting"
        assert "[task_execution_budget_exhausted]" in failed.node_states["probe"].error
    finally:
        registry.unregister_owner("test-budget")


def test_seed_empty_context_keeps_shared_budget_controller():
    task = WorkflowTask(
        task_id="task-ctx",
        execution_budget=parse_execution_budget(_limits(max_calls=2)),
    )
    llm = FakeProvider(responses=[_usage_message(1, 1)])

    async def run():
        import contextvars
        token = bind_task_execution_budget(task)
        try:
            wrap_llm_with_execution_budget(llm)
            clean = contextvars.Context()
            seed_execution_budget_context(clean)
            await asyncio.create_task(llm.ainvoke("hello"), context=clean)
        finally:
            reset_task_execution_budget(token)

    asyncio.run(run())
    assert task.execution_budget["consumed"]["calls"] == 1


def test_extract_provider_usage_keeps_missing_fields_unknown():
    observed = extract_provider_usage(AIMessage(content="x"))
    assert observed.prompt_known is False
    assert observed.completion_known is False
    complete = extract_provider_usage(_usage_message(10, 4))
    assert complete.prompt_tokens == 10
    assert complete.completion_tokens == 4
    assert complete.total_tokens == 14
