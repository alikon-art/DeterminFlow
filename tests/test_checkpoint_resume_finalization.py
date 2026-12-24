"""Resume must wait out the failed-save cleanup window without dropping guards."""
from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace

import pytest

import src.agent.checkpoint_turns as checkpoint_turns
import src.workflow.checkpoint_recovery as checkpoint_recovery
from src.workflow.definition import WorkflowDef
from src.workflow.executor_protocol import ExecutorIdentity
from tests.test_workflow_task_recovery import _manager, _save_task


class _Session:
    def __init__(self, *, invocation_active: bool) -> None:
        self.session_id = "session-old"
        self.workflow_id = "wf-retry"
        self.task_id = "task-retry"
        self.node_id = "writer"
        self.invocation_active = invocation_active


def _bind(manager, session: _Session | None) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    async def run_task(workflow_id: str, task_id: str):
        calls.append((workflow_id, task_id))
        return {"success": True, "workflow_id": workflow_id, "task_id": task_id}

    manager.run_task = run_task
    if session is not None:
        manager._session_manager.get_session = (
            lambda session_id: session if session_id == session.session_id else None
        )
    return calls


def _pause_after_failed_save(monkeypatch):
    """Stop inside the real persist path after failed is on disk and before pop."""
    saved = asyncio.Event()
    release = asyncio.Event()
    original = checkpoint_turns.acknowledge_workflow_results

    async def paused(session_manager, task_data):
        saved.set()
        await release.wait()
        return await original(session_manager, task_data)

    monkeypatch.setattr(checkpoint_turns, "acknowledge_workflow_results", paused)
    return saved, release


def _watch_runner_wait(monkeypatch, runner: asyncio.Task):
    seen = asyncio.Event()
    timeouts: list[float | None] = []
    original = asyncio.wait

    async def wait(aws, *args, **kwargs):
        if runner in set(aws):
            timeouts.append(kwargs.get("timeout"))
            seen.set()
        return await original(aws, *args, **kwargs)

    monkeypatch.setattr(asyncio, "wait", wait)
    return seen, timeouts


async def _until(task: asyncio.Task, seen: asyncio.Event) -> None:
    for _ in range(100):
        if task.done() or seen.is_set():
            return
        await asyncio.sleep(0)
    raise AssertionError("resume did not finish or wait for the failed runner")


def _start(manager, task, execute) -> asyncio.Task:
    manager._engine.execute_task = execute
    runner = asyncio.create_task(manager._run_task_coroutine(
        task.workflow_id,
        task.task_id,
        WorkflowDef.from_dict(task.snapshot_definition),
        task,
        None,
    ))
    manager._running_tasks[task.task_id] = runner
    return runner


async def _close(release: asyncio.Event, runner: asyncio.Task | None, resume: asyncio.Task | None) -> None:
    release.set()
    if runner is not None and not runner.done():
        await runner
    if resume is not None and not resume.done():
        resume.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await resume


async def _mark_failed(definition, task, from_node_id=None, pre_created_session_id=None):
    task.status = "failed"
    task.completed_at = "2026-10-18T00:00:00+00:00"
    return task


@pytest.mark.parametrize("invocation_active", [False, True])
def test_failed_persist_window_waits_for_runner_cleanup(tmp_path, monkeypatch, invocation_active):
    async def scenario():
        manager = _manager(tmp_path, monkeypatch)
        session = _Session(invocation_active=invocation_active)
        async def refresh_input_receipts():
            return None
        async def refresh_checkpoint_projection():
            return SimpleNamespace(next=("llm",))
        session.refresh_input_receipts = refresh_input_receipts
        session.latest_input_not_received_error = lambda: None
        session.refresh_checkpoint_projection = refresh_checkpoint_projection
        session.checkpoint_recovery_info = lambda snapshot: {"unknown_tool_calls": []}
        monkeypatch.setattr(checkpoint_recovery, "checkpointed_session", lambda sid: session)
        calls = _bind(manager, session)
        saved, release = _pause_after_failed_save(monkeypatch)
        task = _save_task(manager, task_status="running")
        runner = _start(manager, task, _mark_failed)
        resume = None
        try:
            await asyncio.wait_for(saved.wait(), timeout=5)
            failed = manager._load_task(task.workflow_id, task.task_id)
            assert failed is not None and failed.status == "failed"
            assert not runner.done()
            assert manager._running_tasks[task.task_id] is runner
            seen, timeouts = _watch_runner_wait(monkeypatch, runner)
            resume = asyncio.create_task(manager.resume_checkpoint_session(
                task.workflow_id, task.task_id, "writer", session.session_id,
            ))
            await _until(resume, seen)
            assert seen.is_set()
            assert timeouts == [5]
            assert not resume.done()
            assert manager._running_tasks[task.task_id] is runner
            release.set()
            result = await resume
            if invocation_active:
                assert result == {"success": False, "error": "task_running"}
                assert calls == []
            else:
                assert result["success"] and result["session_id"] == session.session_id
                assert calls == [(task.workflow_id, task.task_id)]
                restored = manager._load_task(task.workflow_id, task.task_id)
                assert restored.status == "resume_pending"
                assert restored.node_states["writer"].session_id == session.session_id
            assert session.invocation_active is invocation_active
            assert runner.done() and not runner.cancelled()
            assert task.task_id not in manager._running_tasks
        finally:
            await _close(release, runner, resume)

    asyncio.run(scenario())


@pytest.mark.parametrize("task_status", ["running", "retry_waiting"])
def test_live_non_failed_runner_returns_task_running_without_waiting(
    tmp_path, monkeypatch, task_status,
):
    async def scenario():
        manager = _manager(tmp_path, monkeypatch)
        calls = _bind(manager, None)
        started, release = asyncio.Event(), asyncio.Event()

        async def execute(definition, task, from_node_id=None, pre_created_session_id=None):
            started.set()
            await release.wait()
            task.status = "failed"
            task.completed_at = "2026-10-18T00:00:00+00:00"
            return task

        task = _save_task(manager, task_status=task_status)
        runner = _start(manager, task, execute)
        resume = None
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            seen, _timeouts = _watch_runner_wait(monkeypatch, runner)
            resume = asyncio.create_task(manager.resume_checkpoint_session(
                task.workflow_id, task.task_id, "writer", "session-old",
            ))
            await _until(resume, seen)
            assert resume.done()
            assert not seen.is_set()
            assert resume.result() == {"success": False, "error": "task_running"}
            assert not runner.done() and not runner.cancelled()
            current = manager._load_task(task.workflow_id, task.task_id)
            assert current is not None and current.status == task_status
            assert calls == []
        finally:
            await _close(release, runner, resume)

    asyncio.run(scenario())


def test_cancelling_resume_does_not_cancel_failed_runner(tmp_path, monkeypatch):
    async def scenario():
        manager = _manager(tmp_path, monkeypatch)
        _bind(manager, _Session(invocation_active=False))
        saved, release = _pause_after_failed_save(monkeypatch)
        task = _save_task(manager, task_status="running")
        runner = _start(manager, task, _mark_failed)
        resume = None
        try:
            await asyncio.wait_for(saved.wait(), timeout=5)
            seen, _timeouts = _watch_runner_wait(monkeypatch, runner)
            resume = asyncio.create_task(manager.resume_checkpoint_session(
                task.workflow_id, task.task_id, "writer", "session-old",
            ))
            await _until(resume, seen)
            assert seen.is_set() and not resume.done()
            resume.cancel()
            with pytest.raises(asyncio.CancelledError):
                await resume
            await asyncio.sleep(0)
            assert not runner.cancelled() and not runner.done()
            assert manager._running_tasks[task.task_id] is runner
            release.set()
            await runner
            assert runner.done() and not runner.cancelled()
            assert task.task_id not in manager._running_tasks
        finally:
            await _close(release, runner, resume)

    asyncio.run(scenario())


def test_failed_runner_drain_timeout_keeps_task_running(tmp_path, monkeypatch):
    async def scenario():
        default_timeout = getattr(
            checkpoint_recovery, "FAILED_RUNNER_DRAIN_TIMEOUT_SECONDS", None,
        )
        monkeypatch.setattr(
            checkpoint_recovery,
            "FAILED_RUNNER_DRAIN_TIMEOUT_SECONDS",
            0,
            raising=False,
        )
        manager = _manager(tmp_path, monkeypatch)
        calls = _bind(manager, _Session(invocation_active=False))
        saved, release = _pause_after_failed_save(monkeypatch)
        task = _save_task(manager, task_status="running")
        runner = _start(manager, task, _mark_failed)
        resume = None
        try:
            await asyncio.wait_for(saved.wait(), timeout=5)
            seen, timeouts = _watch_runner_wait(monkeypatch, runner)
            resume = asyncio.create_task(manager.resume_checkpoint_session(
                task.workflow_id, task.task_id, "writer", "session-old",
            ))
            result = await resume
            assert seen.is_set()
            assert timeouts == [0]
            assert default_timeout == 5
            assert result == {"success": False, "error": "task_running"}
            assert not runner.done() and not runner.cancelled()
            assert manager._running_tasks[task.task_id] is runner
            assert calls == []
        finally:
            await _close(release, runner, resume)

    asyncio.run(scenario())


def test_invocation_active_session_rejects_without_starting_run(tmp_path, monkeypatch):
    async def scenario():
        manager = _manager(tmp_path, monkeypatch)
        session = _Session(invocation_active=True)
        calls = _bind(manager, session)
        task = _save_task(manager, task_status="failed")
        result = await manager.resume_checkpoint_session(
            task.workflow_id, task.task_id, "writer", session.session_id,
        )
        assert result == {"success": False, "error": "task_running"}
        assert session.invocation_active is True
        assert calls == []
        assert manager._running_tasks == {}

    asyncio.run(scenario())


def test_failed_runner_drain_rereads_task_ownership(tmp_path, monkeypatch):
    async def scenario():
        manager = _manager(tmp_path, monkeypatch)
        calls = _bind(manager, None)
        manager.set_local_executor_identity(ExecutorIdentity("workflow-executor-0", "epoch-1"))
        saved, release = _pause_after_failed_save(monkeypatch)
        task = _save_task(manager, task_status="running")
        task.executor_id = "workflow-executor-0"
        task.executor_epoch = "epoch-1"
        manager._save_task(task)
        runner = _start(manager, task, _mark_failed)
        resume = None
        try:
            await asyncio.wait_for(saved.wait(), timeout=5)
            seen, _timeouts = _watch_runner_wait(monkeypatch, runner)
            resume = asyncio.create_task(manager.resume_checkpoint_session(
                task.workflow_id, task.task_id, "writer", "session-old",
            ))
            await _until(resume, seen)
            assert seen.is_set() and not resume.done()
            current = manager._load_task(task.workflow_id, task.task_id)
            assert current is not None and current.status == "failed"
            current.executor_epoch = "epoch-2"
            manager._save_task(current)
            release.set()
            result = await resume
            assert result["success"] is False
            assert result["error"] == "executor_epoch_stale"
            assert calls == []
            assert runner.done() and not runner.cancelled()
            assert task.task_id not in manager._running_tasks
        finally:
            await _close(release, runner, resume)

    asyncio.run(scenario())
