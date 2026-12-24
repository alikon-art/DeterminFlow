"""Startup never retries or skips input interrupted outside the native graph."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

import src.agent.session as session_module
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.session import AgentSession
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_workflow_task_recovery import _manager


def test_crash_fixture_publishes_only_complete_session_identity(monkeypatch, tmp_path):
    from tests.workflow_receipt_crash_process import publish_ready

    write_text = Path.write_text

    def partial_write(path, content):
        write_text(path, content[:2])
        assert not (tmp_path / "workflow-paused").exists()
        return write_text(path, content)

    monkeypatch.setattr(Path, "write_text", partial_write)
    publish_ready(tmp_path, "fixture-session")
    assert (tmp_path / "workflow-paused").read_text() == "fixture-session"
    assert not (tmp_path / "workflow-paused.tmp").exists()


def kill_workflow(path, backend, nested, boundary):
    path.mkdir()
    child = subprocess.Popen([
        sys.executable, str(Path(__file__).with_name("workflow_receipt_crash_process.py")),
        backend, str(path), str(nested).lower(), boundary,
    ], env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 30
        marker = path / "workflow-paused"
        while not marker.exists():
            if child.poll() is not None:
                output, errors = child.communicate()
                pytest.fail(f"workflow fixture exited: {output.decode()} {errors.decode()}")
            assert time.monotonic() < deadline, "workflow did not reach input boundary"
            time.sleep(.02)
        session_id = marker.read_text()
        child.send_signal(signal.SIGKILL)
        child.communicate(timeout=5)
        assert child.returncode == -signal.SIGKILL and not (path / "model-called").exists()
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=5)
    return session_id


# The unavailable row first proves the outage leaves preparing input intact,
# then restores the saver and executes the complete unreceived path below.
@pytest.mark.parametrize("backend,nested,proof", [
    ("sqlite", False, "received"),
    ("sqlite", True, "unavailable"),
    ("sqlite", False, "unavailable"),
    ("sqlite", True, "received"),
])
def test_real_workflow_sigkill_startup_preserves_receipt_and_blocks_automatic_dispatch(monkeypatch, tmp_path, backend, nested, proof):
    async def scenario():
        path = tmp_path / "workflow"
        session_id = kill_workflow(path, backend, nested, "input" if proof == "received" else "preparing")
        async with native_saver(backend, path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", path)
            manager = _manager(path, monkeypatch)
            task = manager._load_task("receipt-workflow", "receipt-task")
            original = deepcopy(task)
            task_path = manager._get_task_path(task.workflow_id, task.task_id)
            before = task_path.read_bytes()
            session = AgentSession.load(session_id)
            message_id = session.record[-1]["id"]
            assert session.record[-1]["input_receipt"]["state"] == "preparing"
            calls = []

            async def no_dispatch(*arguments, **kwargs):
                calls.append((arguments, kwargs))
                return {"success": True}

            monkeypatch.setattr(manager, "run_task", no_dispatch)
            storage = sys.modules["src.agent.checkpoint_storage"]
            available = storage.require_checkpoint_available
            if proof == "unavailable":
                async def unavailable():
                    raise CheckpointUnavailableError()

                monkeypatch.setattr(storage, "require_checkpoint_available", unavailable)
                with pytest.raises(CheckpointUnavailableError):
                    await manager.resume_checkpoint_session(task.workflow_id, task.task_id, "writer", session_id)
                summary = await manager.recover_workflow_tasks()
                assert summary["errors"] == 1 and calls == [] and not manager._retry_timers
                assert task_path.read_bytes() == before
                assert AgentSession.load(session_id).record[-1]["input_receipt"]["state"] == "preparing"
                monkeypatch.setattr(storage, "require_checkpoint_available", available)
            if proof != "received":
                result = await manager.resume_checkpoint_session(task.workflow_id, task.task_id, "writer", session_id)
                assert result["error"] == "input_not_received" and result["message_id"] == message_id
                assert not result["success"] and calls == [] and task_path.read_bytes() == before
            summary = await manager.recover_workflow_tasks()
            assert summary["failed"] == 1 and summary["errors"] == 0 and calls == []
            failed = manager._load_task(task.workflow_id, task.task_id)
            assert failed.status == "failed" and not manager._retry_timers
            state = failed.node_states["subflow" if nested else "writer"]
            assert state.status == "failed" and state.automatic_retry_count == 0 and state.attempt_count == 1
            expected = "checkpoint_resume_required:" if proof == "received" else "input_not_received:"
            assert state.error.startswith(expected)
            if nested:
                assert state.child_states["done"] == original.node_states["subflow"].child_states["done"]
                state = state.child_states["writer"]
                assert state.status == "failed" and state.error.startswith(expected)
            assert state.session_id == session_id and state.automatic_retry_count == 0
            if proof != "received":
                assert message_id in state.error
            loaded = AgentSession.load(session_id)
            assert loaded.record[-1]["input_receipt"]["state"] == ("received" if proof == "received" else "not_received")
            assert not (path / "model-called").exists()
            await manager.shutdown_task_recovery()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("recovery", ["gate", "startup"])
def test_newly_rejected_child_gate_preserves_approval_and_terminal_sibling_metadata(monkeypatch, tmp_path, backend, recovery):
    from src.workflow.input_receipt_recovery import reject_unreceived_preparation
    from src.workflow.runtime_models import NodeExecutionState

    async def scenario():
        path = tmp_path / "siblings"
        session_id = kill_workflow(path, backend, True, "preparing")
        async with native_saver(backend, path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", path)
            manager = _manager(path, monkeypatch)
            task = manager._load_task("receipt-workflow", "receipt-task")
            parent = task.node_states["subflow"]
            approval = NodeExecutionState(node_id="approval", status="waiting_approval", session_id="approval-session",
                                          summary="approval summary", attempt_count=2,
                                          rejection_history=[{"reason": "preserved"}], outputs={"draft": "kept"})
            parent.child_states["approval"] = approval
            terminal_before = deepcopy(parent.child_states["done"])
            approval_before = deepcopy(approval)
            if recovery == "gate":
                await reject_unreceived_preparation(manager, task)
            else:
                manager._save_task(task)
                calls = []

                async def no_dispatch(*args, **kwargs):
                    calls.append((args, kwargs))
                    return {"success": True}

                monkeypatch.setattr(manager, "run_task", no_dispatch)
                summary = await manager.recover_workflow_tasks()
                assert summary["failed"] == 1 and summary["errors"] == 0
                assert not calls and not manager._retry_timers
                assert not manager._engine._pending_approvals
                task = manager._load_task(task.workflow_id, task.task_id)
                assert task.status == "failed"
            parent = task.node_states["subflow"]
            assert parent.status == "failed" and parent.error.startswith("input_not_received:")
            assert parent.child_states["writer"].session_id == session_id
            assert parent.child_states["approval"] == approval_before
            assert parent.child_states["done"] == terminal_before
    asyncio.run(scenario())
