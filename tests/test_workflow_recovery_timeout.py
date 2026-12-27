from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.workflow.executor_client as executor_client_module
from src.workflow.executor_client import WorkflowExecutorClient


REPO_ROOT = Path(__file__).parents[1]


def test_executor_recovery_timeout_config_is_strict_and_prefixed() -> None:
    environment = os.environ.copy()
    environment["DETERMINFLOW_WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS"] = "240"
    valid = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from src.config import "
                "WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS; "
                "print(WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS)"
            ),
        ],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert valid.returncode == 0
    assert valid.stdout.strip() == "240"

    environment["DETERMINFLOW_WORKFLOW_EXECUTOR_RECOVERY_TIMEOUT_SECONDS"] = "10"
    invalid = subprocess.run(
        [sys.executable, "-c", "import src.config"],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )

    assert invalid.returncode != 0
    assert "必须在 30 到 900 秒之间" in invalid.stderr


def test_client_can_extend_only_one_recovery_request_timeout(monkeypatch) -> None:
    client = WorkflowExecutorClient.__new__(WorkflowExecutorClient)
    timeouts = []

    monkeypatch.setattr(executor_client_module, "RPC_TIMEOUT_SECONDS", 0.01)

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()

        async def blocked_call(_operation, _arguments):
            entered.set()
            await release.wait()
            return {"result": "ok"}

        async def observe_timeout(awaitable, timeout):
            timeouts.append(timeout)
            # The override value is checked directly below; its successful
            # event handshake has a harness bound, without a 30ms timing race.
            bound = 5 if len(timeouts) == 2 else timeout
            return await asyncio.wait_for(awaitable, timeout=bound)

        monkeypatch.setattr(client, "_call", blocked_call)
        monkeypatch.setattr(executor_client_module, "asyncio", SimpleNamespace(
            wait_for=observe_timeout, TimeoutError=asyncio.TimeoutError))
        with pytest.raises(executor_client_module.ExecutorUnavailable, match="timed out"):
            await client.call("recover_owned_tasks")
        assert entered.is_set() and not release.is_set()
        entered.clear()
        extended = asyncio.create_task(client.call("recover_owned_tasks", request_timeout_seconds=0.1))
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert not extended.done()
        release.set()
        assert await extended == {"result": "ok"}
        release.clear()
        with pytest.raises(executor_client_module.ExecutorUnavailable, match="timed out"):
            await client.call("recover_owned_tasks")

    asyncio.run(scenario())
    assert timeouts == [0.01, 0.1, 0.01]


def _read_startup_timeout(environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from src.config import WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS; "
                "print(WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS)"
            ),
        ],
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def test_executor_startup_timeout_config_is_strict_and_prefixed() -> None:
    name = "DETERMINFLOW_WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS"
    environment = os.environ.copy()
    environment.pop(name, None)
    default = _read_startup_timeout(environment)
    assert default.returncode == 0, default.stderr
    assert default.stdout.strip() == "300"

    for accepted in ("30", "900"):
        valid = _read_startup_timeout({**environment, name: accepted})
        assert valid.returncode == 0, valid.stderr
        assert valid.stdout.strip() == accepted

    for rejected in ("29", "901"):
        invalid = _read_startup_timeout({**environment, name: rejected})
        assert invalid.returncode != 0
        assert "WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS 必须在 30 到 900 秒之间" in invalid.stderr


def test_pool_applies_startup_timeout_to_members_but_not_retired_leases(
    tmp_path, monkeypatch,
) -> None:
    from src.workflow import executor_pool

    member_timeouts = {}
    lease_timeouts = []

    class RecordingLease:
        def __init__(self, _path):
            pass

        def acquire(self, timeout):
            lease_timeouts.append(timeout)

        def release(self):
            pass

    class RecordingSupervisor:
        def __init__(self, *, executor_id, startup_timeout, **_options):
            member_timeouts[executor_id] = startup_timeout

        async def start(self):
            pass

        async def stop(self):
            pass

    monkeypatch.setattr(executor_pool, "ExecutorProcessLease", RecordingLease)
    monkeypatch.setattr(executor_pool, "WorkflowExecutorSupervisor", RecordingSupervisor)
    executor_pool._save_pool_state(tmp_path, executor_pool.executor_ids(3))

    async def scenario():
        pool = executor_pool.WorkflowExecutorPool(2, data_dir=tmp_path, startup_timeout=300)
        await pool.start()
        await pool.stop()

    asyncio.run(scenario())
    assert member_timeouts == {"workflow-executor-0": 300, "workflow-executor-1": 300}
    assert lease_timeouts == [60.0]
