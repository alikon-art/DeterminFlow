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
