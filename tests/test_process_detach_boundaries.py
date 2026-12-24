"""A-12 observed limits for children that deliberately leave their call's PGID.

Detached children are test-owned and explicitly reaped after measuring what the
product paths leave running. No production cleanup mechanism is added here.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import shlex
import signal
import sys
import time
from types import SimpleNamespace

import pytest

import src.config as config
from src.core.process_groups import process_identity
from src.session.context import set_session_context
from src.tools.coding_tools import _execute_command
from src.workflow.manager import WorkflowManager
from test_owned_process_cleanup import tree_rows, wait_until
from test_workflow_process_cleanup import ScriptOnlySessions, _harness


FIXTURE = Path(__file__).with_name("process_tree_fixture.py")
pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process group/session boundaries")


def detached_source(mode, root_expression):
    options = {"process_group": 0} if mode == "setpgid" else {"start_new_session": True}
    return (
        "import json, os, subprocess, sys, time\nfrom pathlib import Path\n"
        f"root = {root_expression}\nroot.mkdir(parents=True, exist_ok=True)\n"
        "row = dict(pid=os.getpid(), ppid=os.getppid(), pgid=os.getpgrp(), sid=os.getsid(0))\n"
        "(root / 'pids').write_text(json.dumps(row) + '\\n')\n"
        f"command = [sys.executable, {str(FIXTURE)!r}, '--pid-file', str(root / 'pids'), "
        "'--release', str(root / 'release'), '--depth', '2', '--ignore-term']\n"
        f"subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, "
        f"stderr=subprocess.DEVNULL, **{options!r})\n"
        "while not (root / 'release').exists():\n    time.sleep(0.05)\n"
        "sys.stdout.write('<script_out>released</script_out>\\n')\n"
    )


async def ready(root, mode, expected_sid):
    await wait_until(lambda: len(tree_rows(root / "pids")) == 4, timeout=90)
    rows = tree_rows(root / "pids")
    identities = [process_identity(row["pid"]) for row in rows]
    assert all(identities) and len(live(identities)) == 4
    assert rows[0]["sid"] == expected_sid
    assert len({row["pgid"] for row in rows[1:]}) == 1
    assert rows[1]["pgid"] == rows[1]["pid"] != rows[0]["pgid"]
    assert {row["sid"] for row in rows[1:]} == {
        expected_sid if mode == "setpgid" else rows[1]["pid"]
    }
    return identities


def live(identities):
    return [owner for owner in identities
            if (current := process_identity(owner.pid)) and current.started == owner.started and not current.zombie]


def record(path, mode, identities, elapsed, **extra):
    event = {"case": "detach-boundary", "platform": sys.platform, "path": path, "detach": mode,
             "elapsed_seconds": round(elapsed, 3), "parent_running": len(live(identities[:1])),
             "escaped_running": len(live(identities[1:])),
             "observed_processes": len(identities),
             "zombies_after": sum(bool((current := process_identity(owner.pid))
                                       and current.started == owner.started and current.zombie)
                                  for owner in identities),
             "same_sid": identities[0].session_id == identities[1].session_id, **extra}
    target = os.environ.get("A12_EVIDENCE_PATH")
    if target:
        with open(target, "a") as output:
            output.write(json.dumps(event) + "\n")
    return event


async def cleanup_fixture(root, identities, mode, path):
    started = time.monotonic()
    root.mkdir(parents=True, exist_ok=True)
    (root / "release").touch()
    if not identities:
        identities = [current for row in tree_rows(root / "pids")
                      if (current := process_identity(row["pid"]))
                      and current.group_id == row["pgid"] and current.session_id == row["sid"]]
    # Only signal captured fixture identities, never an unrelated group or SID.
    for owner in live(identities):
        try:
            os.kill(owner.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    await wait_until(lambda: not live(identities), timeout=15)
    if identities:
        record(path + ":fixture-cleanup", mode, identities, time.monotonic() - started)


def install(manager, runtime, mode):
    workflow_id = "a12-detach-" + mode
    _harness.install_script_workflow(
        manager, runtime, workflow_id=workflow_id, script_name="hold", timeout="180",
        source=detached_source(mode, "Path(os.environ['DETERMINFLOW_HOLD_DIR']) / os.environ['TASK_ID']"),
    )
    return workflow_id


@pytest.mark.parametrize("mode", ["setpgid", "setsid"])
def test_inline_task_stop_leaves_deliberately_detached_children(tmp_path, monkeypatch, mode):
    import src.core.llm_client as llm_client
    monkeypatch.setattr(llm_client, "create_llm", lambda **_kwargs: None)
    runtime = _harness.isolate_executor_runtime(tmp_path, monkeypatch)
    async def scenario():
        manager = WorkflowManager(ScriptOnlySessions())
        workflow_id = install(manager, runtime, mode)
        task_id = manager.create_task(workflow_id)["task_id"]
        root = runtime.hold_dir / task_id
        identities = []
        try:
            assert (await manager.run_task(workflow_id, task_id))["success"]
            identities = await ready(root, mode, os.getsid(0))
            started = time.monotonic()
            assert (await manager.stop_task(workflow_id, task_id))["success"]
            event = record("inline:Task.stop", mode, identities, time.monotonic() - started)
            assert event["parent_running"] == 0 and event["escaped_running"] == 3
            assert event["elapsed_seconds"] <= 15
        finally:
            try:
                await manager.stop_task(workflow_id, task_id)
            finally:
                await cleanup_fixture(root, identities, mode, "inline:Task.stop")
    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["setpgid", "setsid"])
@pytest.mark.parametrize("stop", ["cancel", "abort", "timeout"])
def test_command_stop_leaves_deliberately_detached_children(tmp_path, monkeypatch, mode, stop):
    import src.core.execution.local as local_execution
    monkeypatch.setattr(config, "CODING_CMD_MODE", "allow_all")
    async def scenario():
        root = tmp_path / "tree"
        script = tmp_path / "entry.py"
        script.write_text(detached_source(mode, f"Path({str(root)!r})"))
        session = SimpleNamespace(_abort_requested=False)
        set_session_context(workspace_path=str(tmp_path), session_id="synthetic", session=session)
        armed = asyncio.Event()
        if stop == "timeout":
            original = local_execution.communicate_owned_process
            async def timeout_after_fixture_ready(process, **arguments):
                await wait_until(lambda: len(tree_rows(root / "pids")) == 4, timeout=90)
                armed.set()
                return await original(process, **{**arguments, "timeout": 0.1})
            monkeypatch.setattr(local_execution, "communicate_owned_process", timeout_after_fixture_ready)
        work = asyncio.create_task(_execute_command(shlex.join([sys.executable, str(script)])))
        identities = []
        try:
            identities = await ready(root, mode, os.getsid(0))
            started = time.monotonic()
            if stop == "cancel":
                work.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await work
            else:
                if stop == "abort":
                    session._abort_requested = True
                else:
                    await armed.wait()
                result = json.loads(await work)
                assert result["exit_code"] == -1
                assert ("超时" if stop == "timeout" else "取消") in result["error"]
            event = record("execute_command:" + stop, mode, identities, time.monotonic() - started)
            assert event["parent_running"] == 0 and event["escaped_running"] == 3
            assert event["elapsed_seconds"] <= 15
        finally:
            if not work.done():
                work.cancel()
            await asyncio.gather(work, return_exceptions=True)
            await cleanup_fixture(root, identities, mode, "execute_command:" + stop)
    asyncio.run(scenario())


# Real process groups and sessions exercise kernel cleanup during shutdown and
# SIGKILL.
@pytest.mark.slow
@pytest.mark.parametrize("exit_mode", ["SIGKILL", "shutdown"])
def test_executor_exit_reaps_changed_group_but_not_changed_session(tmp_path, monkeypatch, exit_mode):
    runtime = _harness.isolate_executor_runtime(tmp_path, monkeypatch)
    monkeypatch.setenv("DETERMINFLOW_MODELS_CONFIG_FILE", str(runtime.config_dir / "models_config.json"))
    async def scenario():
        manager = _harness.controller_manager()
        pool = None
        fixtures = {}
        try:
            pool = await _harness.start_real_pool(runtime, executor_count=1)
            manager.attach_execution_delegate(pool)
            executor_id = pool.executor_ids[0]
            supervisor = pool.supervisor_for(executor_id)
            process = supervisor._process
            old_sid = process.pid
            for mode in ("setpgid", "setsid"):
                workflow_id = install(manager, runtime, mode)
                task_id = manager.create_task(workflow_id)["task_id"]
                root = runtime.hold_dir / task_id
                fixtures[mode] = (root, [])
                assert (await manager.run_task(workflow_id, task_id))["success"]
                identities = await ready(root, mode, old_sid)
                fixtures[mode] = (root, identities)
                started = time.monotonic()
                assert (await manager.stop_task(workflow_id, task_id))["success"]
                event = record("process:Task.stop", mode, identities, time.monotonic() - started)
                assert event["parent_running"] == 0 and event["escaped_running"] == 3
            fallback_signals = []
            if exit_mode == "shutdown":
                for name in ("terminate", "kill"):
                    original = getattr(process, name)
                    def observe(*args, _name=name, _original=original, **kwargs):
                        fallback_signals.append(_name)
                        return _original(*args, **kwargs)
                    monkeypatch.setattr(process, name, observe)
            started = time.monotonic()
            if exit_mode == "SIGKILL":
                os.kill(old_sid, signal.SIGKILL)
                await wait_until(lambda: not live(fixtures["setpgid"][1]), timeout=15)
            else:
                await pool.stop()
                assert process.returncode == 0 and fallback_signals == []
            elapsed = time.monotonic() - started
            for mode, (_root, identities) in fixtures.items():
                event = record("Executor:" + exit_mode, mode, identities, elapsed,
                               executor_exit_code=process.returncode, fallback_signals=fallback_signals)
                assert event["parent_running"] == 0
                assert event["escaped_running"] == (0 if mode == "setpgid" else 3)
            assert elapsed <= 15
            if exit_mode == "SIGKILL":
                await wait_until(lambda: supervisor.is_ready and pool.member_pids[executor_id] != old_sid, timeout=60)
        finally:
            try:
                if pool:
                    await pool.stop()
            finally:
                for mode, (root, identities) in fixtures.items():
                    await cleanup_fixture(root, identities, mode, "Executor:" + exit_mode)
    asyncio.run(scenario())
