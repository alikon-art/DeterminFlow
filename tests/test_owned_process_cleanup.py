"""A-12 real POSIX trees, command cancellation, and PID ownership races."""
from __future__ import annotations

import asyncio
from dataclasses import replace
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
from src.core.process_groups import (
    ProcessIdentity, communicate_owned_process, process_identity, process_snapshot,
    spawn_owned_process, terminate_process_tree, terminate_session,
)
from src.session.context import set_session_context
from src.tools.coding_tools import _execute_command


pytestmark = pytest.mark.skipif(os.name == "nt", reason="Linux/macOS process ownership")
FIXTURE = Path(__file__).with_name("process_tree_fixture.py")


async def wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("Synthetic process condition timed out")


def tree_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def running(rows):
    return [row["pid"] for row in rows if (info := process_identity(row["pid"])) and not info.zombie]


def evidence(name, elapsed, rows, **extra):
    record = {"case": name, "platform": sys.platform, "elapsed_seconds": round(elapsed, 3),
              "observed_processes": len(rows), "running_after": len(running(rows)),
              "zombies_after": sum(bool((info := process_identity(row["pid"])) and info.zombie) for row in rows),
              **extra}
    path = os.environ.get("A12_EVIDENCE_PATH")
    if path:
        with open(path, "a") as output:
            output.write(json.dumps(record) + "\n")
    assert record["running_after"] == 0
    assert elapsed <= 15.0


def fixture_command(tmp_path, *options):
    return [sys.executable, str(FIXTURE), "--pid-file", str(tmp_path / "pids"),
            "--release", str(tmp_path / "release"), *options]


def test_native_process_metadata_matches_own_group_and_session():
    info = process_identity(os.getpid())
    assert info and not info.zombie and info.started > 0
    assert info.group_id == os.getpgrp() and info.session_id == os.getsid(0)
    assert info in process_snapshot()


# TERM-resistant descendants must survive the real five-second grace period.
@pytest.mark.parametrize("ignore_term,parent_exits", [
    (False, False),
    pytest.param(True, False, marks=pytest.mark.slow),
    pytest.param(True, True, marks=pytest.mark.slow),
])
def test_deep_tree_cleanup_works_without_ps_even_when_parent_exited(tmp_path, ignore_term, parent_exits):
    async def scenario():
        options = (["--ignore-term"] if ignore_term else []) + (["--parent-exits"] if parent_exits else [])
        environment = {**os.environ, "PATH": str(tmp_path / "no-executables")}
        process = await spawn_owned_process(*fixture_command(tmp_path, *options), env=environment,
                                           stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        communication = asyncio.create_task(communicate_owned_process(process, timeout=60))
        try:
            await wait_until(lambda: len(tree_rows(tmp_path / "pids")) == 4)
            rows = tree_rows(tmp_path / "pids")
            assert {row["pgid"] for row in rows} == {process.pid}
            assert {row["sid"] for row in rows} == {os.getsid(0)}
            if parent_exits:
                await wait_until(lambda: process.returncode is not None)
            started = time.monotonic()
            communication.cancel()
            if ignore_term and not parent_exits:
                asyncio.get_running_loop().call_later(0.2, communication.cancel)
            with pytest.raises(asyncio.CancelledError):
                await communication
            elapsed = time.monotonic() - started
            evidence(f"deep-ignore={ignore_term}-parent-exits={parent_exits}", elapsed, rows)
            if ignore_term:
                assert elapsed >= 4.9
        finally:
            (tmp_path / "release").touch()
            await terminate_process_tree(process, grace_seconds=0)
            if not communication.done():
                communication.cancel()
            await asyncio.gather(communication, return_exceptions=True)
    asyncio.run(scenario())


# A real TERM-resistant tree must survive the five-second grace period before
# forced kill.
@pytest.mark.slow
@pytest.mark.parametrize("mode", ["cancel", "timeout", "abort"])
def test_execute_command_cleans_real_deep_tree_on_every_stop(tmp_path, monkeypatch, mode):
    import src.core.process_groups as groups
    monkeypatch.setattr(config, "CODING_CMD_MODE", "allow_all")
    monkeypatch.setattr(config, "CODING_CMD_TIMEOUT", 1 if mode == "timeout" else 300)
    signalled_at = []
    original_signal = groups._signal_group
    def observe_signal(group_id, signum):
        if signum == signal.SIGTERM:
            signalled_at.append(time.monotonic())
        return original_signal(group_id, signum)
    monkeypatch.setattr(groups, "_signal_group", observe_signal)
    async def scenario():
        session = SimpleNamespace(_abort_requested=False)
        set_session_context(workspace_path=str(tmp_path), session_id="synthetic", session=session)
        command = shlex.join(fixture_command(tmp_path, "--ignore-term"))
        work = asyncio.create_task(_execute_command(command))
        try:
            await wait_until(lambda: len(tree_rows(tmp_path / "pids")) == 4)
            rows = tree_rows(tmp_path / "pids")
            started = time.monotonic()
            if mode == "cancel":
                work.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await work
            else:
                if mode == "abort":
                    session._abort_requested = True
                result = json.loads(await work)
                assert result["exit_code"] == -1
                assert ("超时" if mode == "timeout" else "取消") in result["error"]
            stopped_at = time.monotonic()
            evidence(f"command-{mode}", stopped_at - started, rows,
                     term_to_stopped_seconds=round(stopped_at - signalled_at[0], 3))
            assert 4.9 <= stopped_at - signalled_at[0] <= 15
        finally:
            (tmp_path / "release").touch()
            if not work.done():
                work.cancel()
            await asyncio.gather(work, return_exceptions=True)
    asyncio.run(scenario())


def test_execute_command_output_and_default_timeout_contract(tmp_path, monkeypatch):
    assert config.CODING_CMD_TIMEOUT == 300
    monkeypatch.setattr(config, "CODING_CMD_MODE", "allow_all")
    async def scenario():
        set_session_context(workspace_path=str(tmp_path), session_id="synthetic")
        command = shlex.join([sys.executable, "-c", "import sys; sys.stdout.write('out'); sys.stderr.write('err')"])
        assert json.loads(await _execute_command(command)) == {
            "exit_code": 0, "output": "out\n--- stderr ---\nerr", "command": command,
        }
    asyncio.run(scenario())


@pytest.mark.parametrize("before_spawn", [False, True])
def test_spawn_cancel_and_repeated_cancel_settle_before_cleanup(tmp_path, monkeypatch, before_spawn):
    async def scenario():
        original = asyncio.create_subprocess_exec
        spawned = []
        entered = asyncio.Event()
        release = asyncio.Event()
        async def delayed_spawn(*args, **kwargs):
            if before_spawn:
                entered.set()
                await release.wait()
            process = await original(*args, **kwargs)
            spawned.append(process)
            entered.set()
            if not before_spawn:
                await release.wait()
            return process
        monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_spawn)
        work = asyncio.create_task(spawn_owned_process(sys.executable, "-c", "import time; time.sleep(60)"))
        await entered.wait()
        started = time.monotonic()
        work.cancel()
        await asyncio.sleep(0)
        work.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
        rows = [{"pid": spawned[0].pid}]
        evidence(f"spawn-cancel-race-before={before_spawn}", time.monotonic() - started, rows)
        assert not [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    asyncio.run(scenario())


def test_exited_session_cleanup_includes_multiple_orphan_groups(tmp_path):
    async def scenario():
        process = await asyncio.create_subprocess_exec(
            *fixture_command(tmp_path, "--ignore-term", "--separate-groups", "--parent-exits"),
            start_new_session=True,
        )
        owner = process_identity(process.pid)
        await wait_until(lambda: len(tree_rows(tmp_path / "pids")) == 4)
        await process.wait()
        rows = tree_rows(tmp_path / "pids")
        assert len({row["pgid"] for row in rows}) == 4
        assert {row["sid"] for row in rows} == {process.pid}
        started = time.monotonic()
        try:
            await terminate_session(process.pid, owner)
            evidence("orphan-session-multiple-groups", time.monotonic() - started, rows)
        finally:
            (tmp_path / "release").touch()
            await terminate_session(process.pid, owner)
    asyncio.run(scenario())


def test_reused_group_or_executor_identity_is_not_signalled(monkeypatch):
    import src.core.process_groups as groups
    owner = ProcessIdentity(99887766, os.getpid(), 99887766, 99887766, 10)
    replacement = replace(owner, started=20)
    monkeypatch.setattr(groups, "process_identity", lambda _pid: replacement)
    monkeypatch.setattr(groups, "process_snapshot", lambda: [replacement])
    signals = []
    monkeypatch.setattr(groups, "_signal_group", lambda *args: signals.append(args))
    process = SimpleNamespace(pid=owner.pid, returncode=0, _determinflow_identity=owner)
    asyncio.run(terminate_process_tree(process))
    asyncio.run(terminate_session(owner.session_id, owner))
    asyncio.run(terminate_session(owner.session_id))
    assert signals == []


@pytest.mark.parametrize("mode", ["abort", "cancel"])
def test_command_waiting_for_approval_stops_without_changing_approval_timeout(tmp_path, monkeypatch, mode):
    from src.core.approval_manager import ApprovalManager
    monkeypatch.setattr(config, "CODING_CMD_MODE", "approve_all")
    async def scenario():
        manager = ApprovalManager()
        session = SimpleNamespace(_abort_requested=False)
        set_session_context(workspace_path=str(tmp_path), session_id="synthetic", session=session)
        work = asyncio.create_task(_execute_command("echo synthetic", approval_manager=manager))
        await wait_until(lambda: bool(manager.pending_approvals))
        request = next(iter(manager.pending_approvals.values()))
        assert request.status == "pending"
        if mode == "abort":
            session._abort_requested = True
            assert "取消" in json.loads(await work)["error"]
        else:
            work.cancel()
            with pytest.raises(asyncio.CancelledError):
                await work
        assert request.status == "rejected"
        assert not manager.pending_approvals
    asyncio.run(scenario())


# A real TERM-resistant tree must drain before the same Session can accept
# another turn.
@pytest.mark.slow
def test_real_session_ordinary_abort_keeps_rollback_reuse_and_one_cancelled_end(tmp_path, monkeypatch):
    import src.agent.session as session_module
    from langchain_core.messages import AIMessage
    from langchain_core.tools import StructuredTool
    from src.agent.session import AgentSession
    from src.core.graph_builder import build_graph
    from test_tool_input_recovery import ScriptedModel
    # This fixture deliberately compiles the legacy graph without a native
    # saver. Native checkpoint stop/drain has its own SQLite cases.
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr(config, "CODING_CMD_MODE", "allow_all")
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path / "sessions")
    async def scenario():
        tool = StructuredTool.from_function(coroutine=_execute_command, name="execute_command",
                                           description="Synthetic local command")
        command = shlex.join(fixture_command(tmp_path, "--ignore-term"))
        model = ScriptedModel(responses=[
            AIMessage(content="", tool_calls=[{"id": "command-call", "name": "execute_command", "args": {"command": command}}]),
            AIMessage(content="next response"),
        ])
        session = AgentSession(session_type="main", agent_type="test", workspace_path=str(tmp_path))
        session.tools = [tool]
        session.compiled_graph = build_graph(model, [tool]).compile()
        rollback_calls = []
        original_rollback = session._rollback_on_error
        async def observe_rollback(**arguments):
            rollback_calls.append(arguments)
            return await original_rollback(**arguments)
        monkeypatch.setattr(session, "_rollback_on_error", observe_rollback)
        events = []
        async def callback(event):
            events.append(event)
        work = asyncio.create_task(session.send_message("synthetic fixture", event_callback=callback))
        try:
            await wait_until(lambda: len(tree_rows(tmp_path / "pids")) == 4)
            rows = tree_rows(tmp_path / "pids")
            started = time.monotonic()
            await session.abort()
            await asyncio.wait_for(work, 15)
            evidence("Session.abort-real-graph", time.monotonic() - started, rows)
            assert not session.termination_requested and session.status == "running"
            assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["cancelled"]
            assert [event["status"] for event in events if event["type"] == "tool_end"] == ["cancelled"]
            assert rollback_calls == [{}]  # Existing ordinary-abort rollback defaults.
            assert any(row.get("type") == "tool" for row in session.record)
            from langchain_core.messages import ToolMessage
            requested = {call["id"] for message in session.lc_messages if isinstance(message, AIMessage)
                         for call in message.tool_calls}
            answered = {message.tool_call_id for message in session.lc_messages if isinstance(message, ToolMessage)}
            assert requested == answered
            assert session._save_dirty
            await session.async_save(force=True, strict=True)
            assert list((tmp_path / "sessions").glob("*.json"))
            events.clear()
            assert await session.send_message("next synthetic", event_callback=callback) == "next response"
            assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["completed"]
            assert not session.invocation_active and not session._invoke_lock.locked()
        finally:
            (tmp_path / "release").touch()
            if not work.done():
                work.cancel()
            await asyncio.gather(work, return_exceptions=True)
    asyncio.run(scenario())
