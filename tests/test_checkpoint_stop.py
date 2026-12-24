"""Checkpoint stop holds real work, ownership and one terminal event until drain."""
from __future__ import annotations

import asyncio
import threading
from typing import Annotated

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import InjectedToolCallId, StructuredTool

import src.config as config
from src.agent.session_checkpoint import CheckpointNotResumable
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


async def eventually(predicate, *, seconds=5):
    async with asyncio.timeout(seconds):
        while not predicate():
            await asyncio.sleep(.005)


@pytest.mark.parametrize("backend", ["sqlite"])
def test_stop_sync_tool_keeps_lock_and_pending_checkpoint_until_thread_exits(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            started, release = threading.Event(), threading.Event()
            calls, effects = [], []

            def write(tool_call_id: Annotated[str, InjectedToolCallId]):
                calls.append(tool_call_id)
                started.set()
                assert release.wait(5)
                effects.append(tool_call_id)
                return "late result"

            tool = StructuredTool.from_function(func=write, name="write", description="Fake sync effect")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "original-tool-id", "name": "write", "args": {}},
            ])])
            events = []

            async def callback(event):
                events.append(event)

            running = asyncio.create_task(session.send_message("original", callback, max_rounds=4))
            try:
                await eventually(started.is_set)
                with pytest.raises(CheckpointNotResumable, match="正在执行"):
                    session.assert_checkpoint_idle()
                result = await asyncio.wait_for(session.stop_checkpoint(), .5)
                assert result["control_state"] == "stopping"
                await eventually(lambda: any(item["type"] == "stream_end" for item in events))
                assert session.invocation_active and session._invoke_lock.locked()
                with pytest.raises(CheckpointNotResumable, match="停止"):
                    session.assert_checkpoint_idle()
                assert not running.done()
                status = await asyncio.wait_for(session.checkpoint_status(), .5)
                assert status["control_state"] == "stopping"
                assert status["reason"] == "user_stop"
                assert [item["name"] for item in status["active_tools"]] == ["write"]
                assert status["active_tools"][0]["tool_call_id"] == "original-tool-id"
                assert status["active_tools"][0]["waiting_seconds"] >= 0
                with pytest.raises(CheckpointNotResumable, match="停止"):
                    await asyncio.wait_for(session.send_message("must reject"), .5)
                with pytest.raises(CheckpointNotResumable, match="停止"):
                    await asyncio.wait_for(session.resume_checkpoint(), .5)
                # Repeated stop and a disconnected caller cannot cancel drain.
                assert (await session.stop_checkpoint())["control_state"] == "stopping"
                running.cancel()
                running.cancel()
                await asyncio.sleep(.01)
                assert session.invocation_active and not running.done()
                assert effects == []
            finally:
                release.set()
                await asyncio.gather(running, return_exceptions=True)
            assert not session.invocation_active
            session.assert_checkpoint_idle()
            assert effects == ["original-tool-id"]
            assert (await session.checkpoint_status())["control_state"] == "stopped"
            assert sum(item["type"] == "stream_end" for item in events) == 1
            assert next(item for item in events if item["type"] == "stream_end")["outcome"] == "cancelled"
            snapshot = await session._checkpoint_snapshot()
            assert snapshot.next == ("tools",)
            assert session.checkpoint_recovery_info(snapshot)["unknown_tool_calls"] == [
                {"name": "write", "tool_call_id": "original-tool-id"},
            ]
            session.setup_graph(ScriptedModel(responses=[AIMessage(content="continued")]), [tool])
            assert await session.resume_checkpoint() == "continued"
            assert calls == ["original-tool-id", "original-tool-id"]
            # The first real effect happened after stop, but its cancelled
            # ToolNode never persisted a result. Resume legitimately repeats it.
            assert effects == ["original-tool-id", "original-tool-id"]
            assert sum(item["type"] == "user" for item in session.record) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_sync_timeout_reports_failure_then_keeps_stopping_until_exit(monkeypatch, tmp_path, backend, caplog):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS", .03, raising=False)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES", {}, raising=False)
            started, release = threading.Event(), threading.Event()

            def write():
                started.set()
                assert release.wait(5)
                return "late result must not become durable"

            tool = StructuredTool.from_function(func=write, name="write", description="Fake sync effect")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "timed-tool", "name": "write", "args": {}},
            ])])
            events = []

            async def callback(event):
                events.append(event)

            running = asyncio.create_task(session.send_message("original", callback, max_rounds=4))
            try:
                await eventually(started.is_set)
                await eventually(lambda: any(item["type"] == "stream_end" for item in events))
                assert not running.done() and session.invocation_active
                status = await session.checkpoint_status()
                assert status["control_state"] == "stopping"
                assert status["reason"] == "tool_timeout"
                assert status["active_tools"][0]["timed_out"] is True
                assert status["active_tools"][0]["timeout_seconds"] == .03
                terminal = next(item for item in events if item["type"] == "stream_end")
                assert terminal["outcome"] == "failed" and terminal["error"]["code"] == "tool_timeout"
                assert session.session_id in caplog.text and "write" in caplog.text
                assert (await session.stop_checkpoint())["reason"] == "tool_timeout"
            finally:
                release.set()
                outcomes = await asyncio.gather(running, return_exceptions=True)
            assert getattr(outcomes[0], "code", None) == "tool_timeout"
            assert (await session.checkpoint_status())["control_state"] == "stopped"
            assert sum(item["type"] == "stream_end" for item in events) == 1
            snapshot = await session._checkpoint_snapshot()
            assert snapshot.next == ("tools",)
            assert session.checkpoint_recovery_info(snapshot)["unknown_tool_calls"] == [
                {"name": "write", "tool_call_id": "timed-tool"},
            ]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_user_stop_keeps_observing_sync_deadline_until_real_exit(monkeypatch, tmp_path, backend, caplog):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS", .1)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES", {})
            started, release = threading.Event(), threading.Event()

            def still_running():
                started.set()
                assert release.wait(5)
                return "late"

            tool = StructuredTool.from_function(func=still_running, name="still_running", description="Fake slow thread")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "stop-before-timeout", "name": tool.name, "args": {}},
            ])])
            events = []

            async def callback(event):
                events.append(event)

            running = asyncio.create_task(session.send_message("original", callback))
            try:
                await eventually(started.is_set)
                assert (await session.stop_checkpoint())["active_tools"][0]["timed_out"] is False
                await eventually(lambda: any(work.timed_out for work in session._checkpoint_run.sync_work.values()))
                status = await session.checkpoint_status()
                assert status["control_state"] == "stopping" and status["reason"] == "user_stop"
                assert status["active_tools"][0]["timed_out"] is True
                assert session.session_id in caplog.text and "still_running" in caplog.text
                assert any(record.levelname == "ERROR" and session.session_id in record.message
                           and "still_running" in record.message for record in caplog.records)
                assert session.invocation_active and not running.done()
            finally:
                release.set()
                await asyncio.gather(running, return_exceptions=True)
            assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["cancelled"]
    asyncio.run(scenario())


# --- Merged from test_checkpoint_stop_core_io.py ---
"""Core's ordinary error-to-JSON adapters must not swallow managed timeouts."""

import asyncio
import threading

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.config as config
from src.core.tool_execution import ToolExecutionTimeout
from tests.test_checkpoint_stop import eventually
from tests.test_session_checkpoint import build_session, install_saver, native_saver


@pytest.mark.parametrize("backend", ["sqlite"])
def test_real_read_file_propagates_sync_timeout_without_a_successful_native_result(monkeypatch, tmp_path, backend):
    import src.tools.coding_tools as coding

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS", .03)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES", {})
            started, release = threading.Event(), threading.Event()
            original_io = coding._run_io

            async def delayed_io(function, *args, **kwargs):
                def delayed():
                    started.set()
                    assert release.wait(5)
                    return function(*args, **kwargs)
                return await original_io(delayed)

            monkeypatch.setattr(coding, "_run_io", delayed_io)
            (tmp_path / "input.txt").write_text("real file fixture")
            tool = StructuredTool.from_function(coroutine=coding._read_file, name="read_file", description="Real Core file read")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "file-timeout", "name": "read_file", "args": {"path": "input.txt"}},
            ])])
            session.workspace_path = str(tmp_path)
            invocation = asyncio.create_task(session.send_message("original"))
            try:
                await eventually(started.is_set)
                await eventually(lambda: session.checkpoint_stopping)
                assert not invocation.done()
            finally:
                release.set()
                outcome = (await asyncio.gather(invocation, return_exceptions=True))[0]
            assert isinstance(outcome, ToolExecutionTimeout)
            snapshot = await session._checkpoint_snapshot()
            assert snapshot.next == ("tools",)
            assert session.checkpoint_recovery_info(snapshot)["unknown_tool_calls"] == [{"name": "read_file", "tool_call_id": "file-timeout"}]
    asyncio.run(scenario())


# --- Merged from test_checkpoint_stop_process_cleanup.py ---
"""Recoverable stop reuses A12's real command group cleanup, even after cancel."""

import asyncio
import os
import shlex

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.config as config
from src.tools.coding_tools import _execute_command
from tests.test_checkpoint_stop import eventually
from tests.test_owned_process_cleanup import fixture_command, running, tree_rows
from tests.test_session_checkpoint import build_session, install_saver, native_saver


# A real TERM-resistant process tree must drain before the native checkpoint
# is released.
@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="Existing POSIX A12 process groups")
@pytest.mark.parametrize("backend", ["sqlite"])
def test_stop_command_keeps_native_cleanup_and_one_end_after_repeated_cancel(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(config, "CODING_CMD_MODE", "allow_all")
            monkeypatch.setattr(config, "CODING_CMD_TIMEOUT", 300)
            command = shlex.join(fixture_command(tmp_path, "--ignore-term"))
            tool = StructuredTool.from_function(coroutine=_execute_command, name="execute_command", description="Real test process tree")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "command-id", "name": "execute_command", "args": {"command": command}},
            ])])
            session.workspace_path = str(tmp_path)
            events = []

            async def callback(event):
                events.append(event)

            invocation = asyncio.create_task(session.send_message("original", callback))
            try:
                await eventually(lambda: len(tree_rows(tmp_path / "pids")) == 4)
                rows = tree_rows(tmp_path / "pids")
                assert (await asyncio.wait_for(session.stop_checkpoint(), .2))["control_state"] == "stopping"
                await eventually(lambda: any(item["type"] == "stream_end" for item in events))
                assert session.invocation_active and session._invoke_lock.locked()
                assert running(rows)
                assert (await session.checkpoint_status())["active_tools"][0]["name"] == "execute_command"
                invocation.cancel()
                await asyncio.sleep(.05)
                invocation.cancel()
                await session.stop_checkpoint()
                assert not invocation.done() and session.invocation_active
                await asyncio.wait_for(asyncio.shield(invocation), 12)
            except asyncio.CancelledError:
                assert not running(rows)
            finally:
                (tmp_path / "release").touch()
                await asyncio.gather(invocation, return_exceptions=True)
            assert not running(rows)
            assert not session.invocation_active and not session._invoke_lock.locked()
            assert (await session.checkpoint_status())["control_state"] == "stopped"
            assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["cancelled"]
            snapshot = await session._checkpoint_snapshot()
            assert snapshot.next == ("tools",)
            assert session.checkpoint_recovery_info(snapshot)["unknown_tool_calls"] == [
                {"name": "execute_command", "tool_call_id": "command-id"},
            ]
    asyncio.run(scenario())
