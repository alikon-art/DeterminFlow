"""Native saver integration, crash continuation and legacy Session projection."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

import src.config as config
import src.agent.session as session_module
from src.agent.session import AgentSession
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.session_checkpoint import CheckpointNotResumable, CheckpointResumeRequired
from tests.test_tool_input_recovery import ScriptedModel


@asynccontextmanager
async def native_saver(backend, tmp_path):
    assert backend == "sqlite"
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver:
        yield saver


def install_saver(monkeypatch, saver):
    async def ready():
        return saver
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True, raising=False)
    monkeypatch.setitem(sys.modules, "src.agent.checkpoint_storage", SimpleNamespace(
        get_checkpointer=ready, require_checkpoint_available=ready,
        CheckpointUnavailableError=CheckpointUnavailableError,
    ))


async def no_op(*_args, **_kwargs):
    return None


def checkpoint_execution_reference(ref):
    """Display ID references/bounds may grow while the same turn resumes."""
    from copy import deepcopy
    result = deepcopy(ref)
    result.pop("message_ids", None)
    result.pop("last_message_id", None)
    result.pop("result_saved_turn_id", None)
    source = result.get("cron_source")
    if isinstance(source, dict):
        for key in ("result_completed_at", "result_turn_id", "result_status", "published", "settled"):
            source.pop(key, None)
    for branch in result.get("branches", {}).values():
        branch.pop("message_ids", None)
        branch.pop("last_message_id", None)
    return result


@pytest.fixture(autouse=True)
def unregister_checkpoint_test_sessions(monkeypatch):
    persistence = session_module._persistence_manager
    previous = persistence._sessions.copy()
    yield
    # Discard these disposable sessions before monkeypatch restores SESSIONS_DIR.
    for sid, session in list(persistence._sessions.items()):
        if previous.get(sid) is not session:
            persistence.unregister(sid)


def build_session(monkeypatch, tmp_path, *, tools=(), responses=(), session_id=None):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
    session = AgentSession(session_id=session_id, session_type="sub", agent_type="test")
    session._check_and_compress_messages = no_op
    session.setup_graph(ScriptedModel(responses=list(responses)), list(tools))
    return session


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_sync_tool_checkpoint_precedes_next_model(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = []
            async def write():
                calls.append("write")
                return "durable tool result"
            tool = StructuredTool.from_function(coroutine=write, name="write", description="Write once")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[
                AIMessage(content="", tool_calls=[{"id": "write-1", "name": "write", "args": {}}]),
                AIMessage(content="finished"),
            ])
            events = []
            async def event_callback(event):
                events.append(event)
            assert await session.send_message("execute", event_callback, max_rounds=4) == "finished"
            assert await saver.aget_tuple(session._checkpoint_config()) is None
            messages = session.lc_messages
            assert [message.content for message in messages if isinstance(message, ToolMessage)] == ["durable tool result"]
            assert calls == ["write"]
            assert len([event for event in events if event["type"] == "stream_end"]) == 1
            assert "checkpoint_id" not in session._checkpoint_config()["configurable"]
            assert session.session_checkpoint["thread_id"] == f"{session.session_id}:{session.session_checkpoint['turn_id']}"
            await session.async_save(force=True, strict=True)
            # A cold projection is read through native channels without making
            # a model client or replaying usage/billing callbacks.
            loaded = AgentSession.load(session.session_id)
            before_usage = loaded.get_token_usage_calls()
            await loaded.refresh_checkpoint_projection()
            assert loaded.get_last_assistant_message() == "finished"
            assert loaded.get_token_usage_calls() == before_usage
            with pytest.raises(CheckpointNotResumable):
                await loaded.resume_checkpoint()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_checkpoint_repairs_stale_json_and_preserves_legacy_history(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="native output")])
            session.runtime_scope = "workflow"  # Keep native output until its recipient acknowledges.
            session.record = [
                {"id": "msg_00001", "type": "user", "content": "legacy question", "attachments": [{"name": "kept"}]},
                {"id": "msg_00002", "type": "assistant", "content": "legacy answer", "name": "display name"},
                {"id": "msg_00003", "type": "compression_divider", "event": {"summary": "old summary"}},
            ]
            session._msg_counter = 3
            session.lc_messages = [AIMessage(content="<summary>compressed legacy</summary>")]
            old = json.loads(json.dumps(session.record))
            await session.send_message("new question", max_rounds=3, checkpoint_recipient={"kind": "workflow"})
            # Intentionally retain only the forced pre-execution JSON baseline.
            data = session.to_dict()
            data["record"] = data["record"][:session.session_checkpoint["record_offset"]]
            data["context"]["messages"] = [{"role": "user", "content": "stale"}]
            loaded = AgentSession.from_dict(data)
            await loaded.refresh_checkpoint_projection()
            assert loaded.record[:3] == old
            assert loaded.record[-1]["content"] == "native output"
            assert [message.content for message in loaded.lc_messages] == [
                "<summary>compressed legacy</summary>", "new question", "native output",
            ]
            stable = json.loads(json.dumps(loaded.to_dict()))
            await loaded.refresh_checkpoint_projection()
            assert loaded.to_dict() == stable
            # A subsequent turn replaces native context with the compressed
            # request context instead of appending the full history twice.
            from src.agent.checkpoint_turns import acknowledge_turn_result
            await acknowledge_turn_result(loaded)
            loaded.lc_messages = [AIMessage(content="<summary>next summary</summary>")]
            loaded.setup_graph(ScriptedModel(responses=[AIMessage(content="next output")]), [])
            await loaded.send_message("next question", checkpoint_recipient={"kind": "workflow"})
            assert [message.content for message in loaded.lc_messages] == [
                "<summary>next summary</summary>", "next question", "next output",
            ]
            assert loaded.record[:3] == old
    asyncio.run(scenario())


def test_disabled_checkpoint_uses_legacy_graph_and_json(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False, raising=False)
    async def scenario():
        session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="old path")])
        assert session._checkpoint_graph_builder is None
        assert await session.send_message("old request") == "old path"
        assert session.session_checkpoint is None
        assert "session_checkpoint" not in session.to_dict()
    asyncio.run(scenario())


def test_checkpoint_outage_precedes_compression(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True, raising=False)
    class Outage(RuntimeError):
        code = "checkpoint_unavailable"
    async def unavailable():
        raise Outage("Session checkpoint storage is unavailable")
    monkeypatch.setitem(sys.modules, "src.agent.checkpoint_storage", SimpleNamespace(require_checkpoint_available=unavailable))
    async def forbidden(*_args, **_kwargs):
        pytest.fail("preparation must not run when checkpoint storage is unavailable")
    async def scenario():
        session = build_session(monkeypatch, tmp_path, responses=[])
        session._check_and_compress_messages = forbidden
        with pytest.raises(Outage):
            await session.send_message("blocked")
        assert session.record == []
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_on_off_on_keeps_the_history_created_while_disabled(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="first native answer")])
            await session.send_message("first native input")
            old_turn = session.session_checkpoint["turn_id"]
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
            session.setup_graph(ScriptedModel(responses=[AIMessage(content="answer while off")]), [])
            await session.send_message("input while off")
            assert not session.session_checkpoint.get("abandoned", False)
            await session.async_save(force=True, strict=True)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True)
            restored = AgentSession.load(session.session_id)
            before = json.loads(json.dumps(restored.record))
            await restored.refresh_checkpoint_projection()
            assert restored.record == before
            restored._check_and_compress_messages = no_op
            restored.setup_graph(ScriptedModel(responses=[AIMessage(content="second native answer")]), [])
            await restored.send_message("second native input")
            assert restored.record[:len(before)] == before
            assert restored.session_checkpoint["turn_id"] != old_turn
            assert [message.content for message in restored.lc_messages] == [
                "first native input", "first native answer", "input while off", "answer while off",
                "second native input", "second native answer",
            ]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_abort_abandons_native_continuation_and_allows_new_input(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            calls = []
            async def write():
                calls.append("write")
                return "receipt"
            tool = StructuredTool.from_function(coroutine=write, name="write", description="Write once")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[
                AIMessage(content="", tool_calls=[{"id": "stop-1", "name": "write", "args": {}}]),
                AIMessage(content="abandoned answer"),
            ])
            events = []
            async def callback(event):
                events.append(event)
                if event["type"] == "tool_end":
                    await session.abort()
            await session.send_message("old input", callback, max_rounds=4)
            assert session.session_checkpoint["abandoned"] is True
            with pytest.raises(CheckpointNotResumable):
                await session.resume_checkpoint()
            session.setup_graph(ScriptedModel(responses=[AIMessage(content="fresh answer")]), [tool])
            assert await session.send_message("fresh input") == "fresh answer"
            assert calls == ["write"]
            assert len([event for event in events if event["type"] == "stream_end"]) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_explicit_delete_removes_native_thread(monkeypatch, tmp_path, backend):
    from src.agent.session_manager import SessionManager
    import src.agent.session_lifecycle as lifecycle_module
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="stored")])
            session.runtime_scope = "workflow"  # No recipient confirmation yet.
            await session.send_message("input", checkpoint_recipient={"kind": "workflow"})
            assert await saver.aget_tuple(session._checkpoint_config()) is not None
            manager = SessionManager()
            manager.register_runtime_session(session)
            assert (await manager.delete_session(session.session_id))["success"] is True
            assert await saver.aget_tuple(session._checkpoint_config()) is None
            assert not (tmp_path / f"{session.session_id}.json").exists()
    asyncio.run(scenario())


# Uses a live SIGKILL boundary and a cold Session to detect replayed tool
# effects.
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["sqlite"])
def test_sigkill_c11_resumes_tool_result_without_repeating_tool(tmp_path, backend):
    session_id = uuid4().hex
    helper = Path(__file__).with_name("checkpoint_crash_process.py")
    command = [sys.executable, str(helper), backend, str(tmp_path), session_id]
    child = subprocess.Popen([*command, "crash"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 20
        while not (tmp_path / "next-model-started").exists():
            if child.poll() is not None:
                stdout, stderr = child.communicate()
                pytest.fail(f"crash fixture exited: {stdout.decode()} {stderr.decode()}")
            if time.monotonic() >= deadline:
                pytest.fail("crash fixture did not reach C11")
            time.sleep(0.02)
        child.send_signal(signal.SIGKILL)
        child.communicate(timeout=5)
        assert child.returncode == -signal.SIGKILL
        result = subprocess.run([*command, "resume"], capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stderr
        outcome = json.loads((tmp_path / "outcome.json").read_text())
        assert outcome["tools"] == 1
        assert outcome["reply"] == "resumed from durable tool result"
        assert outcome["stream_ends"] == 1
        assert outcome["tool_records"] == 1
        assert outcome["call_ids"] == [f"{session_id}:1", f"{session_id}:2"]
        assert sum(row["total_tokens"] for row in outcome["cumulative"].values()) == 10
        meter_events = [json.loads(line) for line in (tmp_path / "meter-events.jsonl").read_text().splitlines()]
        phases = [row["phase"] for row in meter_events]
        assert phases.count("start") == 3
        assert phases.count("report") == 2
        metrics = [json.loads(line) for line in (tmp_path / "saver-metrics.jsonl").read_text().splitlines()]
        assert {row["operation"] for row in metrics} == {"aput", "aput_writes"}
        assert all(row["elapsed_seconds"] >= 0 for row in metrics)
        assert outcome["native_deleted"] is True
        assert outcome["result_saved_turn_id"] == outcome["turn_id"]
        assert outcome["storage_bytes"] > 0
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=5)


# Kills a real process after committing a tool result and checks cold
# continuation.
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["sqlite"])
def test_sigkill_after_tool_commit_before_next_model(tmp_path, backend):
    session_id = uuid4().hex
    helper = Path(__file__).with_name("checkpoint_crash_process.py")
    command = [sys.executable, str(helper), backend, str(tmp_path), session_id]
    child = subprocess.Popen([*command, "crash-before-model"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 20
        while not (tmp_path / "tool-checkpoint-committed").exists():
            if child.poll() is not None:
                stdout, stderr = child.communicate()
                pytest.fail(f"fixture exited: {stdout.decode()} {stderr.decode()}")
            if time.monotonic() >= deadline:
                pytest.fail("fixture did not commit the tool checkpoint")
            time.sleep(0.02)
        assert not (tmp_path / "next-model-started").exists()
        child.send_signal(signal.SIGKILL)
        child.communicate(timeout=5)
        assert child.returncode == -signal.SIGKILL
        result = subprocess.run([*command, "resume"], capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stderr
        outcome = json.loads((tmp_path / "outcome.json").read_text())
        assert outcome["tools"] == outcome["tool_records"] == outcome["stream_ends"] == 1
        assert outcome["call_ids"] == [f"{session_id}:1", f"{session_id}:2"]
        events = [json.loads(line) for line in (tmp_path / "meter-events.jsonl").read_text().splitlines()]
        phases = [row["phase"] for row in events]
        assert phases.count("start") == phases.count("report") == 2
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=5)
