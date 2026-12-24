"""Cold receipt proof distinguishes graph input from unaccepted preparation."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

import src.agent.session as session_module
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.input_receipt import InputNotReceivedError
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.web import ws_handlers
from tests.test_checkpoint_input_boundary import kill_at_input
from tests.test_checkpoint_stop_web import Bus
from tests.test_session_checkpoint import install_saver, native_saver, no_op
from tests.test_session_checkpoint import build_session
from tests.test_tool_input_recovery import ScriptedModel


@pytest.fixture(autouse=True)
def no_injection(monkeypatch):
    monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))


def kill_in_preparation(path, backend, later):
    path.mkdir()
    session_id = uuid4().hex
    child = subprocess.Popen([
        sys.executable, str(Path(__file__).with_name("checkpoint_receipt_process.py")),
        backend, str(path), session_id, str(later).lower(),
    ], env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 30
        while not (path / "preparing").exists():
            if child.poll() is not None:
                output, errors = child.communicate()
                pytest.fail(f"preparation fixture exited: {output.decode()} {errors.decode()}")
            assert time.monotonic() < deadline, "preparation was not reached"
            time.sleep(.02)
        child.send_signal(signal.SIGKILL)
        child.communicate(timeout=5)
        assert child.returncode == -signal.SIGKILL
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=5)
    return session_id


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("later", [False, True])
def test_preparation_sigkill_status_resume_and_ws_resync_expose_unreceived_id(monkeypatch, tmp_path, backend, later):
    async def scenario():
        path = tmp_path / "crash"
        session_id = kill_in_preparation(path, backend, later)
        async with native_saver(backend, path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", path)
            disk_path = path / f"{session_id}.json"
            raw = json.loads(disk_path.read_text())
            entry = raw["record"][-1]
            assert entry["input_receipt"]["state"] == "preparing"
            saved = await saver.aget_tuple({"configurable": {"thread_id": f"{session_id}:{entry['input_receipt']['turn_id']}"}})
            assert saved is None  # Preparation never writes a native seed.
            probe = AgentSession.from_dict(deepcopy(raw))
            assert await probe._checkpoint_snapshot() is None
            for channel in ("resume", "status", "ws"):
                session = AgentSession.from_dict(deepcopy(raw))
                if channel == "resume":
                    with pytest.raises(InputNotReceivedError) as outcome:
                        await session.resume_checkpoint()
                    assert outcome.value.message_id == entry["id"]
                elif channel == "status":
                    status = await session.checkpoint_status()
                    assert status["input_receipts"][0]["message_id"] == entry["id"]
                else:
                    runtime = SessionManager()
                    runtime.register_runtime_session(session)
                    await ws_handlers._refresh_snapshot_checkpoint(runtime, session_id)
                    snapshot = ws_handlers._build_session_snapshot(session, bus=Bus())
                    assert snapshot["input_receipts"][0]["message_id"] == entry["id"]
                assert session.record[-1]["input_receipt"]["state"] == "not_received"
                assert all(message.content != "killed input" for message in session.lc_messages)
            session = AgentSession.load(session_id)
            session._check_and_compress_messages = no_op
            model = ScriptedModel(responses=[AIMessage(content="resend accepted")])
            session.setup_graph(model, [])
            assert await session.send_message("killed input") == "resend accepted"
            assert sum(isinstance(item, HumanMessage) and item.content == "killed input"
                       for item in model.received_messages[-1]) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_input_commit_overrides_stale_preparing_json_without_model_replay(monkeypatch, tmp_path, backend):
    async def scenario():
        path = tmp_path / "input"
        session_id = kill_at_input(path, backend, rounds=4)
        async with native_saver(backend, path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", path)
            session = AgentSession.load(session_id)
            entry = session.record[-1]
            assert entry["input_receipt"]["state"] == "preparing"
            assert all(message.content != "original input" for message in session.lc_messages)
            assert (await session.checkpoint_status())["control_state"] == "resumable"
            assert entry["input_receipt"]["state"] == "received"
            assert (await session._checkpoint_snapshot()).next == ("__start__",)

            async def forbidden():
                pytest.fail("final answer must not call a tool")

            tool = StructuredTool.from_function(coroutine=forbidden, name="write", description="Fake")
            model = ScriptedModel(responses=[AIMessage(content="native resumed")])
            session.setup_graph(model, [tool])
            assert await session.resume_checkpoint() == "native resumed"
            assert sum(isinstance(item, HumanMessage) and item.content == "original input"
                       for item in model.received_messages[-1]) == 1
            assert sum(item["type"] == "user" for item in session.record) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_handoff_storage_outage_preserves_preparing_until_proof_is_available(monkeypatch, tmp_path, backend):
    async def scenario():
        path = tmp_path / "outage"
        session_id = kill_at_input(path, backend, rounds=4)
        async with native_saver(backend, path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", path)
            session = AgentSession.load(session_id)
            storage = sys.modules["src.agent.checkpoint_storage"]
            available = storage.require_checkpoint_available

            async def unavailable():
                raise CheckpointUnavailableError("unavailable")

            monkeypatch.setattr(storage, "require_checkpoint_available", unavailable)
            for operation in (session.checkpoint_status, session.resume_checkpoint):
                with pytest.raises(CheckpointUnavailableError) as outcome:
                    await operation()
                assert outcome.value.status_code == 503
                assert session.record[-1]["input_receipt"]["state"] == "preparing"
                assert AgentSession.load(session_id).record[-1]["input_receipt"]["state"] == "preparing"
            monkeypatch.setattr(storage, "require_checkpoint_available", available)
            assert (await session.checkpoint_status())["input_receipts"] == []
            assert session.record[-1]["input_receipt"]["state"] == "received"
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_live_handoff_outage_does_not_report_unreceived_or_complete_successfully(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="native accepted")])
            read = saver.aget_tuple
            unavailable = False
            put = saver.aput

            async def commit(*arguments):
                nonlocal unavailable
                result = await put(*arguments)
                if arguments[2].get("source") == "input":
                    unavailable = True
                return result

            async def proof(*arguments, **kwargs):
                if unavailable:
                    raise ConnectionError("private storage detail")
                return await read(*arguments, **kwargs)

            monkeypatch.setattr(saver, "aput", commit)
            monkeypatch.setattr(saver, "aget_tuple", proof)
            events = []

            async def callback(event):
                events.append(deepcopy(event))

            with pytest.raises(CheckpointUnavailableError):
                await session.send_message("original", callback)
            assert session.record[0]["input_receipt"]["state"] == "preparing"
            assert AgentSession.load(session.session_id).record[0]["input_receipt"]["state"] == "preparing"
            receipt = next(item for item in events if item["type"] == "input_receipt")
            assert receipt["code"] == "checkpoint_unavailable" and receipt["state"] == "preparing"
            assert "未被接收" not in receipt["message"]
            assert [item["outcome"] for item in events if item["type"] == "stream_end"] == ["failed"]
            assert next(item for item in events if item["type"] == "stream_end")["error"]["code"] == "checkpoint_unavailable"
            assert (await read(session._checkpoint_config())).checkpoint["channel_values"]["messages"][-1].content == "native accepted"
            unavailable = False
            await session.refresh_checkpoint_projection()
            assert session.record[0]["input_receipt"]["state"] == "received"
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_completed_native_turn_corrects_receipt_before_a_new_message(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="first answer")])
            await session.send_message("first input")
            # Simulate losing only the final JSON receipt update. The graph's
            # completed state is already native and must stay authoritative.
            raw = deepcopy(session.to_dict())
            raw["record"][0]["input_receipt"]["state"] = "preparing"
            loaded = AgentSession.from_dict(raw)
            loaded._check_and_compress_messages = no_op
            model = ScriptedModel(responses=[AIMessage(content="second answer")])
            loaded.setup_graph(model, [])
            assert await loaded.send_message("second input") == "second answer"
            assert [message.content for message in model.received_messages[-1]] == ["first input", "first answer", "second input"]
            assert [entry["input_receipt"]["state"] for entry in loaded.record if entry["type"] == "user"] == ["received", "received"]
    asyncio.run(scenario())
