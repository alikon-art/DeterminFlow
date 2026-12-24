"""A lost caller must not discard an already accepted native turn."""
from __future__ import annotations

import asyncio
import threading

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import StructuredTool

from src.agent.session import AgentSession
from src.agent.session_stop import CheckpointStopping
from tests.test_checkpoint_stop import eventually
from tests.test_session_checkpoint import build_session, install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel


class _InterruptedModel(ScriptedModel):
    started: asyncio.Event
    stopped: asyncio.Event

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.received_messages.append(list(messages))
        self.position += 1
        try:
            yield ChatGenerationChunk(message=AIMessageChunk(content="partial"))
            self.started.set()
            await asyncio.Event().wait()
        finally:
            self.stopped.set()


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("completed", [False, True])
def test_transport_cancel_preserves_native_turn_and_history(monkeypatch, tmp_path, completed, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="durable answer")])
            started = asyncio.Event()
            if completed:
                original = session._sync_messages

                async def paused(*args, **kwargs):
                    started.set()
                    await asyncio.Event().wait()
                    return await original(*args, **kwargs)

                monkeypatch.setattr(session, "_sync_messages", paused)
            else:
                model = _InterruptedModel(responses=[], started=started, stopped=asyncio.Event())
                session.setup_graph(model, [])
            events = []

            async def callback(event):
                events.append(event)

            task = asyncio.create_task(session.send_message("accepted question", callback))
            await asyncio.wait_for(started.wait(), 3)
            turn = session.session_checkpoint["turn_id"]
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not session.session_checkpoint.get("abandoned", False)
            assert [item["content"] for item in session.record if item["type"] == "user"] == ["accepted question"]
            assert len([event for event in events if event["type"] == "stream_end"]) == 1
            assert not session.invocation_active
            assert not session._checkpoint_run.pending
            if not completed:
                assert model.stopped.is_set() and model.position == 1
            restored = AgentSession.load(session.session_id)
            assert restored.session_checkpoint["turn_id"] == turn
            assert [item["content"] for item in restored.record if item["type"] == "user"] == ["accepted question"]
            if completed:
                assert restored.get_last_assistant_message() == "durable answer"
                assert (await restored.checkpoint_status())["control_state"] == "idle"
            else:
                snapshot = await restored.refresh_checkpoint_projection()
                assert snapshot.next == ("llm",)
                restored._check_and_compress_messages = no_op
                model = ScriptedModel(responses=[AIMessage(content="recovered answer")])
                restored.setup_graph(model, [])
                assert await restored.resume_checkpoint() == "recovered answer"
                assert model.position == 1
                assert [message.content for message in restored.lc_messages if isinstance(message, HumanMessage)] == ["accepted question"]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_transport_cancel_keeps_stopping_until_real_sync_tool_exit(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            started, release = threading.Event(), threading.Event()
            calls = []

            def write():
                calls.append("write")
                started.set()
                assert release.wait(5)
                return "late result"

            tool = StructuredTool.from_function(func=write, name="write", description="Blocked physical write")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[
                AIMessage(content="", tool_calls=[{"id": "write-1", "name": "write", "args": {}}]),
                AIMessage(content="must not run in background"),
            ])
            events = []

            async def callback(event):
                events.append(event)

            running = asyncio.create_task(session.send_message("write", callback))
            try:
                await eventually(started.is_set)
                running.cancel()
                await eventually(lambda: session.checkpoint_stopping)
                assert session.invocation_active and not running.done()
                assert (await session.checkpoint_status())["control_state"] == "stopping"
                with pytest.raises(CheckpointStopping):
                    await session.resume_checkpoint()
            finally:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await running
            assert calls == ["write"]
            assert not session.invocation_active and not session._checkpoint_run.pending
            assert not session.session_checkpoint.get("abandoned", False)
            assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["cancelled"]
            assert session.get_last_assistant_message() != "must not run in background"

    asyncio.run(scenario())


# --- Merged from test_checkpoint_http_lifecycle.py ---
"""Checkpoint startup cleanup and safe HTTP errors; no external connections."""

import asyncio
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from src import web_server
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.workflow.executor_pool import ExecutorLeaseGroup


def test_checkpoint_storage_error_has_safe_503_response(monkeypatch, tmp_path):
    # Keep an existing web/dist root mount from shadowing the synthetic route
    # registered below. This test exercises the exception handler, not static files.
    monkeypatch.setattr(web_server, 'BASE_DIR', tmp_path)
    app = web_server.create_app()

    @app.get('/__checkpoint_failure')
    async def fail():
        # The exception's private cause must never become a public response.
        try:
            raise OSError('postgresql://private:secret@example.invalid/database')
        except OSError as cause:
            raise CheckpointUnavailableError('checkpoint unavailable') from cause

    client = TestClient(app, raise_server_exceptions=False)
    try:
        response = client.get("/__checkpoint_failure")
    finally:
        client.close()
    assert response.status_code == 503
    assert response.json()["code"] == "checkpoint_unavailable"
    assert "secret" not in response.text
    assert "postgresql" not in response.text


@pytest.mark.parametrize('available', [True, False])
def test_checkpoint_startup_failure_closes_native_resources(monkeypatch, available):
    closed = []
    called = []

    async def ready():
        called.append('ready')
        if not available:
            raise CheckpointUnavailableError('checkpoint unavailable')

    async def close():
        closed.append(True)

    class StopHere(RuntimeError):
        pass

    class Leases:
        def acquire(self, timeout_seconds):
            called.append('acquire')
            raise StopHere
        def release(self):
            called.append('release')

    async def stop():
        pass

    monkeypatch.setattr(web_server, 'require_checkpoint_available', ready)
    monkeypatch.setattr(web_server, 'close_checkpointer', close)
    monkeypatch.setattr(web_server, 'setup_logging', lambda: None)
    monkeypatch.setattr(web_server, 'ensure_dirs', lambda: None)
    monkeypatch.setattr(web_server, 'WORKFLOW_EXECUTOR_MODE', 'inline')
    monkeypatch.setattr(ExecutorLeaseGroup, 'for_inline', classmethod(lambda cls, *_a, **_kw: Leases()))
    app = SimpleNamespace(state=SimpleNamespace(extension_manager=SimpleNamespace(stop=stop)))

    async def scenario():
        with pytest.raises(StopHere):
            async with web_server.lifespan(app):
                pass
    asyncio.run(scenario())
    assert called == ['ready', 'acquire', 'release']
    assert closed == [True]
