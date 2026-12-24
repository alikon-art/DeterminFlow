"""HTTP/WS control uses existing authorization without locking active calls."""
from __future__ import annotations

import asyncio
import json
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, WebSocketDisconnect
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.web import ws_handlers
from src.web.workflow_node_control_routes import router as workflow_control_router
from tests.test_checkpoint_stop import eventually
from tests.test_session_checkpoint import build_session, install_saver, native_saver


class Bus:
    def __init__(self):
        self.events = []

    async def subscribe(self, *_args):
        pass

    subscribe_session = subscribe
    subscribe_roundtable = subscribe
    unsubscribe = subscribe

    def enqueue_to_ws(self, _ws, event):
        self.events.append(event)

    async def emit_chat(self, event):
        self.events.append(event)

    def get_active_stream(self, _session):
        return None

    def get_session_revision(self, _session):
        return 0


class Socket:
    def __init__(self, query, messages):
        self.query_params = query
        self.messages = iter(messages)

    async def accept(self):
        pass

    async def receive_text(self):
        await asyncio.sleep(0)
        item = next(self.messages, None)
        if item is None:
            raise WebSocketDisconnect()
        return json.dumps(item)


@pytest.mark.parametrize("backend", ["sqlite"])
def test_http_and_ws_stop_query_work_during_store_outage_and_reject_message(monkeypatch, tmp_path, backend):
    from src import web_server

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            started, release = threading.Event(), threading.Event()

            def slow():
                started.set()
                assert release.wait(5)
                return "late"

            tool = StructuredTool.from_function(func=slow, name="slow", description="Fake active thread")
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "web-stop", "name": tool.name, "args": {}},
            ])])
            runtime = SessionManager()
            runtime.register_runtime_session(session)
            app = web_server.create_app()
            app.state.session_manager = runtime
            running = asyncio.create_task(session.send_message("original"))
            try:
                await eventually(started.is_set)

                async def unavailable():
                    raise CheckpointUnavailableError("store down")

                monkeypatch.setattr(sys.modules["src.agent.checkpoint_storage"], "require_checkpoint_available", unavailable)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                    response = await asyncio.wait_for(client.post(f"/api/sessions/{session.session_id}/stop-checkpoint"), .5)
                    assert response.status_code == 200 and response.json()["control_state"] == "stopping"
                    response = await asyncio.wait_for(client.get(f"/api/sessions/{session.session_id}/checkpoint-status"), .5)
                    assert response.status_code == 200 and response.json()["active_tools"][0]["tool_call_id"] == "web-stop"
                    response = await asyncio.wait_for(client.post(f"/api/sessions/{session.session_id}/message", json={"message": "must reject"}), .5)
                    assert response.status_code == 409 and response.json()["detail"]["code"] == "checkpoint_stopping"
                    response = await client.post(f"/api/sessions/{session.session_id}/resume-checkpoint")
                    assert response.status_code == 409 and response.json()["detail"]["code"] == "checkpoint_stopping"
                    assert (await client.get("/api/sessions/nonexistent/checkpoint-status")).status_code == 404

                    detached = build_session(monkeypatch, tmp_path)
                    detached.lifecycle_profile, detached.resource_owner = "detached_conversation", "plugin"
                    runtime.register_runtime_session(detached)
                    assert (await client.post(f"/api/sessions/{detached.session_id}/stop-checkpoint")).status_code == 403

                bus = Bus()
                monkeypatch.setattr(ws_handlers, "event_bus", bus)
                socket = Socket({"session_id": session.session_id}, [
                    {"type": "stop_checkpoint"}, {"type": "checkpoint_status"},
                ])
                await asyncio.wait_for(ws_handlers.handle_chat_ws(socket, SimpleNamespace(session_manager=runtime)), .5)
                controls = [event for event in bus.events if event.get("type") == "checkpoint_status"]
                assert len(controls) == 2 and all(event["control_state"] == "stopping" for event in controls)
                # The ordinary WS message path rejects before session_runtime's
                # existing serial lock, including after the stream has ended.
                await asyncio.wait_for(ws_handlers._process_session_message(runtime, session.session_id, "must reject"), .2)
                assert bus.events[-1]["code"] == "checkpoint_stopping" and bus.events[-1]["terminal"] is False
                assert session.invocation_active and not running.done()
            finally:
                release.set()
                await asyncio.gather(running, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize("query", [{"session_id": "bound"}, {"roundtable_id": "table"}])
def test_ws_control_respects_bound_session_and_roundtable_connections(monkeypatch, query):
    calls, bus = [], Bus()

    async def control(session_id):
        calls.append(session_id)
        return {"success": True, "control_state": "idle"}

    runtime = SessionManager()
    runtime.register_runtime_session(AgentSession(session_id="bound", agent_type="test"))
    monkeypatch.setattr(runtime, "stop_checkpoint_session", control)
    monkeypatch.setattr(runtime, "checkpoint_session_status", control)
    monkeypatch.setattr(ws_handlers, "event_bus", bus)
    socket = Socket(query, [{"type": "stop_checkpoint", "session_id": "other"},
                            {"type": "checkpoint_status", "session_id": "other"}])
    asyncio.run(ws_handlers.handle_chat_ws(socket, SimpleNamespace(session_manager=runtime)))
    assert calls == []
    assert len([event for event in bus.events if event["type"] == "error"]) == 2


@pytest.mark.parametrize("policy", ["public", "internal_only"])
def test_workflow_control_http_uses_existing_policy_gate(policy):
    calls = []

    async def stop(*args):
        calls.append(args)
        return {"success": True, "control_state": "stopping"}

    manager = SimpleNamespace(get_workflow_execution_policy=lambda _id: policy,
                              stop_checkpoint_session=stop, checkpoint_session_status=stop)
    app = FastAPI()
    app.include_router(workflow_control_router)
    app.state.workflow_manager = manager

    async def scenario():
        path = "/api/workflows/wf/tasks/task/nodes/node"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            result = await client.post(path + "/stop-checkpoint", json={"session_id": "original"})
            query = await client.get(path + "/checkpoint-status", params={"session_id": "original"})
            assert result.status_code == query.status_code == (200 if policy == "public" else 403)
        assert calls == ([("wf", "task", "node", "original")] * 2 if policy == "public" else [])
    asyncio.run(scenario())
