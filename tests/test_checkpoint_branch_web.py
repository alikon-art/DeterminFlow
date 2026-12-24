"""Core HTTP and bound WebSocket use the same native branch contracts."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, WebSocketDisconnect
from langchain_core.messages import AIMessage

import src.config as config
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.web.api_routes import router
from src.web import ws_handlers
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.checkpoint_fork_fixtures import history_source
from tests.test_checkpoint_stop import eventually
from tests.test_checkpoint_stop_web import Bus
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


class BranchSocket:
    def __init__(self, session_id):
        self.query_params = {"session_id": session_id}
        self.incoming = asyncio.Queue()

    async def accept(self):
        pass

    async def receive_text(self):
        value = await self.incoming.get()
        if value is None:
            raise WebSocketDisconnect()
        return json.dumps(value)

    async def close(self, code):
        self.closed = code


@pytest.mark.parametrize("backend", ["sqlite"])
def test_http_ws_related_sessions_open_new_sid_and_preserve_source(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, session, _ = await history_source(monkeypatch, tmp_path, "standalone")
            original = deepcopy(session.to_dict())
            app = FastAPI()
            app.include_router(router)
            app.state.session_manager = manager
            base = f"/api/sessions/{session.session_id}"
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                result = await client.post(base + "/fork", json={"user_index": 2})
                assert result.status_code == 200, result.text
                child_sid = result.json()["session_id"]
                assert child_sid != session.session_id and "branch_id" not in result.json()
                related = (await client.get(base + "/related-sessions")).json()
                assert {entry["session_id"] for entry in related["sessions"]} == {session.session_id, child_sid}
                assert (await client.get(base + "/related-sessions/" + child_sid)).json()["session_id"] == child_sid
                assert session.to_dict() == original
                assert (await client.post(base + "/checkpoint-branches/switch", json={"branch_id": child_sid})).json()["session_id"] == child_sid
                monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
                response = await client.post(base + "/fork", json={"user_index": 1})
                assert response.status_code == 409 and response.json()["detail"]["code"] == "checkpoint_disabled"
                assert (await client.get(base + "/related-sessions/" + child_sid)).status_code == 200
                monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True)
                bus, socket = Bus(), BranchSocket(session.session_id)
                monkeypatch.setattr(ws_handlers, "event_bus", bus)
                connection = asyncio.create_task(ws_handlers.handle_chat_ws(socket, SimpleNamespace(session_manager=manager)))
                try:
                    await eventually(lambda: any(event["type"] == "snapshot" for event in bus.events))
                    await socket.incoming.put({"type": "related_sessions"})
                    await eventually(lambda: any(event["type"] == "related_sessions" for event in bus.events))
                    await socket.incoming.put({"type": "open_related_session", "target_session_id": child_sid})
                    await eventually(lambda: any(event.get("type") == "checkpoint_branch" and event.get("session_id") == child_sid for event in bus.events))
                    await socket.incoming.put({"type": "related_sessions", "session_id": child_sid})
                    await eventually(lambda: any(event.get("code") == "session_entry_forbidden" for event in bus.events))
                    assert session.to_dict() == original
                finally:
                    await socket.incoming.put(None)
                    await connection
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_inherited_record_http_ws_can_refork_after_source_delete(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            result = await manager.fork_session_checkpoint(source.session_id, source.record[-2]["id"])
            target = manager.get_session(result["session_id"])
            inherited_id, source_id = target.record[0]["id"], source.session_id
            assert (await manager.delete_session(source_id))["success"]
            workflow._get_task_path(source.workflow_id, source.task_id).unlink()
            app = FastAPI()
            app.include_router(router)
            app.state.session_manager = manager
            before = deepcopy(target.to_dict())
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post(f"/api/sessions/{target.session_id}/checkpoint-branches", json={"message_id": inherited_id})
                assert response.status_code == 200, response.text
                assert response.json()["source_session_id"] == target.session_id
                assert response.json()["session_id"] not in {target.session_id, source_id}
                assert response.json()["root_session_id"] == source_id
                assert target.to_dict() == before
            bus, socket = Bus(), BranchSocket(target.session_id)
            monkeypatch.setattr(ws_handlers, "event_bus", bus)
            connection = asyncio.create_task(ws_handlers.handle_chat_ws(socket, SimpleNamespace(session_manager=manager)))
            try:
                await eventually(lambda: any(event["type"] == "snapshot" for event in bus.events))
                # Snapshot loading may fill optional native-ID display refs;
                # compare the rejected command against its actual read view.
                before = deepcopy(target.to_dict())
                await socket.incoming.put({"type": "fork_checkpoint", "message_id": inherited_id})
                await eventually(lambda: any(event.get("type") == "checkpoint_branch" and event.get("source_session_id") == target.session_id for event in bus.events))
                result = next(event for event in bus.events if event.get("type") == "checkpoint_branch" and event.get("source_session_id") == target.session_id)
                assert result["session_id"] not in {source_id, target.session_id}
                assert target.to_dict() == before
            finally:
                await socket.incoming.put(None)
                await connection
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("active", ["task", "downstream"])
def test_legacy_workflow_fork_and_open_http_ws_keep_task_gate_without_mutation(monkeypatch, tmp_path, backend, active):
    from src.workflow.definition import NodeExecutionState
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            child = await manager.fork_session_checkpoint(source.session_id, user_index=2)
            source.runtime_scope, source.lifecycle_profile = "interactive", "historical_conversation"
            await source.async_save(force=True, strict=True)
            task = workflow._load_task(source.workflow_id, source.task_id)
            if active == "task":
                task.status = "running"
            else:
                task.node_states["writer"].child_states["downstream"] = NodeExecutionState(node_id="downstream", status="running")
            workflow._save_task(task)
            source_path = tmp_path / f"{source.session_id}.json"
            task_path = workflow._get_task_path(source.workflow_id, source.task_id)
            before = source_path.read_bytes(), task_path.read_bytes(), set(manager.sessions)
            app = FastAPI()
            app.include_router(router)
            app.state.session_manager = manager
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
                base = f"/api/sessions/{source.session_id}"
                responses = [
                    await http.post(base + "/fork", json={"user_index": 1}),
                    await http.post(base + "/checkpoint-branches/switch", json={"branch_id": child["session_id"]}),
                    await http.get(base + "/related-sessions/" + child["session_id"]),
                    await http.get(f"/api/sessions/{child['session_id']}/related-sessions/{source.session_id}"),
                ]
                assert all(response.status_code == 409 and response.json()["detail"]["code"] == "task_running" for response in responses)
            bus, socket = Bus(), BranchSocket(source.session_id)
            monkeypatch.setattr(ws_handlers, "event_bus", bus)
            connection = asyncio.create_task(ws_handlers.handle_chat_ws(socket, SimpleNamespace(session_manager=manager)))
            try:
                await eventually(lambda: any(event.get("type") == "snapshot" for event in bus.events))
                for index, command in enumerate([
                    {"type": "fork_checkpoint", "user_index": 1},
                    {"type": "switch_checkpoint_branch", "branch_id": child["session_id"]},
                    {"type": "open_related_session", "target_session_id": child["session_id"]},
                ], 1):
                    await socket.incoming.put(command)
                    await eventually(lambda: sum(event.get("code") == "task_running" for event in bus.events) == index)
            finally:
                await socket.incoming.put(None)
                await connection
            assert (source_path.read_bytes(), task_path.read_bytes(), set(manager.sessions)) == before
    asyncio.run(scenario())


# Check each missing identifier in both current and historical scope.
# Alternate permissive and internal policies and exercise both stores.
@pytest.mark.parametrize("backend,legacy,missing,policy", [
    ("sqlite", False, "workflow_id", "public"),
    ("sqlite", True, "workflow_id", "internal_only"),
    ("sqlite", False, "task_id", "public"),
    ("sqlite", True, "task_id", "public"),
    ("sqlite", False, "node_id", "internal_only"),
    ("sqlite", True, "node_id", "public"),
])
def test_workflow_scope_missing_identity_cannot_fall_back_to_controller_fork(monkeypatch, tmp_path, backend, missing, policy, legacy):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            if legacy:
                source.runtime_scope, source.lifecycle_profile = "interactive", "historical_conversation"
            setattr(source, missing, "")
            monkeypatch.setattr(workflow, "get_workflow_execution_policy", lambda _wid: policy)
            before = (tmp_path / f"{source.session_id}.json").read_bytes(), set(manager.sessions)
            app = FastAPI()
            app.include_router(router)
            app.state.session_manager = manager
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
                result = await http.post(f"/api/sessions/{source.session_id}/fork", json={"user_index": 1})
                manual = await http.post(f"/api/sessions/{source.session_id}/message", json={"message": "cannot activate damaged original"})
            assert result.status_code in {403, 409} and not result.json().get("success", False)
            assert manual.status_code in {403, 409} and not manual.json().get("success", False)
            assert ((tmp_path / f"{source.session_id}.json").read_bytes(), set(manager.sessions)) == before
    asyncio.run(scenario())
