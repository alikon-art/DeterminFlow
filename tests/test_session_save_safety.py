"""Generic v1 save and identity checks need no conversation-v2 runtime."""
from __future__ import annotations

import asyncio
import json

import pytest

from src.agent.session import AgentSession, _persistence_manager
from src.agent.session_catalog import SessionCatalog
from src.agent.session_final_save import final_runtime_save
from src.agent.session_manager import SessionManager


def test_repeated_cancellation_drains_final_save_without_detaching(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)

    async def scenario():
        started, finish = asyncio.Event(), asyncio.Event()
        session = AgentSession(session_id="save-cancellation")
        manager = SessionManager()
        manager.register_runtime_session(session)

        async def save(**kwargs):
            assert kwargs == {"force": True, "strict": True}
            started.set()
            await finish.wait()
            session._save_dirty = False

        monkeypatch.setattr(session, "async_save", save)
        work = asyncio.create_task(final_runtime_save(session))
        await started.wait()
        for _ in range(3):
            work.cancel()
            await asyncio.sleep(0)
            assert not work.done()
            assert manager.sessions[session.session_id] is session
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert manager.sessions[session.session_id] is session
        _persistence_manager.unregister(session.session_id)

    asyncio.run(scenario())


def test_detach_refuses_dirty_flushing_or_replaced_owner():
    async def scenario():
        session = AgentSession(session_id="owned")
        manager = SessionManager()
        manager.register_runtime_session(session)
        try:
            session._save_dirty = True
            assert not manager.detach_saved_runtime_session("owned", expected_session=session)
            session._save_dirty = False
            async with session._save_lock:
                assert not manager.detach_saved_runtime_session("owned", expected_session=session)
            replacement = AgentSession(session_id="owned")
            manager.register_runtime_session(replacement)
            assert not manager.detach_saved_runtime_session("owned", expected_session=session)
            assert manager.sessions["owned"] is replacement
        finally:
            _persistence_manager.unregister("owned")

    asyncio.run(scenario())


def test_cold_refresh_and_eviction_cannot_unregister_a_flushing_owner():
    async def scenario():
        manager = SessionManager(cold_cache_max_entries=1)
        flushing = AgentSession(session_id="cold-flushing")
        dirty = AgentSession(session_id="cold-dirty")
        for session in (flushing, dirty):
            manager.register_runtime_session(session)
            _persistence_manager.register(session)
            manager._cold_session_lru[session.session_id] = None
        dirty._save_dirty = True
        try:
            async with flushing._save_lock:
                assert flushing._save_dirty is False
                assert manager.refresh_external_session(flushing.session_id) is False
                manager._evict_cold_sessions()
                assert manager.sessions[flushing.session_id] is flushing
                assert _persistence_manager._sessions[flushing.session_id] is flushing
            manager._evict_cold_sessions()
            assert flushing.session_id not in manager.sessions
            assert flushing.session_id not in _persistence_manager._sessions
        finally:
            for session in (flushing, dirty):
                _persistence_manager.unregister(session.session_id)

    asyncio.run(scenario())


def test_detach_does_not_unregister_a_different_persistence_owner():
    manager = SessionManager()
    session = AgentSession(session_id="persisted-replacement")
    manager.register_runtime_session(session)
    replacement = AgentSession(session_id=session.session_id)
    _persistence_manager.register(replacement)
    try:
        assert manager.detach_saved_runtime_session(session.session_id, expected_session=session) is False
        assert manager.sessions[session.session_id] is session
        assert _persistence_manager._sessions[session.session_id] is replacement
    finally:
        _persistence_manager.unregister(session.session_id)


@pytest.mark.parametrize("bad_data", [[], {"session_id": "another"}])
def test_catalog_invalid_identity_keeps_original_file(tmp_path, bad_data):
    path = tmp_path / "original.json"
    raw = json.dumps(bad_data)
    path.write_text(raw)
    catalog = SessionCatalog()
    assert catalog.scan(tmp_path) == {"scanned": 0, "errors": 1}
    assert catalog.refresh(tmp_path, "original") is False
    assert path.read_text() == raw
    assert len(catalog) == 0


def test_startup_does_not_run_history_pruning(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", tmp_path)
    manager = SessionManager()
    monkeypatch.setattr(manager, "_prune_terminal_workflow_history",
                        lambda: pytest.fail("Runtime startup must not run history pruning"))
    manager.load_sessions()
    assert manager.get_total_session_count() == 0


# --- Merged from test_session_history_preservation.py ---
"""Automatic catalog maintenance must never remove historical session data."""


import json

import pytest

from src.agent.session_catalog import SessionCatalog


@pytest.mark.parametrize("max_entries", [0, 1, 300])
def test_legacy_prune_preserves_files_and_catalog(tmp_path, max_entries, monkeypatch):
    expected = {}
    for index in range(3):
        session_id = f"workflow-{index}"
        path = tmp_path / f"{session_id}.json"
        content = json.dumps({
            "session_id": session_id,
            "session_type": "sub",
            "runtime_scope": "workflow",
            "status": "completed",
            "record": [{"type": "assistant", "content": f"history-{index}"}],
        }).encode()
        path.write_bytes(content)
        expected[session_id] = content

    catalog = SessionCatalog()
    assert catalog.scan(tmp_path) == {"scanned": 3, "errors": 0}

    def forbidden_unlink(*_args, **_kwargs):
        pytest.fail("automatic history maintenance must not unlink session files")

    monkeypatch.setattr(type(tmp_path), "unlink", forbidden_unlink)
    result = catalog.prune_terminal_workflow_history(
        tmp_path,
        max_entries=max_entries,
        protected_session_ids=(),
        can_delete=lambda _metadata: True,
    )

    assert result == {"eligible": 3, "deleted": [], "deleted_bytes": 0, "errors": 0}
    assert {entry.session_id for entry in catalog.values()} == set(expected)
    for session_id, content in expected.items():
        assert (tmp_path / f"{session_id}.json").read_bytes() == content


# --- Merged from test_session_summary_identity.py ---
"""Session filtering must not change when inspection loads a cold session."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionMetadata
from src.agent.session_manager import SessionManager
from src.web.api_routes import router
from src.web.event_bus import event_bus
from src.web.ws_handlers import _push_status_updates


@pytest.mark.parametrize("runtime_scope,profile,owner", [
    ("interactive", "historical_conversation", "example-assistant"),
    ("workflow", "task", ""),
    ("interactive", "task", ""),
])
def test_resident_summary_preserves_catalog_identity(runtime_scope, profile, owner):
    session = AgentSession(
        runtime_scope=runtime_scope,
        lifecycle_profile=profile,
        resource_owner=owner,
    )
    summary = session.get_summary()
    catalog_summary = SessionMetadata.from_session(session).to_summary()

    for key in ("runtime_scope", "lifecycle_profile", "resource_owner"):
        assert summary[key] == catalog_summary[key]


@pytest.mark.parametrize("cache_size", [1, 4])
def test_clicking_conversations_keeps_rest_and_websocket_filter_membership(
    tmp_path, monkeypatch, cache_size,
):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
    identities = {
        "history-one": ("interactive", "historical_conversation", ""),
        "history-two": ("interactive", "historical_conversation", ""),
        "history-three": ("interactive", "historical_conversation", ""),
        "workflow": ("workflow", "task", ""),
    }
    for session_id, (scope, profile, owner) in identities.items():
        (tmp_path / f"{session_id}.json").write_text(json.dumps({
            "session_id": session_id,
            "session_type": "sub",
            "status": "completed",
            "agent_type": "default",
            "runtime_scope": scope,
            "lifecycle_profile": profile,
            "resource_owner": owner,
            "record": [{"id": "reply", "type": "assistant", "content": "saved reply"}],
            "context": {"messages": []},
        }), encoding="utf-8")
    manager = SessionManager(cold_cache_max_entries=cache_size)
    manager._session_catalog.scan(tmp_path)
    app = FastAPI()
    app.state.session_manager = manager
    app.include_router(router)

    def assert_identity(rows):
        actual = {
            row["session_id"]: tuple(row.get(key) for key in (
                "runtime_scope", "lifecycle_profile", "resource_owner",
            ))
            for row in rows
        }
        assert actual == identities
        assert {row["session_id"] for row in rows
                if row.get("lifecycle_profile") == "historical_conversation"} == {
            "history-one", "history-two", "history-three",
        }

    updates = []

    def capture_status(_ws, payload):
        updates.append(payload)
        return False  # One update, without the periodic sleep.

    monkeypatch.setattr(event_bus, "enqueue_to_ws", capture_status)
    try:
        with TestClient(app) as client:
            assert_identity(client.get("/api/sessions").json()["sessions"])
            assert not manager.sessions
            for session_id in [*identities, "history-one"]:
                detail = client.get(f"/api/sessions/{session_id}")
                assert detail.status_code == 200
                assert detail.json()["messages"][0]["content"] == "saved reply"
                assert session_id in manager.sessions
                assert_identity(client.get("/api/sessions").json()["sessions"])
                asyncio.run(_push_status_updates(
                    object(), SimpleNamespace(session_manager=manager),
                ))
                assert_identity(updates[-1]["data"]["sessions"])
                assert updates[-1]["data"]["main_session_id"] is None
                assert updates[-1]["data"]["main_sessions"] == []
            assert len(manager._cold_session_lru) == cache_size
    finally:
        for session_id in identities:
            session_module._persistence_manager.unregister(session_id)
