"""Startup builds the session catalog from the index; files are read only as fallback."""
from __future__ import annotations

import asyncio
from datetime import datetime
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionCatalog, SessionMetadata
from src.agent.session_manager import SessionManager
from src.session_index import IndexNotInitialized, SessionIndexStore
from src.session_index import sync
from src.session_index.journal import PendingJournal
from src.session_index.maintenance import SessionIndexMaintenance
from src.session_index.models import now_microseconds, public_session, session_projection
from src.web.event_bus import event_bus
from tests.test_session_index_store import database  # noqa: F401  (parametrized backend fixture)
from tests.test_session_residency import _write_session


OWNER = "test-extension"
HYDRATION_LOGGER = "src.agent.session_catalog_hydration"


@pytest.fixture
def indexed_sessions(database, monkeypatch):  # noqa: F811
    """A real index bound to a temporary data root, resolved like production."""
    data_dir = database.root
    sessions_dir = data_dir / "sessions"
    sessions_dir.mkdir(parents=True)
    store = SessionIndexStore(database.settings, data_dir, connection_factory=database.connect)
    initialized: list[bool] = []

    def default_store(root):
        if Path(root).resolve() != data_dir.resolve():
            return None
        if not initialized:
            store.initialize()
            initialized.append(True)
        return store

    monkeypatch.setattr(session_module, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(sync, "index_enabled", lambda: True)
    monkeypatch.setattr(sync, "_get_default_store", default_store)

    def index_all():
        default_store(data_dir)
        maintenance = SessionIndexMaintenance(store)
        restart = True
        while True:
            result = maintenance.backfill("session", limit=1000, restart=restart)
            restart = False
            if result["scan_complete"]:
                return result

    yield SimpleNamespace(store=store, sessions_dir=sessions_dir, data_dir=data_dir,
                          index_all=index_all, initialize=lambda: default_store(data_dir))
    for path in sessions_dir.glob("*.json"):
        session_module._persistence_manager.unregister(path.stem)


@pytest.fixture
def legacy_scan_sessions(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setattr(session_module, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(sync, "index_enabled", lambda: False)
    yield sessions_dir
    for path in sessions_dir.glob("*.json"):
        session_module._persistence_manager.unregister(path.stem)


def _write_raw(sessions_dir: Path, session_id: str, **fields) -> None:
    data = {
        "session_id": session_id, "session_type": "sub", "status": "completed",
        "created_at": "2026-08-04T00:00:00.000000+00:00",
        "updated_at": f"2026-08-04T00:00:{len(session_id):02d}.000000+00:00",
        "record": [{"id": "msg_00001", "type": "user", "content": "input"},
                   {"id": "msg_00002", "type": "assistant", "content": "result"}],
    }
    data.update(fields)
    (sessions_dir / f"{session_id}.json").write_text(json.dumps(data), encoding="utf-8")


def _write_mixed_directory(sessions_dir: Path) -> None:
    _write_session(sessions_dir, "chat-main", session_type="main", runtime_scope="interactive")
    _write_session(sessions_dir, "wf-finished", session_type="main", workflow_id="wf-novel",
                   task_id="task-old", task_description="Workflow: wf-novel")
    _write_session(sessions_dir, "wf-running", session_type="main", status="running",
                   workflow_id="wf-novel", task_id="task-live", task_description="Workflow: wf-novel")
    _write_session(sessions_dir, "sub-finished", session_type="sub", parent_id="wf-finished",
                   workflow_id="wf-novel", task_id="task-old")
    _write_raw(sessions_dir, "detached-1", runtime_scope="interactive", lifecycle_profile="detached_conversation",
               resource_owner=OWNER, external_ref="ref-1", model_id="relay:plain")
    _write_raw(sessions_dir, "restricted-1", runtime_scope="interactive",
               session_checkpoint={"creation_state": "building"})
    (sessions_dir / "corrupt.json").write_text("not json", encoding="utf-8")
    _write_raw(sessions_dir, "rt-x", session_type="roundtable")


def _normalized(summary: dict) -> dict:
    result = dict(summary)
    for key in ("created_at", "updated_at"):
        result[key] = datetime.fromisoformat(result[key]) if result[key] else None
    return result


def _record_protection(monkeypatch) -> list[str]:
    protected: list[str] = []
    monkeypatch.setattr(event_bus, "protect_history_session", protected.append)
    return protected


def _forbid_scan(monkeypatch) -> None:
    monkeypatch.setattr(SessionCatalog, "scan", lambda self, directory: pytest.fail("startup scanned session files"))


def test_hydration_matches_legacy_scan_for_mixed_directory(indexed_sessions, monkeypatch):
    _write_mixed_directory(indexed_sessions.sessions_dir)
    indexed_sessions.index_all()
    legacy = SessionCatalog()
    legacy.scan(indexed_sessions.sessions_dir)
    # The offline backfill projects every file in the directory, roundtable
    # files included; only later roundtable saves bypass the index.
    expected = {m.session_id: _normalized(m.to_summary()) for m in legacy.values()}
    assert "corrupt" not in expected and "rt-x" in expected
    _forbid_scan(monkeypatch)
    protected = _record_protection(monkeypatch)

    for scope, hot in ((None, {"chat-main", "wf-running"}), ("interactive", {"chat-main"}), ("catalog", set())):
        manager = SessionManager(cold_cache_max_entries=2)
        manager.load_sessions(hot_runtime_scope=scope)
        assert set(manager.sessions) == hot, scope
        if scope == "catalog":
            entries = {m.session_id: m for m in manager._session_catalog.values()}
            assert {sid: _normalized(m.to_summary()) for sid, m in entries.items()} == expected
            assert all(not m.model_fields_loaded for m in entries.values())
            assert entries["detached-1"].checkpoint_restricted
            assert entries["restricted-1"].checkpoint_restricted and entries["restricted-1"].status == "completed"
            assert entries["sub-finished"].persisted_status == "completed"
            assert entries["wf-running"].runtime_scope == "workflow"
        for session in manager.sessions.values():
            session_module._persistence_manager.unregister(session.session_id)
    assert protected.count("restricted-1") == 3 and set(protected) == {"restricted-1", "detached-1"}


def test_executor_process_never_backfills(indexed_sessions, monkeypatch, caplog):
    _write_mixed_directory(indexed_sessions.sessions_dir)
    indexed_sessions.initialize()
    monkeypatch.setattr(SessionIndexMaintenance, "backfill",
                        lambda *args, **kwargs: pytest.fail("executor ran index maintenance"))
    caplog.set_level(logging.WARNING, logger=HYDRATION_LOGGER)

    manager = SessionManager()
    manager.load_sessions(hot_runtime_scope="catalog")

    assert len(manager._session_catalog) == 7
    assert indexed_sessions.store.projection_status("session", include_pending=False)["coverage_state"] == "unbuilt"
    assert "reason=coverage_unbuilt" in caplog.text


def test_controller_backfills_unbuilt_index_then_hydrates(indexed_sessions, monkeypatch, caplog):
    _write_mixed_directory(indexed_sessions.sessions_dir)
    indexed_sessions.initialize()
    _forbid_scan(monkeypatch)
    caplog.set_level(logging.INFO, logger=HYDRATION_LOGGER)

    manager = SessionManager(cold_cache_max_entries=2)
    manager.load_sessions(hot_runtime_scope="interactive")

    status = indexed_sessions.store.projection_status("session", include_pending=False)
    assert status["coverage_state"] == "scanned"
    assert status["state"] == "repair_required"  # the corrupt file stays a visible source error
    ids = {m.session_id for m in manager._session_catalog.values()}
    assert ids == {"chat-main", "wf-finished", "wf-running", "sub-finished", "detached-1", "restricted-1", "rt-x"}
    assert set(manager.sessions) == {"chat-main"}
    assert "startup backfill" in caplog.text and "hydrated from the session index" in caplog.text
    assert "directory scan" not in caplog.text


def test_controller_resumes_interrupted_backfill(indexed_sessions, monkeypatch):
    for index in range(5):
        _write_session(indexed_sessions.sessions_dir, f"s{index}", session_type="sub", workflow_id="wf", task_id="t")
    indexed_sessions.initialize()
    first = SessionIndexMaintenance(indexed_sessions.store).backfill("session", limit=2)
    assert first["scan_complete"] is False
    assert indexed_sessions.store.projection_status("session", include_pending=False)["coverage_state"] == "building"
    _forbid_scan(monkeypatch)

    manager = SessionManager()
    manager.load_sessions()

    assert indexed_sessions.store.projection_status("session", include_pending=False)["complete"] is True
    assert {m.session_id for m in manager._session_catalog.values()} == {f"s{index}" for index in range(5)}


def test_rows_for_removed_files_do_not_survive_the_first_backfill(indexed_sessions, monkeypatch):
    live = AgentSession(session_id="live", session_type="main")
    live.save()
    gone = AgentSession(session_id="gone", session_type="main")
    gone.save()
    (indexed_sessions.sessions_dir / "gone.json").unlink()
    # A row written by live synchronisation before the index was ever complete.
    with indexed_sessions.store._connection(write=True) as connection:
        indexed_sessions.store._set_meta(connection, "projection:session", {
            "format_version": 1, "coverage_state": "unbuilt", "state": "unbuilt"})
    _forbid_scan(monkeypatch)

    manager = SessionManager()
    manager.load_sessions()

    assert {m.session_id for m in manager._session_catalog.values()} == {"live"}
    assert indexed_sessions.store.status()["unknown_sessions"] == 1


# Each backend covers disabled indexing, connection error, missing schema,
# excessive pending work and unreadable pending evidence.
@pytest.mark.parametrize("failure", ["disabled", "store_error", "not_initialized", "pending_overflow", "pending_unknown"])
def test_startup_falls_back_to_directory_scan(indexed_sessions, monkeypatch, caplog, failure):
    _write_session(indexed_sessions.sessions_dir, "chat-main", session_type="main", runtime_scope="interactive")
    indexed_sessions.index_all()
    caplog.set_level(logging.WARNING, logger=HYDRATION_LOGGER)
    if failure == "disabled":
        monkeypatch.setattr(sync, "index_enabled", lambda: False)
        monkeypatch.setattr(sync, "_get_default_store", lambda root: pytest.fail("disabled index was resolved"))
        expected = "reason=index_disabled"
    elif failure == "store_error":
        def broken(root):
            raise ConnectionError("dsn=postgres://secret@host/db")
        monkeypatch.setattr(sync, "_get_default_store", broken)
        expected = "reason=ConnectionError"
    elif failure == "not_initialized":
        def not_initialized():
            raise IndexNotInitialized("session index database is not initialized")
        monkeypatch.setattr(indexed_sessions.store, "verify", not_initialized)
        expected = "reason=IndexNotInitialized"
    elif failure == "pending_overflow":
        journal = PendingJournal(indexed_sessions.data_dir)
        for index in range(129):
            journal.prepare("session", indexed_sessions.sessions_dir / f"pending-{index}.json", 1)
        expected = "reason=IndexIncomplete"
    else:
        pending = indexed_sessions.data_dir / ".session-index" / "pending"
        pending.mkdir(parents=True, exist_ok=True)
        (pending / "bad.json").write_text("garbage", encoding="utf-8")
        expected = "reason=IndexIncomplete"

    manager = SessionManager()
    manager.load_sessions(hot_runtime_scope="interactive")

    assert set(manager.sessions) == {"chat-main"}
    assert expected in caplog.text
    assert "secret" not in caplog.text


def test_delete_session_removes_file_index_row_and_pending_intent(indexed_sessions, monkeypatch, caplog):
    store = indexed_sessions.store
    AgentSession(session_id="doomed", session_type="sub").save()
    AgentSession(session_id="kept", session_type="sub").save()
    assert store.replace_references("task", "wf/task", [{"session_id": "doomed", "slot": "main_session_id"}],
                                    source_revision=1)
    journal = PendingJournal(indexed_sessions.data_dir)
    journal.prepare("session", indexed_sessions.sessions_dir / "doomed.json", 2)
    manager = SessionManager()
    manager.load_sessions()
    assert manager.get_session("doomed") is not None  # hidden by the intent, found by single-file refresh

    result = asyncio.run(manager.delete_session("doomed"))

    assert result["success"] is True
    assert not (indexed_sessions.sessions_dir / "doomed.json").exists()
    assert journal.pending_paths(5) == []
    assert store.get_session("doomed") is None
    assert store.projection_status("session")["complete"] is True
    assert [row["session_id"] for row in store.get_references("doomed")] == ["doomed"]
    assert manager.get_session("doomed") is None

    def failing_delete(self, session_id):
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(SessionIndexStore, "delete_session", failing_delete)
    caplog.set_level(logging.WARNING, logger="src.session_index.sync")
    result = asyncio.run(manager.delete_session("kept"))
    assert result["success"] is True
    assert not (indexed_sessions.sessions_dir / "kept.json").exists()
    assert "Session index delete deferred" in caplog.text


def test_get_session_refreshes_single_file_on_catalog_miss(indexed_sessions, monkeypatch):
    indexed_sessions.initialize()
    _forbid_scan(monkeypatch)
    manager = SessionManager()
    manager.load_sessions()
    assert manager.get_total_session_count() == 0

    _write_session(indexed_sessions.sessions_dir, "late", session_type="main", runtime_scope="interactive")
    _write_session(indexed_sessions.sessions_dir, "gone", session_type="main", runtime_scope="interactive")
    (indexed_sessions.sessions_dir / "gone.json").unlink()

    assert manager.get_session("late") is not None
    assert manager._session_catalog.get("late") is not None
    assert manager.get_session("gone") is None
    assert manager.get_session("../escape") is None


def test_refresh_loads_model_fields_of_index_sourced_entry(indexed_sessions, monkeypatch):
    _write_raw(indexed_sessions.sessions_dir, "sub-1", runtime_scope="interactive",
               model_id="relay:plain", model_params={"temperature": 0.1})
    indexed_sessions.index_all()
    _forbid_scan(monkeypatch)
    manager = SessionManager()
    manager.load_sessions()
    assert manager._session_catalog.get("sub-1").model_fields_loaded is False

    manager._session_catalog.refresh(indexed_sessions.sessions_dir, "sub-1")

    entry = manager._session_catalog.get("sub-1")
    assert (entry.model_id, entry.model_params) == ("relay:plain", {"temperature": 0.1})
    assert manager._session_catalog.get("sub-1").model_fields_loaded is True


@pytest.mark.parametrize("data", [
    {"session_id": "x", "session_type": "main", "status": "streaming", "task_description": "Chat",
     "agent_type": "main", "created_at": "2026-08-04T00:00:00.000000+00:00",
     "updated_at": "2026-08-04T00:00:01.500000+00:00",
     "record": [{"type": "system_prompt", "content": "s"}, {"type": "user", "content": "q"},
                {"type": "assistant", "content": "a" * 300}]},
    {"session_id": "x", "session_type": "sub", "status": "running", "workflow_id": "wf", "task_id": "t",
     "node_id": "n", "parent_id": "p", "workspace_path": "/tmp/ws", "created_at": "", "updated_at": None,
     "record": [{"type": "assistant", "content": {"not": "text"}}]},
    {"session_id": "x", "session_type": "sub", "status": "running", "runtime_scope": "interactive",
     "lifecycle_profile": "detached_conversation", "resource_owner": OWNER, "external_ref": "ref",
     "scope_hash": "h", "created_at": "2026-08-04T00:00:00+00:00", "updated_at": "2026-08-04T00:00:02+00:00",
     "record": []},
    {"session_id": "x", "session_type": "main", "status": "completed", "runtime_scope": "interactive",
     "session_checkpoint": {"creation_state": "building"}, "created_at": "2026-08-04T00:00:00.000000+00:00",
     "updated_at": "2026-08-04T00:00:03.000000+00:00", "record": []},
])
def test_from_index_row_matches_from_data(data):
    row = public_session({**session_projection(data, source_path="sessions/x.json", source_revision=1),
                          "indexed_at_us": now_microseconds()})
    from_index = SessionMetadata.from_index_row(row)
    from_file = SessionMetadata.from_data(data)

    indexed, filed = _normalized(from_index.to_summary()), _normalized(from_file.to_summary())
    if not isinstance(data["record"][-1]["content"] if data["record"] else "", str):
        # The index stores previews only for textual assistant content.
        assert indexed.pop("last_message") == "" and filed.pop("last_message") == str({"not": "text"})[:200]
    assert indexed == filed
    for key in ("status", "persisted_status", "runtime_scope", "checkpoint_restricted", "lifecycle_profile",
                "resource_owner", "external_ref", "scope_hash", "task_id", "node_id", "parent_id"):
        assert getattr(from_index, key) == getattr(from_file, key), key
    assert from_index.model_fields_loaded is False and from_file.model_fields_loaded is True
