"""Bounded offline transactions: one connection, atomic progress and retry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import sqlite3
from pathlib import Path
import threading

import pytest

from test_session_index_store import database, store, save, source
from src.session_index import IndexIncomplete, SessionIndexError, SessionIndexStore
from src.session_index.maintenance import SessionIndexMaintenance


class ConnectionTrace:
    def __init__(self, database):
        self.database = database
        self.opened = []
        self.commits = 0
        self.rollbacks = 0
        self.fail_commit = False

    @contextmanager
    def connect(self, settings):
        with self.database.connect(settings) as connection:
            trace = self
            self.opened.append((threading.get_ident(), id(connection)))

            class Tracked:
                def __getattr__(self, name):
                    return getattr(connection, name)

                def commit(self):
                    trace.commits += 1
                    if trace.fail_commit:
                        raise RuntimeError("failure before database commit")
                    connection.commit()

                def rollback(self):
                    trace.rollbacks += 1
                    connection.rollback()

            yield Tracked()


def rows_in_database(store, database):
    with database.connect(database.settings) as connection:
        return connection.execute(f"SELECT COUNT(*) AS count FROM {store._table('df_session_index')}").fetchone()["count"]


@pytest.mark.parametrize("operation", ["backfill", "rebuild"])
def test_successful_offline_batch_uses_one_connection_and_one_commit(store, database, monkeypatch, operation):
    paths = [source(store, name, storage_revision=1)[1] for name in ("a", "b", "c")]
    before = {path: path.read_bytes() for path in paths}
    trace = ConnectionTrace(database)
    monkeypatch.setattr(store, "_connect", trace.connect)
    result = getattr(SessionIndexMaintenance(store), operation)(limit=2)
    assert result["processed"] == result["indexed"] == 2 and not result["scan_complete"]
    assert len(trace.opened) == 1 and trace.commits == 1 and trace.rollbacks == 0
    assert rows_in_database(store, database) == 2
    progress = store.get_meta(f"scan:{operation}:session")
    assert progress["cursor"] == "sessions/b.json" and progress["attempted"] == 2
    second = getattr(SessionIndexMaintenance(store), operation)(limit=2)
    assert second["complete"] and second["indexed"] == 3 and second["processed"] == 1
    assert rows_in_database(store, database) == 3
    assert {path: path.read_bytes() for path in paths} == before


@pytest.mark.parametrize("operation", ["backfill", "rebuild"])
def test_database_statement_failure_rolls_back_every_row_and_cursor_then_retries(store, database, monkeypatch, operation):
    paths = [source(store, name, storage_revision=1)[1] for name in ("a", "b", "c")]
    before = {path: path.read_bytes() for path in paths}
    original = store._execute
    trace = ConnectionTrace(database)
    monkeypatch.setattr(store, "_connect", trace.connect)
    state_before = store.get_meta("projection:session")
    trace.opened.clear()
    trace.commits = 0

    def broken(connection, sql, parameters=()):
        if sql.startswith("INSERT INTO ") and "df_session_index" in sql and parameters[0] == "b":
            return original(connection, "INSERT INTO df_intentionally_absent_batch_table VALUES (1)")
        return original(connection, sql, parameters)

    with monkeypatch.context() as context:
        context.setattr(store, "_execute", broken)
        with pytest.raises(sqlite3.DatabaseError):
            getattr(SessionIndexMaintenance(store), operation)(limit=3)
    assert len(trace.opened) == 1 and trace.commits == 0 and trace.rollbacks == 1
    assert rows_in_database(store, database) == 0
    assert store.get_meta(f"scan:{operation}:session") is None
    assert store.get_meta("projection:session") == state_before
    assert {path: path.read_bytes() for path in paths} == before
    retry = getattr(SessionIndexMaintenance(store), operation)(limit=3)
    assert retry["complete"] and retry["processed"] == retry["indexed"] == 3
    assert rows_in_database(store, database) == 3
    assert store.get_meta(f"scan:{operation}:session")["cursor"] == "sessions/c.json"


def test_source_errors_are_preserved_as_individual_results_in_a_successful_batch(store, database):
    _, a_path = source(store, "a", storage_revision=1)
    _, b_path = source(store, "b", storage_revision=1)
    _, c_path = source(store, "c", storage_revision=1)
    b_path.write_text("{unreadable source JSON")
    before = {path: path.read_bytes() for path in (a_path, b_path, c_path)}
    result = SessionIndexMaintenance(store).backfill(limit=3)
    assert result["scan_complete"] and not result["complete"]
    assert result["indexed"] == 2 and result["errors"] == 1 and result["attempted"] == 3
    assert rows_in_database(store, database) == 2
    errors = store.status()["errors"]
    assert len(errors) == 1 and errors[0]["source_id"] == "b" and errors[0]["error"] == "JSONDecodeError"
    assert store.get_meta("scan:backfill:session")["cursor"] == "sessions/c.json"
    assert {path: path.read_bytes() for path in (a_path, b_path, c_path)} == before


def test_later_database_failure_also_rolls_back_earlier_source_errors_until_retry(store, database, monkeypatch):
    for name in ("a", "b", "c"):
        source(store, name, storage_revision=1)
    (store.data_dir / "sessions/b.json").write_text("{bad source")
    original = store._execute

    def broken(connection, sql, parameters=()):
        if sql.startswith("INSERT INTO ") and "df_session_index" in sql and parameters[0] == "c":
            return original(connection, "INSERT INTO df_intentionally_absent_batch_table VALUES (1)")
        return original(connection, sql, parameters)

    with monkeypatch.context() as context:
        context.setattr(store, "_execute", broken)
        with pytest.raises(sqlite3.DatabaseError):
            SessionIndexMaintenance(store).backfill(limit=3)
    assert rows_in_database(store, database) == 0 and store.status()["source_errors"] == 0
    assert store.get_meta("scan:backfill:session") is None
    result = SessionIndexMaintenance(store).backfill(limit=3)
    assert result["indexed"] == 2 and result["errors"] == 1
    assert store.status()["errors"][0]["source_id"] == "b"


def test_nested_batch_scopes_never_commit_or_expose_partial_work(store, database):
    with store._offline_batch() as outer:
        store.set_meta("test:batch-one", {"value": 1})
        with store._offline_batch() as inner:
            assert inner is outer
            store.set_meta("test:batch-two", {"value": 2})
        with database.connect(database.settings) as observer:
            row = store._execute(observer, f"SELECT value FROM {store._table('df_index_meta')} WHERE key=?",
                                 ("test:batch-one",)).fetchone()
            assert row is None
        assert store.get_meta("test:batch-two") == {"value": 2}
    assert store.get_meta("test:batch-one") == {"value": 1}
    assert store.get_meta("test:batch-two") == {"value": 2}


def test_caught_database_error_keeps_batch_rollback_only_and_cleans_up_thread_state(store, database):
    with pytest.raises(SessionIndexError, match="rollback-only"):
        with store._offline_batch():
            store.set_meta("test:must-rollback", {"value": 1})
            try:
                with store._connection(write=True) as connection:
                    connection.execute("INSERT INTO df_intentionally_absent_batch_table VALUES (1)")
            except sqlite3.DatabaseError:
                pass
    assert store.get_meta("test:must-rollback") is None
    store.set_meta("test:ordinary-after-failure", {"value": 2})
    assert store.get_meta("test:ordinary-after-failure") == {"value": 2}


def test_another_thread_uses_its_own_connection_and_cannot_see_the_batch(store, database, monkeypatch):
    trace = ConnectionTrace(database)
    monkeypatch.setattr(store, "_connect", trace.connect)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with store._offline_batch():
            store.set_meta("test:uncommitted", {"value": 1})
            assert executor.submit(store.get_meta, "test:uncommitted").result(timeout=5) is None
            assert len(trace.opened) == 2
            assert trace.opened[0][0] != trace.opened[1][0]
            assert trace.opened[0][1] != trace.opened[1][1]
    assert store.get_meta("test:uncommitted") == {"value": 1}


def test_ordinary_upserts_still_use_separate_immediately_visible_transactions(store, database, monkeypatch):
    trace = ConnectionTrace(database)
    monkeypatch.setattr(store, "_connect", trace.connect)
    save(store, "a")
    assert rows_in_database(store, database) == 1
    save(store, "b")
    assert rows_in_database(store, database) == 2
    assert len(trace.opened) == trace.commits == 2
    assert not hasattr(store._batch_local, "state")


def test_failure_before_outer_commit_rolls_back_rows_progress_and_coverage(store, database, monkeypatch):
    source(store, "a", storage_revision=1)
    source(store, "b", storage_revision=1)
    trace = ConnectionTrace(database)
    trace.fail_commit = True
    monkeypatch.setattr(store, "_connect", trace.connect)
    with pytest.raises(RuntimeError, match="before database commit"):
        SessionIndexMaintenance(store).backfill(limit=2)
    assert trace.commits == 1 and trace.rollbacks == 1
    trace.fail_commit = False
    assert rows_in_database(store, database) == 0
    assert store.get_meta("scan:backfill:session") is None
    result = SessionIndexMaintenance(store).backfill(limit=2)
    assert result["complete"] and result["indexed"] == 2


def test_new_file_before_cursor_requires_explicit_restart_without_automatic_rescan(store):
    source(store, "b", storage_revision=1)
    source(store, "c", storage_revision=1)
    maintenance = SessionIndexMaintenance(store)
    first = maintenance.backfill(limit=1)
    fingerprint = store.get_meta("scan:backfill:session")["directory_fingerprint"]
    assert first["cursor"] == "sessions/b.json" and fingerprint["count"] == 2
    source(store, "a", storage_revision=1)
    changed = maintenance.backfill(limit=1)
    assert changed["restart_required"] and not changed["complete"] and not changed["scan_complete"]
    assert changed["state"] == "building" and changed["processed"] == 0
    assert store.get_meta("scan:backfill:session")["complete"] is False
    assert changed["cursor"] == first["cursor"] and store.status()["sessions"] == 1
    with pytest.raises(IndexIncomplete):
        store.get_session("a")
    assert maintenance.backfill(limit=1)["restart_required"]
    restarted = maintenance.backfill(limit=3, restart=True)
    assert restarted["complete"] and restarted["processed"] == 3
    assert store.status()["sessions"] == 3
    assert store.status()["unknown_sessions"] == 0
    assert all(store.get_session(name)["source_state"] == "ready" for name in ("a", "b", "c"))


def test_deleted_earlier_task_file_blocks_completion_and_retains_its_references(store):
    paths = []
    for task_id in ("a", "b"):
        path = store.data_dir / f"workflows/wf/tasks/{task_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"workflow_id":"wf","task_id":"' + task_id + '","main_session_id":"held-' + task_id + '","node_states":{}}')
        paths.append(path)
    maintenance = SessionIndexMaintenance(store)
    assert maintenance.backfill("task", limit=1)["processed"] == 1
    paths[0].unlink()
    result = maintenance.backfill("task", limit=1)
    assert result["restart_required"] and not result["complete"] and result["processed"] == 0
    assert len(store.get_references("held-a")) == 1
    with pytest.raises(IndexIncomplete):
        store.get_references("absent")
    restarted = maintenance.backfill("task", limit=1, restart=True)
    assert restarted["scan_complete"] and not restarted["complete"]
    assert restarted["state"] == "repair_required"
    rows = store.get_references("held-a")
    assert len(rows) == 1 and rows[0]["complete"] is False
    with pytest.raises(IndexIncomplete):
        store.get_references("absent")


def test_deleted_session_stays_unknown_after_restart_and_existing_sources_recover(store):
    paths = {name: source(store, name, storage_revision=1)[1] for name in ("a", "b")}
    maintenance = SessionIndexMaintenance(store)
    assert maintenance.backfill(limit=1)["cursor"] == "sessions/a.json"
    paths["a"].unlink()
    changed = maintenance.backfill(limit=1)
    assert changed["restart_required"] and changed["processed"] == 0
    restarted = maintenance.backfill(limit=1, restart=True)
    assert restarted["scan_complete"] and not restarted["complete"]
    assert restarted["state"] == "repair_required"
    assert store.get_session("a")["source_state"] == "unknown"
    assert store.get_session("b")["source_state"] == "ready"
    assert store.status()["unknown_sessions"] == 1
    assert store.status()["sessions"] == 2


def test_completed_scan_is_rechecked_after_restart_using_names_without_reading_history(store, database, monkeypatch):
    source(store, "b", storage_revision=1)
    assert SessionIndexMaintenance(store).backfill()["complete"]
    source(store, "a", storage_revision=1)
    restarted = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    original = Path.open

    def guarded(path, *args, **kwargs):
        if path.parent == store.data_dir / "sessions":
            raise AssertionError("completion check opened a source body")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(Path, "open", guarded)
        result = SessionIndexMaintenance(restarted).backfill()
    assert result["restart_required"] and result["processed"] == 0
    assert result["state"] == "building" and not result["complete"]
    assert restarted.status()["sessions"] == 1


@pytest.mark.parametrize("scan_complete", [False, True])
def test_old_scan_without_filename_fingerprint_requires_restart(store, scan_complete):
    source(store, "a", storage_revision=1)
    store.set_meta("scan:backfill:session", {"cursor": "sessions/old.json", "scan_complete": scan_complete, "complete": scan_complete,
                                          "attempted": 1, "indexed": 1, "errors": 0})
    maintenance = SessionIndexMaintenance(store)
    result = maintenance.backfill()
    assert result["restart_required"] and not result["complete"] and result["processed"] == 0
    assert result["cursor"] == "sessions/old.json" and result["state"] == "building"
    assert store.status()["sessions"] == 0
    assert store.get_meta("scan:backfill:session")["complete"] is False
    assert store.get_meta("scan:backfill:session")["scan_complete"] is False
    assert maintenance.backfill(restart=True)["complete"]
    assert store.get_session("a")["source_revision"] == 1


def test_filename_change_during_last_batch_cannot_commit_a_ready_coverage_marker(store, monkeypatch):
    source(store, "b", storage_revision=1)
    source(store, "c", storage_revision=1)
    maintenance = SessionIndexMaintenance(store)
    original = maintenance._repair_source

    def changed(kind, path):
        result = original(kind, path)
        if path.stem == "c":
            source(store, "a", storage_revision=1)
        return result

    monkeypatch.setattr(maintenance, "_repair_source", changed)
    result = maintenance.backfill(limit=2)
    assert result["restart_required"] and result["processed"] == 2
    assert not result["complete"] and result["state"] == "building"
    assert store.status()["sessions"] == 2
    assert store.get_meta("scan:backfill:session")["restart_required"]
    with pytest.raises(IndexIncomplete):
        store.get_session("a")


def test_unchanged_directory_order_does_not_change_the_fingerprint_or_block_completion(store, monkeypatch):
    for name in ("a", "b", "c"):
        source(store, name, storage_revision=1)
    maintenance = SessionIndexMaintenance(store)
    first = maintenance.backfill(limit=2)
    assert not first["complete"]
    fingerprint = store.get_meta("scan:backfill:session")["directory_fingerprint"]
    original = maintenance._source_paths

    def reordered(kind):
        yield from reversed(list(original(kind)))

    monkeypatch.setattr(maintenance, "_source_paths", reordered)
    result = maintenance.backfill(limit=2)
    assert result["complete"] and result["state"] == "ready" and result["processed"] == 1
    assert store.get_meta("scan:backfill:session")["directory_fingerprint"] == fingerprint
