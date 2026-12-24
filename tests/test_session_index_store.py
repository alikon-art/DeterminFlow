"""Real disposable SQL transactions: projections, stale writes and offline repair."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sqlite3
import threading
from types import SimpleNamespace
import uuid

import pytest

from src.session_index import DataRootMismatch, IndexIncomplete, IndexNotInitialized, SessionIndexError, SessionIndexStore
from src.session_index.maintenance import SessionIndexMaintenance
from src.session_index.models import PREVIEW_LIMIT, TITLE_LIMIT, source_fingerprint, utc_microseconds
from src.session_index.schema import MIGRATION_CHECKSUM, MIGRATION_COMPONENT, SCHEMA_VERSION, TABLES
from src.session_index.store import ROOT_ID_FILE


from tests.session_index_database_fixture import (
    database,
    prepared_index_database,
    rollback_store,
    store,
    validating_store,
)


def source(store, session_id="session-a", **overrides):
    data = {"session_id": session_id, "session_type": "main", "status": "completed",
            "resource_owner": "owner-a", "scope_hash": "scope-a", "runtime_scope": "interactive",
            "task_description": "A saved conversation", "created_at": "2026-10-30T01:02:03.123456+00:00",
            "updated_at": "2026-10-30T01:03:04.654321+00:00",
            "record": [{"type": "user", "content": "question"}, {"type": "assistant", "content": "answer"}]}
    data.update(overrides)
    path = store.data_dir / "sessions" / f"{session_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data, path


def save(store, session_id="session-a", revision=1, **overrides):
    overrides.setdefault("storage_revision", revision)
    data, path = source(store, session_id, **overrides)
    store.upsert_session(data, source_path=path, source_revision=revision)
    return data, path


def test_constructor_is_lazy(database):
    before = set(database.root.parent.iterdir())
    SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    assert set(database.root.parent.iterdir()) == before
    assert not database.root.exists()


def test_initialization_adds_only_four_tables_and_keeps_native_data(database):
    store = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    with database.connect(database.settings) as connection:
        connection.execute("CREATE TABLE checkpoints (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        connection.execute("INSERT INTO checkpoints VALUES ('native', 'unchanged')")
    first = store.initialize()
    second = store.initialize()
    assert first == second
    with database.connect(database.settings) as connection:
        assert connection.execute("SELECT payload FROM checkpoints").fetchone()["payload"] == "unchanged"
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        names = {row["name"] for row in rows}
    assert names == {*TABLES, "checkpoints"}


def test_database_refuses_another_root_and_missing_identity(store, database, tmp_path):
    other = tmp_path / "other-data"
    other.mkdir()
    (other / ROOT_ID_FILE).write_text(uuid.uuid4().hex)
    wrong = SessionIndexStore(database.settings, other, connection_factory=database.connect)
    with pytest.raises(DataRootMismatch):
        wrong.initialize()
    (store.data_dir / ROOT_ID_FILE).unlink()
    with pytest.raises(DataRootMismatch):
        store.verify()
    with pytest.raises(DataRootMismatch):
        store.initialize()
    assert not (store.data_dir / ROOT_ID_FILE).exists()


def test_root_identity_survives_a_data_directory_move(store, database, tmp_path):
    moved = tmp_path / "moved-data"
    shutil.move(store.data_dir, moved)
    restored = SessionIndexStore(database.settings, moved, connection_factory=database.connect)
    assert restored.verify()["data_root_identity"] == (moved / ROOT_ID_FILE).read_text().strip()


def test_verify_is_read_only_when_uninitialized(database):
    value = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    with pytest.raises(IndexNotInitialized):
        value.verify()
    for query in (lambda: value.get_session("missing"), lambda: value.list_sessions(),
                  lambda: value.get_references("missing"), lambda: value.get_meta("scan:backfill:session")):
        with pytest.raises(IndexNotInitialized):
            query()
    assert not database.root.exists()
    assert not database.settings.sqlite_path.exists()


def test_source_projection_is_bounded_and_does_not_copy_history(rollback_store):
    data, path = save(rollback_store, task_description="t" * (TITLE_LIMIT + 100),
                      record=[{"type": "system_prompt", "content": "private"},
                              {"type": "compression_divider"}, {"type": "user", "content": "private-user"},
                              {"type": "assistant", "content": "a" * (PREVIEW_LIMIT + 100)}])
    row = rollback_store.get_session("session-a")
    assert row["title"] == "t" * TITLE_LIMIT
    assert row["preview"] == "a" * PREVIEW_LIMIT
    assert row["message_count"] == 2
    assert row["source_path"] == "sessions/session-a.json"
    assert row["created_at_us"] == utc_microseconds(data["created_at"])
    assert row["updated_at"] == data["updated_at"]
    assert row["source_size_bytes"] == path.stat().st_size
    assert row["source_hash"] == source_fingerprint(data)[1]
    assert row["source_hash_kind"] == "canonical-json-utf8-sha256"
    assert not {"record", "context", "system_prompt", "can_delete"} & row.keys()
    assert json.loads(path.read_text()) == data


def test_source_size_tracks_indented_file_bytes_and_hash_tracks_canonical_payload(rollback_store):
    data, path = source(rollback_store, storage_revision=4)
    assert rollback_store.upsert_session(data, source_path=path, source_revision=4)
    compact_size = rollback_store.get_session("session-a")["source_size_bytes"]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8")
    assert rollback_store.upsert_session(data, source_path=path, source_revision=4)
    row = rollback_store.get_session("session-a")
    assert row["source_size_bytes"] == len(path.read_bytes())
    assert row["source_size_bytes"] > source_fingerprint(data)[0]
    assert row["source_size_bytes"] > compact_size
    assert row["source_hash"] == source_fingerprint(data)[1]


def test_malformed_independent_history_stays_restricted_and_never_creates_refs(rollback_store):
    save(rollback_store, external_ref="history:" + "a" * 32,
         record=[{"type": "assistant", "content": "inherited", "inherited_from_session_id": "origin"}])
    row = rollback_store.get_session("session-a")
    assert row["checkpoint_restricted"] is True
    assert row["_checkpoint_restricted"] is True
    assert row["checkpoint_origin"] == {}
    assert rollback_store.get_references("origin") == []


def test_older_source_version_cannot_overwrite_newer_projection(rollback_store):
    _, path = save(rollback_store, revision=8, task_description="latest")
    assert rollback_store.upsert_session({"session_id": "session-a", "task_description": "stale"}, source_path=path, source_revision=7) is False
    assert rollback_store.get_session("session-a")["title"] == "latest"
    assert rollback_store.get_session("session-a")["source_revision"] == 8


def test_equal_revision_can_repair_projection_without_touching_source(store):
    data, path = save(store, revision=8, task_description="original")
    data["task_description"] = "repair"
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    assert store.upsert_session(data, source_path=path, source_revision=8, repair=True)
    assert store.get_session("session-a")["title"] == "repair"
    assert path.read_bytes() == before


def test_equal_revision_conflicting_payload_is_unknown_and_keeps_original_projection(store):
    data, path = save(store, revision=8, task_description="original")
    assert store.upsert_session(data, source_path=path, source_revision=8)
    changed = {**data, "task_description": "unverified conflict"}
    assert store.upsert_session(changed, source_path=path, source_revision=8) is False
    assert store.get_session("session-a")["title"] == "original"
    assert store.get_session("session-a")["source_state"] == "unknown"
    assert store.status()["errors"][0]["error"] == "same_revision_conflict"
    with pytest.raises(ValueError, match="payload"):
        store.upsert_session(changed, source_path=path, source_revision=8, repair=True)


@pytest.mark.parametrize("revision", [-1, True, 1.2, "2", 2**63])
def test_invalid_revisions_are_rejected(validating_store, revision):
    with pytest.raises(ValueError, match="source_revision"):
        validating_store.upsert_session(
            {"session_id": "a"},
            source_path=validating_store.data_dir / "sessions/a.json",
            source_revision=revision,
        )


def test_source_path_and_identity_cannot_escape_root(store, tmp_path):
    with pytest.raises(ValueError, match="root"):
        store.upsert_session({"session_id": "a"}, source_path=tmp_path / "a.json", source_revision=0)
    with pytest.raises(ValueError, match="filename"):
        store.upsert_session({"session_id": "a"}, source_path=store.data_dir / "sessions/b.json", source_revision=0)


def test_empty_reference_sets_keep_revision_across_store_restart(store, database):
    assert store.replace_references("node", "wf/task", [{"session_id": "held", "node_id": "node", "slot": "current"}], source_revision=3)
    assert store.replace_references("node", "wf/task", [], source_revision=4)
    restarted = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    assert restarted.replace_references("node", "wf/task", [{"session_id": "held"}], source_revision=3) is False
    assert restarted.get_references("held") == []


def test_references_survive_absent_or_deleted_session_cache(store, database):
    store.replace_references("task", "wf/task", [{"session_id": "missing"}], source_revision=1)
    assert store.get_references("missing")[0]["ref_owner_id"] == "wf/task"
    save(store, session_id="missing")
    with database.connect(database.settings) as connection:
        connection.execute(f"DELETE FROM {store._table('df_session_index')}")
    assert store.get_session("missing") is None
    assert len(store.get_references("missing")) == 1


def test_owner_reference_replacement_is_atomic_on_partial_insert_failure(store, monkeypatch):
    store.replace_references("task", "wf/task", [{"session_id": "old"}], source_revision=1)
    original = store._execute

    def broken(connection, sql, parameters=()):
        if "INSERT INTO" in sql and "df_session_refs" in sql and parameters[2] == "broken":
            raise RuntimeError("simulated failure after deleting old set")
        return original(connection, sql, parameters)

    with monkeypatch.context() as context:
        context.setattr(store, "_execute", broken)
        with pytest.raises(RuntimeError):
            store.replace_references("task", "wf/task", [{"session_id": "broken"}], source_revision=8)
    assert len(store.get_references("old")) == 1
    assert store.replace_references("task", "wf/task", [], source_revision=2)


def test_concurrent_source_and_reference_versions_converge_to_latest(store):
    revisions = [11, 2, 8, 1, 10, 4, 12, 7]

    def write(revision):
        path = store.data_dir / "sessions/concurrent.json"
        store.upsert_session({"session_id": "concurrent", "task_description": str(revision)},
                             source_path=path, source_revision=revision)
        store.replace_references("node", "wf/task", [] if revision == 12 else [{"session_id": "held"}],
                                 source_revision=revision)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(write, revisions))
    assert store.get_session("concurrent")["source_revision"] == 12
    assert store.get_session("concurrent")["title"] == "12"
    assert store.get_references("held") == []


def test_scope_filters_are_parameterized_and_keyset_pages_are_stable(rollback_store):
    for session_id in ("a", "b", "c", "d", "e"):
        save(rollback_store, session_id=session_id)
    save(rollback_store, session_id="private", resource_owner="other")
    result = []
    cursor = None
    while True:
        page = rollback_store.list_sessions(resource_owner="owner-a", runtime_scope="interactive", scope_hash="scope-a", limit=2, cursor=cursor)
        result.extend(row["session_id"] for row in page["items"])
        cursor = page["next_cursor"]
        if not cursor:
            break
    assert result == ["e", "d", "c", "b", "a"]
    assert rollback_store.list_sessions(resource_owner="' OR 1=1 --")["items"] == []
    assert rollback_store.list_sessions(scope_hash="other")["items"] == []


def test_null_and_timezone_dates_use_exact_deterministic_ordering(rollback_store):
    save(rollback_store, session_id="null", updated_at=None)
    save(rollback_store, session_id="bad", updated_at="not-a-date")
    save(rollback_store, session_id="utc", updated_at="2026-10-30T00:00:00.000001Z")
    save(rollback_store, session_id="east", updated_at="2026-10-30T08:00:00.000002+08:00")
    page = rollback_store.list_sessions(limit=100)
    assert [row["session_id"] for row in page["items"]] == ["east", "utc", "null", "bad"]
    assert rollback_store.get_session("east")["updated_at_us"] - rollback_store.get_session("utc")["updated_at_us"] == 1
    assert rollback_store.get_session("null")["updated_at"] is None


@pytest.mark.parametrize("limit", [0, True, 1001])
def test_invalid_page_limit_fails_before_opening_store(validating_store, limit):
    with pytest.raises(ValueError):
        validating_store.list_sessions(limit=limit)


# Cursor validation uses the initialized store's data-root identity.
@pytest.mark.parametrize("cursor", ["bad!", "e30"])
def test_invalid_page_cursor_fails_before_query(store, cursor):
    with pytest.raises(ValueError):
        store.list_sessions(cursor=cursor)


def test_source_errors_are_visible_preserve_refs_and_repair_clears_them(store):
    data, path = save(store, revision=8)
    store.replace_references("task", "wf/task", [{"session_id": "session-a"}], source_revision=1)
    store.mark_source_error("session", "session-a", source_path=path,
                            error=ValueError("PRIVATE_BODY_AND_PASSWORD"))
    row = store.get_session("session-a")
    assert row["source_state"] == "unknown"
    assert row["source_error"] == "ValueError"
    assert len(store.get_references("session-a")) == 1
    assert store.status()["source_errors"] == 1
    assert "PRIVATE_BODY_AND_PASSWORD" not in json.dumps(store.status())
    assert store.upsert_session(data, source_path=path, source_revision=8)
    assert store.status()["source_errors"] == 0
    assert store.get_session("session-a")["source_state"] == "ready"


def test_stale_error_does_not_downgrade_newer_source(store):
    _, path = save(store, revision=8)
    store.mark_source_error("session", "session-a", source_path=path, error="stale", source_revision=7)
    assert store.get_session("session-a")["source_state"] == "ready"
    assert store.status()["source_errors"] == 0


def test_reserved_root_and_reference_metadata_are_not_overwritable(store):
    for key in ("data_root", "reference:x", "source_error:x"):
        with pytest.raises(ValueError, match="reserved"):
            store.set_meta(key, {})


def test_offline_backfill_is_bounded_resumable_and_preserves_source_bytes(store, database):
    paths = []
    for name in ("a", "b", "c"):
        _, path = source(store, name, storage_revision=4)
        paths.append(path)
    before = {str(path): path.read_bytes() for path in paths}
    first = SessionIndexMaintenance(store).backfill(limit=2)
    assert first["processed"] == 2 and first["complete"] is False
    assert store.status()["sessions"] == 2
    restarted = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    second = SessionIndexMaintenance(restarted).backfill(limit=2)
    assert second["processed"] == 1 and second["complete"] is True
    assert second["attempted"] == 3
    assert SessionIndexMaintenance(restarted).backfill(limit=2)["processed"] == 0
    assert store.status()["sessions"] == 3
    assert {str(path): path.read_bytes() for path in paths} == before


def test_offline_missing_or_corrupt_source_is_unknown_and_references_survive(store):
    _, path = save(store)
    store.replace_references("node", "wf/task", [{"session_id": "session-a"}], source_revision=1)
    path.write_text("{broken")
    outcome = SessionIndexMaintenance(store).repair_source("session", path)
    assert outcome["state"] == "unknown"
    assert store.get_session("session-a")["source_state"] == "unknown"
    path.unlink()
    outcome = SessionIndexMaintenance(store).repair_source("session", path)
    assert outcome["error"] == "FileNotFoundError"
    assert len(store.get_references("session-a")) == 1


def test_rebuild_leaves_native_data_refs_and_migrations_intact(store, database):
    data, path = save(store, revision=3, storage_revision=3)
    store.replace_references("node", "missing-task", [{"session_id": "held"}], source_revision=9)
    with database.connect(database.settings) as connection:
        connection.execute(f"UPDATE {store._table('df_session_index')} SET title='bad projection'")
        connection.execute(f"INSERT INTO {store._table('df_index_meta')} VALUES ('unrelated', '{{}}', 1)")
    result = SessionIndexMaintenance(store).rebuild(limit=1)
    assert result["complete"] is True
    assert store.get_session("session-a")["title"] == data["task_description"]
    assert store.get_references("held")[0]["source_revision"] == 9
    assert store.get_meta("unrelated") == {}
    assert store.verify()["schema_version"] == 1
    assert json.loads(path.read_text()) == data


def test_cli_query_and_offline_requirement(store, capsys):
    from scripts.session_index import main

    save(store)
    assert main(["query", "--resource-owner", "owner-a", "--limit", "1"], store=store) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["items"][0]["session_id"] == "session-a"
    with pytest.raises(SystemExit) as error:
        main(["rebuild"], store=store)
    assert error.value.code == 2


def test_unicode_ids_have_the_same_binary_keyset_order_on_both_backends(rollback_store):
    ids = ["a-", "a_", "Z", "z", "A", "é", "会话"]
    for session_id in ids:
        save(rollback_store, session_id=session_id)
    seen, cursor = [], None
    while True:
        page = rollback_store.list_sessions(limit=2, cursor=cursor)
        seen.extend(row["session_id"] for row in page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert seen == sorted(ids, reverse=True)


def test_cursor_is_bound_to_owner_scope(rollback_store):
    save(rollback_store, session_id="a")
    save(rollback_store, session_id="b")
    cursor = rollback_store.list_sessions(resource_owner="owner-a", scope_hash="scope-a", limit=1)["next_cursor"]
    for filters in ({"resource_owner": "owner-b", "scope_hash": "scope-a"},
                    {"resource_owner": "owner-a", "scope_hash": "scope-b"}, {}):
        with pytest.raises(ValueError, match="cursor"):
            rollback_store.list_sessions(cursor=cursor, **filters)
    page = rollback_store.list_sessions(resource_owner="owner-a", scope_hash="scope-a", cursor=cursor, limit=10)
    assert [row["session_id"] for row in page["items"]] == ["a"]


def test_equal_reference_version_conflicts_preserve_empty_watermark(store):
    assert store.replace_references("task", "wf/task", [], source_revision=0)
    assert store.replace_references("task", "wf/task", [{"session_id": "resurrected"}], source_revision=0) is False
    with pytest.raises(IndexIncomplete):
        store.get_references("resurrected")
    assert store.status()["errors"][0]["error"] == "same_revision_conflict"


def test_offline_legacy_revision_zero_repair_reads_current_source_before_replacing_refs(store):
    path = store.data_dir / "workflows/wf/tasks/task.json"
    path.parent.mkdir(parents=True)
    data = {"workflow_id": "wf", "task_id": "task", "main_session_id": "held", "node_states": {}}
    path.write_text(json.dumps(data))
    store.replace_references("task", "wf/task", [], source_revision=0, source_path=path)
    assert SessionIndexMaintenance(store).repair_source("task", path)["state"] == "indexed"
    assert store.get_references("held")[0]["source_revision"] == 0
    with pytest.raises(ValueError, match="repair set"):
        store.replace_references("task", "wf/task", [], source_revision=0, source_path=path, repair=True)


def test_valid_core_history_origin_is_preserved_as_summary_without_a_dependency(rollback_store):
    origin = {"source_session_id": "source", "source_message_id": "msg_00001",
              "root_session_id": "source", "origin_kind": "workflow", "access_entry": "core",
              "source_resource_owner": "", "scope_hash": "", "source_http_execution_policy": "public",
              "inherited_record_count": 1, "affects_origin_task": False, "tool_allowlist": [],
              "task_id": "original-task", "source_position": "tail"}
    save(rollback_store, resource_owner="", scope_hash="", parent_id=None,
         session_checkpoint={"kind": "standalone", "origin": origin},
         record=[{"type": "assistant", "content": "history", "inherited_from_session_id": "source"}])
    row = rollback_store.get_session("session-a")
    assert row["checkpoint_restricted"] is False
    assert row["source_session_id"] == "source"
    assert row["source_task_id"] == "original-task"
    assert row["affects_origin_task"] is False
    assert row["independent_history"] is True
    assert "source_resource_owner" not in row["checkpoint_origin"]
    assert rollback_store.get_references("source") == []


def test_stale_reference_errors_cannot_downgrade_a_newer_owner(store):
    store.replace_references("node", "wf/task", [], source_revision=8)
    store.mark_source_error("node", "wf/task", error="old failure", source_revision=7)
    assert store.status()["source_errors"] == 0


def test_task_and_cron_offline_repair_replaces_real_sets_and_empty_owners(store):
    task_path = store.data_dir / "workflows/wf/tasks/task.json"
    task_path.parent.mkdir(parents=True)
    task = {"workflow_id": "wf", "task_id": "task", "storage_revision": 3,
            "main_session_id": "main", "node_states": {
                "node": {"session_id": "current", "attempt_history": [{"session_id": "attempt"}],
                         "child_states": {"child": {"session_id": "child"}}},
            }, "input": {"session_id": "arbitrary-input"}}
    task_path.write_text(json.dumps(task))
    sidecar = task_path.with_name("task.meter.json")
    sidecar.write_text('{"not": "a Task"}')
    cron_path = store.data_dir / "cron/jobs.json"
    cron_path.parent.mkdir()
    cron = {"storage_revision": 4, "jobs": [{"id": "job", "last_result_receipt": {"session_id": "cron-result"}}]}
    cron_path.write_text(json.dumps(cron))
    maintenance = SessionIndexMaintenance(store)
    assert maintenance.backfill("task")["attempted"] == 1
    assert maintenance.backfill("cron")["attempted"] == 1
    assert store.get_references("main")[0]["ref_kind"] == "task"
    assert store.get_references("current")[0]["ref_kind"] == "node"
    assert store.get_references("attempt")[0]["source_path"] == "workflows/wf/tasks/task.json"
    assert store.get_references("child")[0]["node_id"] == "child"
    assert store.get_references("cron-result")[0]["ref_owner_id"] == "jobs"
    assert store.get_references("arbitrary-input") == []
    task_path.write_text(json.dumps({"workflow_id": "wf", "task_id": "task", "storage_revision": 5, "node_states": {}}))
    cron_path.write_text(json.dumps({"storage_revision": 6, "jobs": []}))
    assert maintenance.repair_source("task", task_path)["state"] == "indexed"
    assert maintenance.repair_source("cron", cron_path)["state"] == "indexed"
    for session_id in ("main", "current", "attempt", "child", "cron-result"):
        assert store.get_references(session_id) == []
    assert store.replace_references("cron", "jobs", [{"session_id": "cron-result"}], source_revision=4) is False
    with pytest.raises(ValueError, match="sidecar"):
        maintenance.repair_source("task", sidecar)


def test_unknown_task_never_releases_an_existing_owner_set(store):
    task_path = store.data_dir / "workflows/wf/tasks/task.json"
    task_path.parent.mkdir(parents=True)
    store.replace_references("task", "wf/task", [{"session_id": "held"}], source_revision=8, source_path=task_path)
    task_path.write_text(json.dumps({"workflow_id": "wf", "task_id": "task", "storage_revision": 9, "node_states": None}))
    result = SessionIndexMaintenance(store).repair_source("task", task_path)
    assert result["state"] == "unknown"
    assert store.get_references("held")[0]["source_revision"] == 8
    assert store.status()["source_errors"] == 1


def test_rebuild_marks_missing_sessions_and_owners_unknown_without_deleting(store):
    _, path = save(store)
    path.unlink()
    store.replace_references("node", "wf/missing-task", [{"session_id": "held"}], source_revision=3,
                             source_path=store.data_dir / "workflows/wf/tasks/missing-task.json")
    maintenance = SessionIndexMaintenance(store)
    session_result = maintenance.rebuild("session")
    task_result = maintenance.rebuild("task")
    assert session_result["scan_complete"] and not session_result["complete"]
    assert task_result["scan_complete"] and not task_result["complete"]
    assert store.get_session("session-a")["source_state"] == "unknown"
    assert store.status()["unknown_sessions"] == 1
    assert store.status()["source_errors"] == 1
    assert store.get_references("held")[0]["source_revision"] == 3


def test_offline_gate_waits_for_source_writers_before_reading(store, monkeypatch):
    from src.session_index.journal import maintenance_lock

    source(store)
    maintenance = SessionIndexMaintenance(store)
    reached_source = threading.Event()
    worker_started = threading.Event()
    original = maintenance._repair_source

    def observed(*args):
        reached_source.set()
        return original(*args)

    def run():
        worker_started.set()
        return maintenance.backfill()

    monkeypatch.setattr(maintenance, "_repair_source", observed)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with maintenance_lock(store.data_dir):
            future = executor.submit(run)
            assert worker_started.wait(3)
            assert not reached_source.wait(0.05)
        assert future.result(timeout=3)["indexed"] == 1
    assert reached_source.is_set()


def test_backfill_crash_before_progress_commit_repeats_projection_safely(store, monkeypatch):
    paths = [source(store, session_id=name, storage_revision=2)[1] for name in ("a", "b")]
    before = {path: path.read_bytes() for path in paths}
    state_before = store.get_meta("projection:session")
    original = store.set_meta

    def crash(key, value):
        if key.startswith("scan:") and value["cursor"] == "sessions/b.json":
            raise RuntimeError("process ended before batch progress commit")
        return original(key, value)

    with monkeypatch.context() as context:
        context.setattr(store, "set_meta", crash)
        with pytest.raises(RuntimeError):
            SessionIndexMaintenance(store).backfill()
    assert store.get_session("a") is None and store.get_session("b") is None
    assert store.status()["sessions"] == 0
    assert store.get_meta("scan:backfill:session") is None
    assert store.get_meta("projection:session") == state_before
    result = SessionIndexMaintenance(store).backfill()
    assert result["indexed"] == result["attempted"] == result["processed"] == 2
    assert result["complete"] and store.status()["sessions"] == 2
    assert store.get_session("a")["source_revision"] == store.get_session("b")["source_revision"] == 2
    assert {path: path.read_bytes() for path in paths} == before


def test_offline_scan_marks_escaping_symlink_unknown_without_reading_it(store, tmp_path):
    outside = tmp_path / "private.json"
    outside.write_text('{"private": "outside source root"}')
    sessions = store.data_dir / "sessions"
    sessions.mkdir()
    (sessions / "escape.json").symlink_to(outside)
    result = SessionIndexMaintenance(store).backfill()
    assert result["attempted"] == 1 and result["errors"] == 1
    assert result["scan_complete"] is True and result["complete"] is False
    with pytest.raises(IndexIncomplete):
        store.get_session("escape")
    assert store.status()["source_errors"] == 1
    assert "outside source root" not in json.dumps(store.status())


def test_migration_ledger_is_component_scoped_with_a_verified_checksum(store, database):
    table = store._table("df_schema_migrations")
    with database.connect(database.settings) as connection:
        store._execute(connection, f"INSERT INTO {table} (component,version,checksum,applied_at_us) VALUES (?,?,?,?)",
                       ("another_component", 999, "unrelated checksum", 1))
        store._execute(connection, f"INSERT INTO {table} (component,version,checksum,applied_at_us) VALUES (?,?,?,?)",
                       ("another_component", SCHEMA_VERSION, "independent component migration", 2))
        rows = store._execute(connection, f"SELECT component,version,checksum FROM {table} ORDER BY component").fetchall()
    assert len(rows) == 3
    own = next(dict(row) for row in rows if row["component"] == MIGRATION_COMPONENT)
    assert own == {"component": MIGRATION_COMPONENT, "version": SCHEMA_VERSION, "checksum": MIGRATION_CHECKSUM}
    assert store.verify()["schema_version"] == SCHEMA_VERSION
    assert store.initialize()["schema_version"] == SCHEMA_VERSION


@pytest.mark.parametrize(("column", "value"), [("version", 2), ("checksum", "unknown migration")])
def test_initialize_never_relabels_unknown_component_versions_or_checksums(store, database, column, value):
    table = store._table("df_schema_migrations")
    with database.connect(database.settings) as connection:
        store._execute(connection, f"UPDATE {table} SET {column}=? WHERE component=?", (value, MIGRATION_COMPONENT))
    for operation in (store.verify, store.initialize):
        with pytest.raises(SessionIndexError, match="version or checksum"):
            operation()
    with database.connect(database.settings) as connection:
        row = store._execute(connection, f"SELECT {column} FROM {table} WHERE component=?", (MIGRATION_COMPONENT,)).fetchone()
    assert row[column] == value


def test_initialize_refuses_existing_projection_tables_without_its_migration_record(store, database):
    with database.connect(database.settings) as connection:
        store._execute(connection, f"DELETE FROM {store._table('df_schema_migrations')} WHERE component=?", (MIGRATION_COMPONENT,))
    with pytest.raises(SessionIndexError, match="untracked"):
        store.initialize()
    with database.connect(database.settings) as connection:
        assert store._execute(connection, f"SELECT COUNT(*) AS count FROM {store._table('df_schema_migrations')}").fetchone()["count"] == 0


def test_initialize_refuses_the_unapproved_version_only_migration_shape(database):
    value = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    with database.connect(database.settings) as connection:
        connection.execute(f"CREATE TABLE {value._table('df_schema_migrations')} (version INTEGER PRIMARY KEY, applied_at_us BIGINT)")
        connection.execute(f"INSERT INTO {value._table('df_schema_migrations')} VALUES (7,1)")
    with pytest.raises(SessionIndexError, match="migration metadata"):
        value.initialize()
    with database.connect(database.settings) as connection:
        row = connection.execute(f"SELECT version FROM {value._table('df_schema_migrations')}").fetchone()
    assert row["version"] == 7


def test_unknown_dates_stay_null_and_epoch_zero_remains_real_through_keyset_pages(rollback_store):
    dates = {"future": "2026-10-30T00:00:00Z", "epoch": "1970-01-01T00:00:00Z",
             "pre": "1969-12-31T23:59:59.999999Z", "unknown": None, "invalid": "bad date"}
    for session_id, date in dates.items():
        save(rollback_store, session_id=session_id, created_at=date, updated_at=date)
    ids, cursor = [], None
    while True:
        page = rollback_store.list_sessions(limit=1, cursor=cursor)
        ids.extend(row["session_id"] for row in page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            break
    assert ids == ["future", "epoch", "pre", "unknown", "invalid"]
    assert rollback_store.get_session("epoch")["updated_at_us"] == 0
    assert rollback_store.get_session("epoch")["created_at"] == "1970-01-01T00:00:00.000000+00:00"
    assert rollback_store.get_session("pre")["updated_at_us"] == -1
    for session_id in ("unknown", "invalid"):
        row = rollback_store.get_session(session_id)
        assert row["created_at_us"] is None and row["updated_at_us"] is None


def test_parent_and_cleanup_filters_have_matching_null_order_indexes(store, database):
    save(store, session_id="match", parent_id="parent", node_id="node", lifecycle_profile="historical_conversation", status="running")
    save(store, session_id="other", parent_id="elsewhere", node_id="node", lifecycle_profile="historical_conversation", status="running")
    page = store.list_sessions(parent_id="parent", node_id="node", source_state="ready",
                               lifecycle_profile="historical_conversation", status="running")
    assert [row["session_id"] for row in page["items"]] == ["match"]
    assert page["items"][0]["status"] == "running"
    with database.connect(database.settings) as connection:
        rows = connection.execute("SELECT name AS name,sql AS definition FROM sqlite_master WHERE type='index'").fetchall()
    indexes = {row["name"]: row["definition"] for row in rows}
    assert "parent_id" in indexes["df_session_index_parent"]
    assert "source_state, lifecycle_profile, status" in indexes["df_session_index_cleanup"]


def test_initialization_with_history_is_unbuilt_and_does_not_parse_source_json(database):
    path = database.root / "sessions/legacy.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not valid JSON")
    value = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    value.initialize()
    page = value.list_sessions()
    assert page["items"] == [] and page["state"] == "unbuilt" and page["complete"] is False
    assert value.status()["sessions"] == 0 and value.status()["source_errors"] == 0
    assert value.status()["projections"]["task"]["complete"] is True
    with pytest.raises(IndexIncomplete, match="unbuilt"):
        value.get_session("legacy")
    outcome = SessionIndexMaintenance(value).backfill()
    assert outcome["scan_complete"] and not outcome["complete"]
    assert outcome["state"] == "repair_required"


def test_single_upsert_and_repair_never_certify_unbuilt_or_building_coverage(database):
    value = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    a, a_path = source(value, "a", storage_revision=1)
    b, b_path = source(value, "b", storage_revision=1)
    value.initialize()
    value.upsert_session(a, source_path=a_path, source_revision=1)
    assert value.list_sessions()["state"] == "unbuilt"
    SessionIndexMaintenance(value).repair_source("session", a_path)
    assert value.list_sessions()["state"] == "unbuilt"
    first = SessionIndexMaintenance(value).backfill(limit=1)
    assert not first["complete"] and first["state"] == "building"
    value.upsert_session(b, source_path=b_path, source_revision=1)
    assert value.list_sessions()["state"] == "building"
    second = SessionIndexMaintenance(value).backfill(limit=1)
    assert second["complete"] and second["state"] == "ready"


def test_coverage_is_confirmed_separately_for_sessions_tasks_and_cron(database):
    value = SessionIndexStore(database.settings, database.root, connection_factory=database.connect)
    source(value, storage_revision=1)
    task = database.root / "workflows/wf/tasks/task.json"
    task.parent.mkdir(parents=True)
    task.write_text(json.dumps({"workflow_id": "wf", "task_id": "task", "node_states": {}, "main_session_id": "held"}))
    cron = database.root / "cron/jobs.json"
    cron.parent.mkdir()
    cron.write_text('{"jobs":[]}')
    value.initialize()
    maintenance = SessionIndexMaintenance(value)
    assert maintenance.backfill("session")["complete"]
    assert value.list_sessions()["complete"]
    assert value.status()["complete"] is False
    with pytest.raises(IndexIncomplete):
        value.get_references("not-held")
    assert maintenance.backfill("task")["complete"]
    assert value.get_references("held")[0]["complete"] is False
    with pytest.raises(IndexIncomplete):
        value.get_references("not-held")
    assert maintenance.backfill("cron")["complete"]
    assert value.status()["complete"] and value.status()["state"] == "ready"
    assert value.get_references("not-held") == []


def test_repair_only_clears_its_own_error_and_retains_other_unknown_sources(store):
    a, a_path = source(store, "a", storage_revision=1)
    _, b_path = source(store, "b", storage_revision=1)
    a_path.write_text("{broken a")
    b_path.write_text("{broken b")
    result = SessionIndexMaintenance(store).backfill()
    assert result["scan_complete"] and not result["complete"]
    a_path.write_text(json.dumps(a))
    assert SessionIndexMaintenance(store).repair_source("session", a_path)["state"] == "indexed"
    assert store.list_sessions()["state"] == "repair_required"
    assert store.status()["source_errors"] == 1


def test_source_directory_enumeration_failure_cannot_be_reported_as_empty_or_ready(store, monkeypatch):
    maintenance = SessionIndexMaintenance(store)

    def denied(_kind):
        raise PermissionError("unreadable directory")
        yield  # Keep failure inside lazy enumeration, as os.scandir does.

    with monkeypatch.context() as context:
        context.setattr(maintenance, "_source_paths", denied)
        result = maintenance.backfill()
    assert result["scan_complete"] is False and result["complete"] is False
    assert result["state"] == "repair_required"
    assert store.status()["source_errors"] == 1
    assert maintenance.backfill()["complete"]
    assert store.status()["source_errors"] == 0


def test_completed_scan_cursor_recovers_a_crash_before_ready_transition(store, monkeypatch):
    paths = [source(store, session_id=name, storage_revision=1)[1] for name in ("a", "b")]
    before = {path: path.read_bytes() for path in paths}
    state_before = store.get_meta("projection:session")
    original = store._set_scan_state

    def crash(source_kind, *, finished):
        if finished:
            raise RuntimeError("ended before batch ready transition")
        return original(source_kind, finished=finished)

    with monkeypatch.context() as context:
        context.setattr(store, "_set_scan_state", crash)
        with pytest.raises(RuntimeError):
            SessionIndexMaintenance(store).backfill()
    assert store.status()["sessions"] == 0
    assert store.get_meta("scan:backfill:session") is None
    assert store.get_meta("projection:session") == state_before
    result = SessionIndexMaintenance(store).backfill()
    assert result["processed"] == result["indexed"] == 2 and result["complete"] and result["state"] == "ready"
    assert store.get_session("a")["source_revision"] == store.get_session("b")["source_revision"] == 1
    assert {path: path.read_bytes() for path in paths} == before


def test_projection_format_version_and_state_are_persisted_and_not_silently_reinterpreted(store, database):
    assert store.get_meta("projection:session")["format_version"] == 1
    assert store.get_meta("projection:session")["state"] == "ready"
    with database.connect(database.settings) as connection:
        store._set_meta(connection, "projection:session", {"format_version": 999, "state": "ready", "coverage_state": "scanned"})
    with pytest.raises(SessionIndexError, match="projection format"):
        store.verify()
    with pytest.raises(SessionIndexError, match="projection format"):
        store.initialize()


def test_default_connection_adapter_requests_read_only_for_all_query_operations(database, monkeypatch):
    import sys

    flags = []

    @contextmanager
    def connect(settings, *, read_only=False):
        flags.append(read_only)
        with database.connect(settings) as connection:
            yield connection

    monkeypatch.setitem(sys.modules, "src.database", SimpleNamespace(connect_database=connect))
    value = SessionIndexStore(database.settings, database.root)
    value.initialize()
    assert flags[0] is False and flags[-1] is True
    flags.clear()
    value.verify()
    value.status()
    value.list_sessions()
    value.get_session("missing")
    value.get_references("missing")
    value.get_meta("projection:session")
    assert flags and all(flags)


# --- Merged from test_session_index_namespace_release.py ---
import sqlite3

from src.session_index import schema


def test_sqlite_initialization_keeps_existing_native_table():
    db = sqlite3.connect(":memory:")
    try:
        db.row_factory = sqlite3.Row
        db.execute("CREATE TABLE checkpoints (id INTEGER)")
        db.execute("INSERT INTO checkpoints VALUES (42)")
        schema.initialize_schema(db)
        schema.verify_schema(db)
        assert db.execute("SELECT id FROM checkpoints").fetchone()[0] == 42
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert tables == {"checkpoints", *schema.TABLES}
    finally:
        db.close()


def test_delete_session_removes_row_and_error_marker_but_keeps_references(store):
    save(store, "held")
    assert store.replace_references("node", "wf/task", [{"session_id": "held", "node_id": "node", "slot": "current"}],
                                    source_revision=1)
    store.mark_source_error("session", "held", error=ValueError("unreadable"))
    assert store.projection_status("session")["state"] == "repair_required"

    assert store.delete_session("held") is True

    assert store.get_session("held") is None
    assert store.projection_status("session")["complete"] is True
    assert store.status()["source_errors"] == 0
    assert [row["session_id"] for row in store.get_references("held")] == ["held"]
    assert store.delete_session("held") is False
    with pytest.raises(ValueError):
        store.delete_session("")


def test_projection_status_without_pending_reports_persisted_state(rollback_store):
    _, path = save(rollback_store, "session-a")
    from src.session_index.journal import PendingJournal

    PendingJournal(rollback_store.data_dir).prepare("session", path, 2)

    assert rollback_store.projection_status("session")["state"] == "repair_required"
    persisted = rollback_store.projection_status("session", include_pending=False)
    assert persisted["state"] == "ready" and persisted["complete"] is True and "pending" not in persisted
