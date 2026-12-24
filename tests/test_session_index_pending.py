"""Pending source intent privacy and actual checkpoint recovery hints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_session_index_store import database, store, save, source
from src.session_index import IndexIncomplete
from src.session_index.journal import PendingJournal
from src.session_index.maintenance import SessionIndexMaintenance
from src.session_index import store_pending


def pending(store, path, *, kind="session", revision=2):
    journal = PendingJournal(store.data_dir)
    return journal, journal.prepare(kind, path, revision)


def test_pending_owner_change_never_exposes_the_stale_summary_or_reads_source_body(store, monkeypatch):
    data, path = save(store, resource_owner="old-owner")
    changed = {**data, "resource_owner": "new-owner", "storage_revision": 2}
    path.write_text(json.dumps(changed))
    journal, intent = pending(store, path)
    original = Path.open

    def guarded(candidate, *args, **kwargs):
        if candidate == path:
            raise AssertionError("read-only index query opened full source history")
        return original(candidate, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(Path, "open", guarded)
        assert store.get_meta("projection:session")["state"] == "ready"
        with pytest.raises(IndexIncomplete):
            store.get_session("session-a")
        for owner in ("old-owner", "new-owner"):
            page = store.list_sessions(resource_owner=owner)
            assert page["items"] == [] and not page["complete"]
            assert page["state"] == "repair_required"
        status = store.status()
        assert not status["complete"] and status["pending"]["source_kinds"] == ["session"]
        assert store.get_meta("projection:session")["state"] == "ready"
    store.upsert_session(changed, source_path=path, source_revision=2)
    journal.complete(intent)
    assert store.get_session("session-a")["resource_owner"] == "new-owner"
    assert store.list_sessions(resource_owner="old-owner")["items"] == []
    assert store.list_sessions(resource_owner="new-owner")["complete"]


def test_empty_pending_pages_advance_by_scanned_candidates_without_repeating_cursor(store):
    paths = {session_id: save(store, session_id=session_id)[1] for session_id in ("a", "b", "c")}
    pending(store, paths["b"])
    pending(store, paths["c"])
    first = store.list_sessions(limit=1)
    assert first["items"] == [] and first["next_cursor"] is not None
    second = store.list_sessions(limit=1, cursor=first["next_cursor"])
    assert second["items"] == [] and second["next_cursor"] != first["next_cursor"]
    third = store.list_sessions(limit=1, cursor=second["next_cursor"])
    assert [row["session_id"] for row in third["items"]] == ["a"]
    assert third["next_cursor"] is None
    assert not any(page["complete"] for page in (first, second, third))


def test_partial_pending_probe_withholds_unclassified_session_summaries(store, monkeypatch):
    import src.session_index.store as store_module

    for name in ("a", "b", "c"):
        _, path = save(store, session_id=name)
        pending(store, path)
    original = store_pending.probe_pending
    monkeypatch.setattr(store_module, "probe_pending", lambda data_dir: original(data_dir, limit=1))
    page = store.list_sessions(limit=1)
    assert page["items"] == [] and page["next_cursor"] is not None
    assert page["pending"]["observed"] == 1 and page["pending"]["has_more"]
    assert page["state"] == "repair_required" and not page["complete"]
    with pytest.raises(IndexIncomplete):
        store.get_session("c")
    with pytest.raises(IndexIncomplete):
        store.get_references("missing")


def test_invalid_or_oversized_pending_metadata_is_unknown_without_releasing_refs(store):
    save(store)
    directory = store.data_dir / ".session-index/pending"
    directory.mkdir(parents=True)
    (directory / "broken.json").write_text("x" * (store_pending.PENDING_INTENT_MAX_BYTES + 1))
    assert store.status()["pending"]["unknown"]
    assert not store.status()["complete"]
    with pytest.raises(IndexIncomplete):
        store.get_session("session-a")
    with pytest.raises(IndexIncomplete):
        store.get_references("missing")
    assert store.list_sessions()["items"] == []


def test_unreadable_pending_directory_cannot_be_reported_as_no_pending(store, monkeypatch):
    save(store)
    original = store_pending.os.scandir

    def denied(path):
        if Path(path) == store.data_dir / ".session-index/pending":
            raise PermissionError("pending metadata is inaccessible")
        return original(path)

    monkeypatch.setattr(store_pending.os, "scandir", denied)
    assert store.status()["state"] == "repair_required"
    assert store.list_sessions()["items"] == []
    with pytest.raises(IndexIncomplete):
        store.get_session("session-a")


def test_read_only_queries_do_not_create_a_missing_pending_directory(store):
    assert not (store.data_dir / ".session-index").exists()
    assert store.list_sessions()["complete"]
    assert store.get_session("missing") is None
    assert store.get_references("missing") == []
    assert store.status()["complete"]
    assert not (store.data_dir / ".session-index").exists()


def test_task_pending_keeps_session_query_usable_but_empty_dependencies_unknown(store):
    save(store)
    path = store.data_dir / "workflows/wf/tasks/task.json"
    journal, intent = pending(store, path, kind="task")
    assert store.get_session("session-a")["complete"]
    assert store.list_sessions()["complete"]
    assert not store.status()["complete"]
    assert store.status()["projections"]["task"]["pending"]
    with pytest.raises(IndexIncomplete):
        store.get_references("missing")
    journal.complete(intent)
    assert store.get_references("missing") == []


def test_pending_session_also_prevents_empty_refs_from_becoming_cleanup_evidence(store):
    _, path = save(store)
    pending(store, path)
    with pytest.raises(IndexIncomplete):
        store.get_references("missing")
    store.replace_references("node", "wf/task", [{"session_id": "held"}], source_revision=1)
    rows = store.get_references("held")
    assert len(rows) == 1 and rows[0]["complete"] is False


def test_intent_arriving_during_sql_read_is_filtered_before_summary_output(store, monkeypatch):
    _, path = save(store, resource_owner="old-owner")
    original = store._execute
    injected = False

    def execute(connection, sql, parameters=()):
        nonlocal injected
        cursor = original(connection, sql, parameters)
        if not injected and sql.startswith("SELECT * FROM ") and "df_session_index" in sql:
            injected = True
            pending(store, path)
        return cursor

    monkeypatch.setattr(store, "_execute", execute)
    page = store.list_sessions(resource_owner="old-owner")
    assert injected and page["items"] == [] and not page["complete"]


def test_intent_observed_before_sql_stays_hidden_if_completion_races_the_probe(store, monkeypatch):
    _, path = save(store)
    journal, intent = pending(store, path)
    original = store._execute

    def execute(connection, sql, parameters=()):
        cursor = original(connection, sql, parameters)
        if sql.startswith("SELECT * FROM ") and "df_session_index" in sql:
            journal.complete(intent)
        return cursor

    monkeypatch.setattr(store, "_execute", execute)
    page = store.list_sessions()
    assert page["items"] == [] and not page["complete"]


def test_checkpoint_recovery_hints_use_only_actual_strings_from_session_checkpoint(store):
    save(store, session_checkpoint={"thread_id": "session-a:turn-two", "turn_id": "turn-two", "result_saved_turn_id": "turn-one"})
    row = store.get_session("session-a")
    assert row["checkpoint_thread_id"] == "session-a:turn-two"
    assert row["checkpoint_turn_id"] == "turn-two"
    assert row["result_saved_turn_id"] == "turn-one"
    assert "can_delete" not in row


def test_checkpoint_hints_do_not_infer_from_other_fields_or_coerce_non_strings(store):
    save(store, checkpoint_thread_id="forged-top-level", checkpoint_turn_id="forged", result_saved_turn_id="forged",
         session_checkpoint={"thread_id": 7, "turn_id": False, "result_saved_turn_id": None})
    row = store.get_session("session-a")
    assert row["checkpoint_thread_id"] == row["checkpoint_turn_id"] == row["result_saved_turn_id"] == ""


def test_reference_turn_is_part_of_uniqueness_hash_and_empty_turn_compatibility(store):
    references = [{"session_id": "held", "node_id": "node", "slot": "current", "turn_id": turn}
                  for turn in ("turn-one", "turn-two", "", "turn-one")]
    assert store.replace_references("node", "wf/task", references, source_revision=1)
    rows = store.get_references("held")
    assert [row["turn_id"] for row in rows] == ["", "turn-one", "turn-two"]
    assert not store.replace_references("node", "wf/task", [{"session_id": "held", "turn_id": "other"}], source_revision=1)
    assert {row["turn_id"] for row in store.get_references("held")} == {"", "turn-one", "turn-two"}
    with pytest.raises(ValueError, match="turn_id"):
        store.replace_references("node", "wf/task", [{"session_id": "held", "turn_id": 123}], source_revision=2)


def test_real_offline_task_and_cron_turn_hints_are_verified_from_their_sources(store):
    path = store.data_dir / "workflows/wf/tasks/task.json"
    path.parent.mkdir(parents=True)
    task = {"workflow_id": "wf", "task_id": "task", "main_session_id": "main", "node_states": {
        "node": {"session_id": "held", "checkpoint_turn_id": "node-turn", "attempt_history": [
            {"session_id": "held", "checkpoint_turn_id": "attempt-turn"},
        ]},
    }}
    path.write_text(json.dumps(task))
    cron_path = store.data_dir / "cron/jobs.json"
    cron_path.parent.mkdir()
    cron = {"jobs": [{"id": "job", "last_result_receipt": {"session_id": "held", "turn_id": "cron-turn"}}]}
    cron_path.write_text(json.dumps(cron))
    maintenance = SessionIndexMaintenance(store)
    assert maintenance.repair_source("task", path)["state"] == "indexed"
    assert maintenance.repair_source("cron", cron_path)["state"] == "indexed"
    assert {row["turn_id"] for row in store.get_references("held")} == {"node-turn", "attempt-turn", "cron-turn"}
    assert store.get_references("main")[0]["turn_id"] == ""
    task["node_states"]["node"]["checkpoint_turn_id"] = 7
    path.write_text(json.dumps(task))
    assert maintenance.repair_source("task", path)["state"] == "unknown"
    assert {row["turn_id"] for row in store.get_references("held")} == {"node-turn", "attempt-turn", "cron-turn"}
