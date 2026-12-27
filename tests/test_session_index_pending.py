"""Pending source intent privacy and actual checkpoint recovery hints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from test_session_index_store import database, store, save, source
from src.session_index import IndexIncomplete
from src.session_index.journal import PendingJournal
from src.session_index.maintenance import SessionIndexMaintenance
from src.session_index import store as store_module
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


def _pending_directory_listings(store, monkeypatch, action):
    directory = store.data_dir / ".session-index/pending"
    counts = {"listings": 0, "resolves": 0, "per_path": 0}
    scandir, resolve, per_path = store_pending.os.scandir, Path.resolve, store_pending.source_is_pending

    def counted_scandir(path="."):
        counts["listings"] += Path(path) == directory
        return scandir(path)

    def counted_resolve(path, *args, **kwargs):
        counts["resolves"] += 1
        return resolve(path, *args, **kwargs)

    def counted_per_path(*args):
        counts["per_path"] += 1
        return per_path(*args)

    with monkeypatch.context() as context:
        context.setattr(store_pending.os, "scandir", counted_scandir)
        context.setattr(Path, "resolve", counted_resolve)
        context.setattr(store_pending, "source_is_pending", counted_per_path)
        context.setattr(store_module, "source_is_pending", counted_per_path)
        return action(), counts


def test_pending_directory_is_listed_a_fixed_number_of_times_per_page(store, monkeypatch):
    paths = [save(store, session_id=f"session-{number:03}")[1] for number in range(60)]
    pending(store, paths[0])
    small, few = _pending_directory_listings(store, monkeypatch, lambda: store.list_sessions(limit=5))
    large, many = _pending_directory_listings(store, monkeypatch, lambda: store.list_sessions(limit=60))
    assert len(small["items"]) == 5 and len(large["items"]) == 59
    # Two bounded probes around the query, then one listing for all its rows.
    assert few == many
    assert many["listings"] == 3 and many["per_path"] == 0


def _checker_answers(data_dir, paths):
    checker = store_pending.pending_source_checker(data_dir)
    return ({path: checker(path) for path in paths},
            {path: store_pending.source_is_pending(data_dir, path) for path in paths})


def _varied_sources(tmp_path):
    data_dir = (tmp_path / "root").resolve()
    outside = (tmp_path / "outside").resolve()
    for directory in (data_dir / "sessions/nested", data_dir / "elsewhere", outside):
        directory.mkdir(parents=True)
    for name in ("sessions/plain.json", "sessions/held.json", "sessions/nested/deep.json",
                 "sessions/note.txt", "elsewhere/target.json", "elsewhere/held.json"):
        (data_dir / name).write_text("{}")
    (outside / "foreign.json").write_text("{}")
    (data_dir / "sessions/link.json").symlink_to(data_dir / "elsewhere/target.json")
    (data_dir / "sessions/link-held.json").symlink_to(data_dir / "elsewhere/held.json")
    (data_dir / "sessions/escape.json").symlink_to(outside / "foreign.json")
    (data_dir / "sessions/dangling.json").symlink_to(data_dir / "elsewhere/absent.json")
    paths = ["sessions/plain.json", "sessions/held.json", "sessions/missing.json", "sessions/missing-held.json",
             "sessions/link.json", "sessions/link-held.json", "sessions/escape.json", "sessions/dangling.json",
             "sessions/nested/deep.json", "sessions/note.txt", "sessions/./held.json", "sessions//held.json",
             "./sessions/held.json", "sessions/../sessions/held.json", "sessions/../../outside/foreign.json",
             "../outside/foreign.json", str(data_dir / "sessions/held.json"), str(outside / "foreign.json"),
             "elsewhere/held.json", "sessions/会话.json", "sessions/会话-held.json", "sessions/null\0byte.json",
             "sessions/surrogate\udcff.json", "sessions/line\nbreak.json", "sessions/" + "n" * 300 + ".json",
             "sessions/held.json\n", "sessions/.json", "sessions/..json", "sessions", "", "."]
    return data_dir, paths


def _hold(data_dir, *names):
    directory = data_dir / ".session-index/pending"
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / f"{hashlib.sha256(name.encode()).hexdigest()}.json").write_text("{}")
    return directory


HELD = ("sessions/held.json", "sessions/missing-held.json", "sessions/会话-held.json",
        "sessions/link.json", "elsewhere/held.json")


@pytest.mark.parametrize("layout", ["held", "over-probe-limit", "empty", "missing", "not-a-directory",
                                    "internal-link", "escaping-link", "dangling-link", "linked-sessions",
                                    "missing-sessions", "looping-pending-entry"])
def test_listed_pending_answers_equal_the_per_path_function(tmp_path, layout):
    data_dir, paths = _varied_sources(tmp_path)
    directory = data_dir / ".session-index/pending"
    if layout in {"held", "over-probe-limit", "linked-sessions", "missing-sessions"}:
        _hold(data_dir, *HELD)
    if layout == "over-probe-limit":
        extra = [f"sessions/bulk-{number}.json" for number in range(store_pending.PENDING_PROBE_LIMIT + 72)]
        _hold(data_dir, *extra)
        paths += extra + ["sessions/bulk-absent.json"]
    elif layout == "empty":
        directory.mkdir(parents=True)
    elif layout == "not-a-directory":
        directory.parent.mkdir()
        directory.write_text("")
    elif layout == "internal-link":
        _hold(data_dir, *HELD).rename(data_dir / "moved-pending")
        directory.symlink_to(data_dir / "moved-pending")
    elif layout == "escaping-link":
        _hold(data_dir, *HELD).rename(tmp_path / "moved-pending")
        directory.symlink_to(tmp_path / "moved-pending")
    elif layout == "dangling-link":
        directory.parent.mkdir()
        directory.symlink_to(data_dir / "absent-pending")
    elif layout == "linked-sessions":
        (data_dir / "sessions").rename(data_dir / "moved-sessions")
        (data_dir / "sessions").symlink_to(data_dir / "moved-sessions")
        _hold(data_dir, "moved-sessions/plain.json")
    elif layout == "missing-sessions":
        (data_dir / "sessions").rename(data_dir / "moved-sessions")
    elif layout == "looping-pending-entry":
        entry = _hold(data_dir) / f"{hashlib.sha256(b'sessions/plain.json').hexdigest()}.json"
        entry.symlink_to(entry)
    listed, per_path = _checker_answers(data_dir, paths)
    assert listed == per_path
    expected = {"held": False, "over-probe-limit": False, "empty": False, "missing": False,
                "not-a-directory": True, "internal-link": False, "escaping-link": True, "dangling-link": False,
                "linked-sessions": True, "missing-sessions": False, "looping-pending-entry": True}
    assert listed["sessions/plain.json"] is expected[layout]
    assert listed["sessions/escape.json"] is (layout != "missing-sessions")
    if layout == "over-probe-limit":
        assert all(listed[path] for path in extra) and not listed["sessions/bulk-absent.json"]


@pytest.mark.parametrize("denied", ["listing", "lookup"])
def test_unverifiable_pending_directory_hides_every_row_without_a_probe_hint(store, monkeypatch, denied):
    save(store)
    directory = store.data_dir / ".session-index/pending"
    directory.mkdir(parents=True)
    scandir, lstat = store_pending.os.scandir, Path.lstat
    listings = 0

    def denied_scandir(path="."):
        nonlocal listings
        if Path(path) == directory:
            listings += 1
            if listings > 2:  # Both probes still succeed.
                raise PermissionError("pending metadata is inaccessible")
        return scandir(path)

    def denied_lstat(path):
        if path.parent == directory:
            raise PermissionError("pending metadata is inaccessible")
        return lstat(path)

    if denied == "listing":
        monkeypatch.setattr(store_pending.os, "scandir", denied_scandir)
    else:
        monkeypatch.setattr(Path, "lstat", denied_lstat)
        assert store_pending.source_is_pending(store.data_dir, "sessions/session-a.json")
    page = store.list_sessions()
    assert page["items"] == [] and page["state"] == "repair_required" and not page["complete"]
    assert page["pending"] == {"source_kinds": ["session"], "observed": 0, "has_more": False, "unknown": False}


def test_intent_created_after_the_last_probe_is_still_hidden(store, monkeypatch):
    _, path = save(store)
    save(store, session_id="session-b")
    original, probes = store_pending.probe_pending, 0

    def probe(data_dir):
        nonlocal probes
        result = original(data_dir)
        probes += 1
        if probes == 2:
            pending(store, path)
        return result

    monkeypatch.setattr(store_module, "probe_pending", probe)
    page = store.list_sessions()
    assert probes == 2 and [row["session_id"] for row in page["items"]] == ["session-b"]
    assert page["pending"]["source_kinds"] == ["session"] and page["state"] == "repair_required"


@pytest.mark.parametrize("intents", [0, 3, store_pending.PENDING_PROBE_LIMIT + 1])
def test_pages_equal_those_of_the_per_path_function(store, monkeypatch, intents):
    paths = [save(store, session_id=f"session-{number}")[1] for number in range(6)]
    link = store.data_dir / "sessions/session-5.json"
    link.rename(store.data_dir / "moved.json")
    link.symlink_to(store.data_dir / "moved.json")
    for path in paths[:3][:intents]:
        pending(store, path)
    for number in range(3, intents):
        pending(store, store.data_dir / f"sessions/unindexed-{number}.json")

    def pages():
        result, cursor = [], None
        while not result or cursor is not None:
            result.append(store.list_sessions(limit=2, cursor=cursor))
            cursor = result[-1]["next_cursor"]
        return result

    listed = pages()
    monkeypatch.setattr(store_module, "pending_source_checker",
                        lambda data_dir: lambda path: store_pending.source_is_pending(data_dir, path))
    assert listed == pages()
    visible = [row["session_id"] for page in listed for row in page["items"]]
    assert len(visible) == {0: 6, 3: 3}.get(intents, 0)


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
