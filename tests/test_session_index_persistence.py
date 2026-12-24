"""Crash windows and stale source writes use disposable JSON and injected SQL."""
from __future__ import annotations

from copy import deepcopy
import errno
import json
import multiprocessing
import os
from pathlib import Path
import stat
import threading

import pytest

from src.session_index import journal, sync
from src.session_index.journal import PendingJournal, StaleSourceRevisionError
from src.session_index.references import cron_references, task_reference_sets


class FakeStore:
    def __init__(self):
        self.sessions = {}
        self.references = {}
        self.errors = []
        self.fail = False
        self.on_upsert = None

    def upsert_session(self, data, *, source_path, source_revision):
        if self.fail:
            raise ConnectionError("database unavailable")
        previous = self.sessions.get(data["session_id"], {})
        if previous.get("storage_revision", -1) > source_revision:
            return False
        self.sessions[data["session_id"]] = deepcopy(data)
        if self.on_upsert:
            self.on_upsert()
        return True

    def replace_references(self, kind, owner, references, *, source_revision, source_path=None):
        if self.fail:
            raise ConnectionError("database unavailable")
        previous = self.references.get((kind, owner), (-1, []))
        if previous[0] > source_revision:
            return False
        self.references[(kind, owner)] = (source_revision, deepcopy(references))
        return True

    def mark_source_error(self, *args, **kwargs):
        self.errors.append((args, kwargs))


@pytest.fixture(autouse=True)
def _enable_index(monkeypatch):
    monkeypatch.setattr(sync, "index_enabled", lambda: True)


def _session(root, session_id="s", **changes):
    path = root / "sessions" / f"{session_id}.json"
    data = {"session_id": session_id, "updated_at": "2026-10-30T00:00:00Z", **changes}
    return path, data


def test_sql_failure_preserves_source_intent_and_successful_revision(tmp_path):
    store = FakeStore()
    store.fail = True
    path, data = _session(tmp_path)
    saved_revisions = []
    revision = sync.persist_source("session", path, data, data_dir=tmp_path,
                                   store=store, on_saved=saved_revisions.append)
    assert revision == data["storage_revision"] == 1
    assert saved_revisions == [1]
    assert json.loads(path.read_text()) == data
    pending = PendingJournal(tmp_path)
    intent = pending.read(pending.intent_path(path))
    assert intent.source_revision == 1
    assert set(intent.to_dict()) == {"intent_id", "source_kind", "source_path", "source_revision"}
    assert store.errors

    data["status"] = "completed"
    sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    assert data["storage_revision"] == 2
    assert len(pending.pending_paths(100)) == 1
    store.fail = False
    result = sync.replay_pending(tmp_path, store=store)
    assert result == {"attempted": 1, "succeeded": 1, "failed": 0,
                      "has_more": False, "remaining": 0}
    assert store.sessions["s"]["status"] == "completed"
    assert store.sessions["s"]["storage_revision"] == 2
    assert store.sessions["s"]["updated_at"] == "2026-10-30T00:00:00Z"
    assert pending.pending_paths(100) == []


def test_pending_failure_happens_before_any_source_change(tmp_path, monkeypatch):
    path, data = _session(tmp_path)
    path.parent.mkdir()
    path.write_text(json.dumps(data))
    original = path.read_bytes()
    monkeypatch.setattr(PendingJournal, "prepare", lambda *args: (_ for _ in ()).throw(PermissionError("intent")))
    with pytest.raises(PermissionError, match="intent"):
        sync.persist_source("session", path, dict(data, status="new"), data_dir=tmp_path, store=FakeStore())
    assert path.read_bytes() == original


def test_source_failure_leaves_latest_readable_source_replayable(tmp_path):
    path, data = _session(tmp_path)
    store = FakeStore()
    sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    original = path.read_bytes()

    def fail_replace(_source, _target):
        raise PermissionError("source rename")

    with pytest.raises(PermissionError, match="source rename"):
        sync.persist_source("session", path, dict(data, status="never-committed"),
                            data_dir=tmp_path, store=store, replace=fail_replace)
    assert path.read_bytes() == original
    assert data["storage_revision"] == 1
    assert list(path.parent.glob("*.tmp")) == []
    assert sync.replay_pending(tmp_path, store=store)["succeeded"] == 1
    assert "status" not in store.sessions["s"]


def test_completion_clears_only_its_exact_intent(tmp_path):
    path, data = _session(tmp_path)
    pending = PendingJournal(tmp_path)
    store = FakeStore()
    newer = []
    store.on_upsert = lambda: newer.append(pending.prepare("session", path, 2))
    sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    assert pending.read(pending.intent_path(path)).intent_id == newer[0].intent_id


def test_failed_durable_intent_removal_retains_replay_information(tmp_path, monkeypatch):
    path, data = _session(tmp_path)
    pending = PendingJournal(tmp_path)
    original = journal.fsync_directory
    failed = False

    def fail_after_unlink(directory):
        nonlocal failed
        if directory == pending.intent_path(path).parent and not pending.intent_path(path).exists() and path.exists() and not failed:
            failed = True
            raise OSError("intent removal fsync")
        original(directory)

    monkeypatch.setattr(journal, "fsync_directory", fail_after_unlink)
    store = FakeStore()
    sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    assert failed
    assert store.sessions["s"]["storage_revision"] == 1
    assert pending.pending_paths(1)
    assert sync.replay_pending(tmp_path, store=store)["succeeded"] == 1


def test_replay_latest_empty_reference_set_cannot_resurrect_old_holders(tmp_path):
    path = tmp_path / "workflows" / "wf" / "tasks" / "task.json"
    store = FakeStore()
    data = {"workflow_id": "wf", "task_id": "task", "main_session_id": "main",
            "node_states": {"node": {"session_id": "old"}}}
    sync.persist_source("task", path, data, data_dir=tmp_path, store=store)
    pending = PendingJournal(tmp_path)
    pending.prepare("task", path, 1)
    # Simulate a crash after the second authoritative source rename.
    latest = dict(data, main_session_id=None, node_states={}, storage_revision=2)
    journal.atomic_write_json(path, latest)
    result = sync.replay_pending(tmp_path, store=store)
    assert result["succeeded"] == 1
    assert store.references[("task", "wf/task")] == (2, [])
    assert store.references[("node", "wf/task")] == (2, [])
    pending.prepare("task", path, 1)
    sync.replay_pending(tmp_path, store=store)
    assert store.references[("node", "wf/task")] == (2, [])
    assert json.loads(path.read_text()) == latest


@pytest.mark.parametrize("state", ["missing", "invalid", "identity"])
def test_unknown_sources_stay_pending_and_keep_existing_references(tmp_path, state):
    path, data = _session(tmp_path)
    store = FakeStore()
    sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    pending = PendingJournal(tmp_path)
    pending.prepare("session", path, 2)
    if state == "missing":
        path.unlink()
    elif state == "invalid":
        path.write_text("{")
    else:
        path.write_text(json.dumps(dict(data, session_id="wrong")))
    assert sync.replay_pending(tmp_path, store=store)["failed"] == 1
    assert pending.pending_paths(2)
    assert store.sessions["s"]["storage_revision"] == 1
    assert store.errors


def test_replay_limit_is_bounded_and_partial_remaining_is_unknown(tmp_path):
    store = FakeStore()
    store.fail = True
    for index in range(4):
        path, data = _session(tmp_path, str(index))
        sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    store.fail = False
    result = sync.replay_pending(tmp_path, store=store, limit=2)
    assert result == {"attempted": 2, "succeeded": 2, "failed": 0,
                      "has_more": True, "remaining": None}
    assert len(PendingJournal(tmp_path).pending_paths(10)) == 2


def test_corrupt_or_symlinked_pending_entries_remain_visible_unknown(tmp_path):
    pending = PendingJournal(tmp_path)
    directory = pending.root / "pending"
    directory.mkdir(parents=True)
    (directory / "invalid.json").write_text("{")
    (directory / "linked.json").symlink_to(tmp_path / "outside.json")
    result = sync.replay_pending(tmp_path, store=FakeStore())
    assert result["failed"] == result["remaining"] == 2
    assert len(pending.pending_paths(5)) == 2


def test_stale_source_and_newer_index_revision_are_not_overwritten(tmp_path):
    path, data = _session(tmp_path)
    store = FakeStore()
    sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    stale = dict(data)
    data["status"] = "new"
    sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    with pytest.raises(StaleSourceRevisionError):
        sync.persist_source("session", path, dict(stale, status="stale"), data_dir=tmp_path, store=store)
    assert json.loads(path.read_text())["status"] == "new"
    store.sessions["s"]["storage_revision"] = 3
    PendingJournal(tmp_path).prepare("session", path, 2)
    assert sync.replay_pending(tmp_path, store=store)["failed"] == 1
    assert PendingJournal(tmp_path).pending_paths(1)


def test_json_type_changes_are_not_mistaken_for_identical_python_values(tmp_path):
    path, data = _session(tmp_path, flag=True)
    store = FakeStore()
    sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    data["flag"] = 1
    sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    assert data["storage_revision"] == 2
    assert type(json.loads(path.read_text())["flag"]) is int


def test_identical_retry_recovers_rename_before_failed_directory_fsync(tmp_path, monkeypatch):
    path, data = _session(tmp_path)
    store = FakeStore()
    original_fsync = journal.fsync_directory
    failed = False

    def fail_after_source_rename(directory):
        nonlocal failed
        if directory == path.parent and path.exists() and not failed:
            failed = True
            raise OSError("directory fsync")
        original_fsync(directory)

    monkeypatch.setattr(journal, "fsync_directory", fail_after_source_rename)
    with pytest.raises(OSError, match="directory fsync"):
        sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
    assert json.loads(path.read_text())["storage_revision"] == 1
    assert data["storage_revision"] == 1
    assert sync.persist_source("session", path, data, data_dir=tmp_path, store=store) == 1
    assert data["storage_revision"] == 1
    assert not PendingJournal(tmp_path).pending_paths(1)


def test_unchanged_save_flushes_through_a_writable_descriptor(tmp_path, monkeypatch):
    import fcntl

    path, data = _session(tmp_path)
    store = FakeStore()
    assert sync.persist_source("session", path, data, data_dir=tmp_path, store=store) == 1
    before = path.read_bytes()
    original_fsync = os.fsync
    flushed = []

    def windows_fsync(descriptor):
        # Windows FlushFileBuffers needs write access; _commit reports EBADF without it.
        info = os.fstat(descriptor)
        if stat.S_ISREG(info.st_mode):
            if fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY:
                raise OSError(errno.EBADF, os.strerror(errno.EBADF))
            flushed.append(info.st_ino)
        original_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", windows_fsync)
    assert sync.persist_source("session", path, data, data_dir=tmp_path, store=store) == 1
    assert path.stat().st_ino in flushed
    assert path.read_bytes() == before
    assert not PendingJournal(tmp_path).pending_paths(1)


def test_file_and_parent_fsync_order_surrounds_replace(tmp_path, monkeypatch):
    path = tmp_path / "source.json"
    events = []
    original_fsync = journal.os.fsync
    original_replace = journal.os.replace

    def fsync(descriptor):
        events.append("fsync")
        original_fsync(descriptor)

    def replace(source, destination):
        events.append("replace")
        original_replace(source, destination)

    monkeypatch.setattr(journal.os, "fsync", fsync)
    journal.atomic_write_json(path, {"value": 1}, replace=replace)
    assert events == ["fsync", "replace", "fsync"]


def test_real_holders_are_extracted_without_copied_history_or_branch_lineage():
    data = {"workflow_id": "wf", "task_id": "task", "main_session_id": "main",
            "snapshot_definition": {"session_id": "not-a-holder"},
            "node_states": {"parent": {"session_id": "current",
                "input_snapshot": {"session_id": "input-only"},
                "attempt_history": [{"session_id": "attempt"}],
                "child_states": {"nested": {"session_id": "child"}}}}}
    refs = task_reference_sets(data)
    assert {ref["session_id"] for ref in refs["task"]} == {"main"}
    assert {ref["session_id"] for ref in refs["node"]} == {"current", "attempt", "child"}
    assert cron_references({"jobs": [{"id": "cron", "last_result_receipt": {"session_id": "result"},
                                      "prompt": "copied"}]}) == [
        {"session_id": "result", "node_id": "cron", "slot": "last_result_receipt"}]


def test_exclusive_maintenance_blocks_writes_and_lock_is_reentrant(tmp_path):
    entered, finish = threading.Event(), threading.Event()
    path, data = _session(tmp_path)
    store = FakeStore()

    def write():
        entered.set()
        sync.persist_source("session", path, data, data_dir=tmp_path, store=store)
        finish.set()

    with journal.maintenance_lock(tmp_path, exclusive=True):
        with journal.maintenance_lock(tmp_path):
            thread = threading.Thread(target=write)
            thread.start()
            assert entered.wait(2)
            assert not finish.wait(0.05)
    thread.join(3)
    assert finish.is_set()
    with journal.maintenance_lock(tmp_path):
        with pytest.raises(RuntimeError, match="upgrade"):
            with journal.maintenance_lock(tmp_path, exclusive=True):
                pass


def _process_save(root, ready, start, results, status):
    from src.session_index import sync as child_sync

    child_sync.index_enabled = lambda: False
    root = Path(root)
    path = root / "sessions" / "same.json"
    data = json.loads(path.read_text())
    data["status"] = status
    ready.put(status)
    start.wait(10)
    try:
        child_sync.persist_source("session", path, data, data_dir=root)
    except StaleSourceRevisionError:
        results.put("stale")
    else:
        results.put("saved")


def _crash_save(root, phase):
    from src.session_index import sync as child_sync

    root = Path(root)
    path = root / "sessions" / "crash.json"
    data = json.loads(path.read_text())
    data["status"] = "new"
    child_sync.index_enabled = lambda: True
    if phase == "before-source-rename":
        child_sync.persist_source("session", path, data, data_dir=root,
                                  replace=lambda *_args: os._exit(71))
    else:
        # Fail at projection entry, after JSON commit; store bootstrap now
        # intentionally precedes the first JSON in a new SQLite installation.
        child_sync._sync_locked = lambda *_args: os._exit(72)
        child_sync.persist_source("session", path, data, data_dir=root, store=FakeStore())


@pytest.mark.parametrize("phase", ["before-source-rename", "before-sql"])
def test_process_crash_replay_reads_the_authoritative_committed_file(tmp_path, phase):
    path, data = _session(tmp_path, "crash", storage_revision=0, status="old")
    path.parent.mkdir()
    path.write_text(json.dumps(data))
    process = multiprocessing.get_context("spawn").Process(target=_crash_save, args=(str(tmp_path), phase))
    process.start()
    process.join(15)
    try:
        assert process.exitcode == (71 if phase == "before-source-rename" else 72)
        assert PendingJournal(tmp_path).pending_paths(1)
        store = FakeStore()
        assert sync.replay_pending(tmp_path, store=store)["succeeded"] == 1
        assert store.sessions["crash"]["status"] == ("old" if phase == "before-source-rename" else "new")
        assert store.sessions["crash"] == json.loads(path.read_text())
        assert store.sessions["crash"]["updated_at"] == data["updated_at"]
    finally:
        if process.is_alive():
            process.kill()
        process.join()


def test_concurrent_processes_cannot_overwrite_the_newer_source(tmp_path):
    path, data = _session(tmp_path, "same", storage_revision=0)
    path.parent.mkdir()
    path.write_text(json.dumps(data))
    context = multiprocessing.get_context("spawn")
    ready, results, start = context.Queue(), context.Queue(), context.Event()
    processes = [context.Process(target=_process_save, args=(str(tmp_path), ready, start, results, status))
                 for status in ("first", "second")]
    try:
        for process in processes:
            process.start()
        assert {ready.get(timeout=15), ready.get(timeout=15)} == {"first", "second"}
        start.set()
        assert sorted([results.get(timeout=15), results.get(timeout=15)]) == ["saved", "stale"]
        for process in processes:
            process.join(10)
            assert process.exitcode == 0
        saved = json.loads(path.read_text())
        assert saved["storage_revision"] == 1
        assert saved["status"] in {"first", "second"}
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join()
        ready.close()
        results.close()
