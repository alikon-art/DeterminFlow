"""Durable JSON-first writes and bounded replay of the current source state."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import threading
from typing import Callable

from .journal import (
    PendingJournal, StaleSourceRevisionError, atomic_write_json,
    durable_mkdir, fsync_directory, maintenance_lock, storage_revision,
)
from .references import cron_references, task_owner_id, task_reference_sets


logger = logging.getLogger(__name__)
_default_stores: dict[tuple, object] = {}
_default_stores_lock = threading.Lock()


def index_enabled() -> bool:
    import src.config as config

    return bool(getattr(config, "SESSION_INDEX_ENABLED", True))


def _get_default_store(data_dir: Path):
    import src.config as config

    # Embedders/tests can relocate individual source directories. Never apply
    # their writes to a database configured for another durable data root.
    if Path(config.DATA_DIR).resolve() != data_dir.resolve():
        return None
    from src.database import get_database_settings
    from .store import SessionIndexStore

    settings = get_database_settings()
    key = (str(data_dir.resolve()), str(settings.sqlite_path))
    with _default_stores_lock:
        if key not in _default_stores:
            store = SessionIndexStore(settings, data_dir)
            store.initialize()
            _default_stores[key] = store
        return _default_stores[key]


def _read_source(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("source JSON must be an object")
    storage_revision(data)
    return data


def _record_error(store, kind: str, path: Path, error: Exception) -> None:
    if store is None:
        return
    try:
        source_id = (f"{path.parent.parent.name}/{path.stem}" if kind == "task" else
                     "jobs" if kind == "cron" else path.stem)
        try:
            revision = storage_revision(_read_source(path))
        except (OSError, ValueError):
            revision = None
        store.mark_source_error(kind, source_id, source_path=path, error=type(error).__name__,
                                source_revision=revision)
    except Exception:
        logger.debug("Session index error marker could not be saved", exc_info=True)


def _sync_locked(source_kind: str, source_path: Path, store) -> None:
    data = _read_source(source_path)
    revision = storage_revision(data)
    if source_kind == "session":
        if data.get("session_id") != source_path.stem:
            raise ValueError("Session source identity does not match its path")
        accepted = store.upsert_session(data, source_path=source_path, source_revision=revision)
        if accepted is False:
            raise ValueError("index has a newer Session revision")
    elif source_kind == "task":
        if data.get("task_id") != source_path.stem:
            raise ValueError("Task source identity does not match its path")
        if source_path.parent.name == "tasks" and data.get("workflow_id") != source_path.parent.parent.name:
            raise ValueError("Task workflow identity does not match its path")
        owner_id = task_owner_id(data)
        for kind, references in task_reference_sets(data).items():
            accepted = store.replace_references(kind, owner_id, references,
                source_revision=revision, source_path=source_path)
            if accepted is False:
                raise ValueError("index has a newer Task reference revision")
    elif source_kind == "cron":
        accepted = store.replace_references("cron", "jobs", cron_references(data),
            source_revision=revision, source_path=source_path)
        if accepted is False:
            raise ValueError("index has a newer Cron reference revision")
    else:
        raise ValueError("unknown source kind")


def sync_source(source_kind: str, source_path: Path, *, store, data_dir: Path) -> None:
    """Project the latest durable JSON, without modifying its business time."""
    path = Path(source_path).resolve()
    journal = PendingJournal(data_dir)
    with maintenance_lock(data_dir), journal.source_lock(path):
        try:
            _sync_locked(source_kind, path, store)
        except Exception as exc:
            _record_error(store, source_kind, path, exc)
            raise


def persist_source(
    source_kind: str,
    source_path: Path,
    data: dict | Callable[[], dict],
    *,
    data_dir: Path,
    store=None,
    replace: Callable[[Path, Path], None] | None = None,
    sanitize: Callable[[dict], dict] | None = None,
    on_saved: Callable[[int], None] | None = None,
) -> int:
    """Intent -> atomic JSON -> SQL -> exact intent removal, under one lock.

    Source/journal I/O errors remain visible to existing strict save callers.
    Index errors occur after the authoritative save and retain the intent.
    """
    source_path = Path(source_path).resolve()
    data_dir = Path(data_dir).resolve()
    journal = PendingJournal(data_dir)
    durable_mkdir(source_path.parent)
    with maintenance_lock(data_dir), journal.source_lock(source_path):
        snapshot = data() if callable(data) else data
        expected = storage_revision(snapshot)
        try:
            current = _read_source(source_path)
        except FileNotFoundError:
            current = None
        actual = storage_revision(current) if current is not None else 0
        before = {k: v for k, v in (current or {}).items() if k != "storage_revision"}
        after = {k: v for k, v in snapshot.items() if k != "storage_revision"}
        try:
            same_json = json.dumps(before, sort_keys=True, ensure_ascii=False) == json.dumps(
                after, sort_keys=True, ensure_ascii=False)
        except (TypeError, ValueError):
            same_json = False  # Preserve the existing sanitizer write fallback.
        unchanged = current is not None and "storage_revision" in current and same_json
        if actual != expected:
            # A rename can succeed just before directory fsync fails. Accept
            # an identical retry, while rejecting every stale data overwrite.
            retry_same_save = actual > expected and unchanged
            if not retry_same_save:
                raise StaleSourceRevisionError(source_path, expected, actual)
        revision = actual if unchanged else actual + 1
        enabled = index_enabled()
        from .store import ROOT_ID_FILE

        resolution_error = None
        if enabled and store is None:
            try:
                # Bootstrap an empty SQLite projection before the first JSON
                # appears. Existing history remains unbuilt; PG stays explicit.
                store = _get_default_store(data_dir)
            except Exception as exc:
                # An unavailable index must not prevent the authoritative save.
                resolution_error = exc

        # Disabling SQL synchronization must not certify an existing index as
        # unchanged. Keep its usual small intent until synchronization resumes.
        tracks_existing_index = (data_dir / ROOT_ID_FILE).exists()
        intent = journal.prepare(source_kind, source_path, revision) if enabled or tracks_existing_index else None
        saved = dict(snapshot, storage_revision=revision)

        def note_visible_revision():
            # A failed directory fsync is still an uncertain, visible rename.
            # Keep the writer's token current so a strict retry can succeed.
            snapshot["storage_revision"] = revision
            if on_saved is not None:
                on_saved(revision)

        if unchanged:
            # Windows can only flush a handle opened for writing.
            with source_path.open("r+b") as handle:
                os.fsync(handle.fileno())
            fsync_directory(source_path.parent)
            note_visible_revision()
        else:
            atomic_write_json(source_path, saved, replace=replace, sanitize=sanitize,
                              on_replaced=note_visible_revision)
        if intent is not None and enabled:
            try:
                if resolution_error is not None:
                    raise resolution_error
                if store is not None:
                    _sync_locked(source_kind, source_path, store)
                    journal.complete(intent)
            except Exception as exc:
                _record_error(store, source_kind, source_path, exc)
                logger.warning("Session index sync deferred: kind=%s source=%s error=%s",
                               source_kind, source_path, type(exc).__name__)
        return revision


def remove_source(source_kind: str, source_path: Path, *, data_dir: Path, store=None) -> dict:
    """Delete a session or Task source, its pending intent and its index entries.

    A session loses its cached row; a Task loses the holder rows it projected.
    The file removal is authoritative and its OSError stays visible to the
    caller. Journal and index failures are logged and never undo the delete:
    a leftover row is the pre-existing behaviour, not a new failure mode.
    """
    if source_kind not in {"session", "task"}:
        raise ValueError("only session and Task sources can be removed through the index")
    source_path = Path(source_path).resolve()
    data_dir = Path(data_dir).resolve()
    journal = PendingJournal(data_dir)
    result = {"intent_discarded": False, "index_deleted": None}
    with maintenance_lock(data_dir), journal.source_lock(source_path):
        source_path.unlink(missing_ok=True)
        try:
            fsync_directory(source_path.parent)
        except OSError:
            logger.debug("Source directory fsync failed after delete", exc_info=True)
        try:
            result["intent_discarded"] = journal.discard(source_path)
        except Exception as exc:
            logger.warning("Session index intent discard deferred: source=%s error=%s",
                           source_path.name, type(exc).__name__)
        if not index_enabled():
            return result
        try:
            store = store if store is not None else _get_default_store(data_dir)
            if store is None:
                return result
            if source_kind == "session":
                result["index_deleted"] = store.delete_session(source_path.stem)
            else:
                owner = f"{source_path.parent.parent.name}/{source_path.stem}"
                result["index_deleted"] = store.delete_task_references(owner) > 0
        except Exception as exc:
            logger.warning("Session index delete deferred: source=%s error=%s",
                           source_path.name, type(exc).__name__)
    return result


def replay_pending(data_dir: Path, *, store=None, limit: int = 100) -> dict:
    """Retry a bounded journal batch; missing/unreadable sources stay pending.

    ``remaining`` is unknown when another batch exists; it never claims zero
    for a partial scan. No history directories are scanned by this service.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("replay limit must be a positive integer")
    if not index_enabled():
        return {"attempted": 0, "succeeded": 0, "failed": 0, "has_more": None,
                "remaining": None, "disabled": True}
    journal = PendingJournal(data_dir)
    paths = journal.pending_paths(limit + 1)
    result = {"attempted": 0, "succeeded": 0, "failed": 0,
              "has_more": len(paths) > limit, "remaining": None}
    for pending_path in paths[:limit]:
        result["attempted"] += 1
        source_path = None
        intent = None
        try:
            intent = journal.read(pending_path)
            source_path = journal.source_path(intent)
            with maintenance_lock(data_dir), journal.source_lock(source_path):
                try:
                    # Another save/replay may have replaced or completed it
                    # while this batch waited for the source lock.
                    try:
                        intent = journal.read(pending_path)
                    except FileNotFoundError:
                        result["succeeded"] += 1
                        continue
                    if journal.intent_path(journal.source_path(intent)) != pending_path:
                        raise ValueError("pending filename does not match source identity")
                    store = store if store is not None else _get_default_store(Path(data_dir))
                    if store is None:
                        raise RuntimeError("source root has no configured index store")
                    _sync_locked(intent.source_kind, source_path, store)
                    journal.complete(intent)
                    result["succeeded"] += 1
                except Exception as exc:
                    # Keep the marker inside the source lock: an old failure
                    # cannot overwrite a later successful writer's status.
                    _record_error(store, intent.source_kind, source_path, exc)
                    raise
        except Exception as exc:
            result["failed"] += 1
            logger.warning("Session index replay deferred: intent=%s error=%s", pending_path.name,
                           type(exc).__name__)
    if not result["has_more"]:
        # A successful SQL call may have left a newer intent that we correctly
        # refused to remove. A bounded final look must not claim it is gone.
        remaining = journal.pending_paths(result["failed"] + 1)
        result["has_more"] = len(remaining) > result["failed"]
        result["remaining"] = None if result["has_more"] else len(remaining)
    return result
