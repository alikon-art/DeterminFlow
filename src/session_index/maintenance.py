"""Explicit, bounded repair of the index projection.

Operators run it offline. The process that owns Core startup may also run the
resumable session backfill inline before any other writer starts; Workflow
Executor processes never do.
"""

from __future__ import annotations

import heapq
import hashlib
import json
import os
from pathlib import Path

from .models import source_relative_path, revision_number
from .store import SessionIndexStore


SOURCE_KINDS = ("session", "task", "cron")


class SessionIndexMaintenance:
    """Reproject JSON without changing source revisions or business timestamps.

    Rebuild deliberately retains unknown rows and dependency watermarks. A
    missing/unreadable owner is not evidence that it released its references.
    Only a successfully loaded complete source may replace an owner's set.
    """

    def __init__(self, store: SessionIndexStore):
        self.store = store
        self.data_dir = store.data_dir

    def _validate_path(self, source_kind: str, source_path: Path) -> tuple[Path, str]:
        relative = Path(source_relative_path(source_path, self.data_dir))
        if source_kind == "session" and len(relative.parts) == 2 and relative.parts[0] == "sessions":
            source_id = relative.stem
        elif source_kind == "task" and len(relative.parts) == 4 and relative.parts[0] == "workflows" and relative.parts[2] == "tasks":
            from src.workflow.task_files import is_task_sidecar_name

            if is_task_sidecar_name(relative.name):
                raise ValueError("Task sidecars are not session dependency sources")
            source_id = f"{relative.parts[1]}/{relative.stem}"
        elif source_kind == "cron" and relative.as_posix() == "cron/jobs.json":
            source_id = "jobs"
        else:
            raise ValueError("source path does not match the selected source kind")
        if relative.suffix != ".json":
            raise ValueError("index maintenance accepts JSON sources only")
        return self.data_dir / relative, source_id

    def repair_source(self, source_kind: str, source_path: Path) -> dict:
        """Read one latest source; preserve any previous projection on failure."""
        from .journal import maintenance_lock

        with maintenance_lock(self.data_dir, exclusive=True):
            return self._repair_source(source_kind, source_path)

    def _repair_source(self, source_kind: str, source_path: Path) -> dict:
        path, source_id = self._validate_path(source_kind, Path(source_path))
        try:
            with path.open("r", encoding="utf-8") as source:
                data = json.load(source)
            if not isinstance(data, dict):
                raise ValueError("source must be a JSON object")
            revision = revision_number(data.get("storage_revision", 0))
            if source_kind == "session":
                accepted = self.store.upsert_session(data, source_path=path, source_revision=revision, repair=True)
            elif source_kind == "task":
                from .references import task_owner_id, task_reference_sets

                if task_owner_id(data) != source_id:
                    raise ValueError("Task identity does not match its source path")
                outcomes = [self.store.replace_references(
                    kind, source_id, references, source_revision=revision, source_path=path, repair=True,
                ) for kind, references in task_reference_sets(data).items()]
                accepted = all(outcomes)
            else:
                from .references import cron_references

                accepted = self.store.replace_references(
                    "cron", "jobs", cron_references(data), source_revision=revision, source_path=path, repair=True,
                )
            if not accepted:
                self.store.mark_source_error(source_kind, source_id, source_path=path,
                                             error="source_revision_behind_index")
            return {"source_kind": source_kind, "source_id": source_id,
                    "source_path": path.relative_to(self.data_dir).as_posix(),
                    "state": "indexed" if accepted else "stale", "source_revision": revision}
        except (OSError, UnicodeError, ValueError, TypeError) as error:
            self.store.mark_source_error(source_kind, source_id, source_path=path, error=error)
            return {"source_kind": source_kind, "source_id": source_id,
                    "source_path": path.relative_to(self.data_dir).as_posix(),
                    "state": "unknown", "error": type(error).__name__}

    def _source_paths(self, source_kind: str):
        if source_kind == "session":
            yield from self._json_entries(self.data_dir / "sessions")
        elif source_kind == "task":
            from src.workflow.task_files import is_task_sidecar_name

            root = self.data_dir / "workflows"
            if not root.resolve().is_relative_to(self.data_dir):
                raise ValueError("source directory escapes the durable data root")
            try:
                workflows = os.scandir(root)
            except FileNotFoundError:
                if root.is_symlink():
                    raise
                return
            with workflows:
                for workflow in workflows:
                    if not (workflow.is_dir(follow_symlinks=False) or workflow.is_symlink()):
                        continue
                    for path in self._json_entries(Path(workflow.path) / "tasks"):
                        if not is_task_sidecar_name(path.name):
                            yield path
        elif source_kind == "cron":
            path = self.data_dir / "cron/jobs.json"
            try:
                path.stat()
            except FileNotFoundError:
                if path.is_symlink():
                    yield path
            else:
                yield path
        else:
            raise ValueError("source_kind must be session, task or cron")

    def _json_entries(self, directory: Path):
        if not directory.resolve().is_relative_to(self.data_dir):
            raise ValueError("source directory escapes the durable data root")
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.name.endswith(".json"):
                        yield Path(entry.path)
        except FileNotFoundError:
            if directory.is_symlink():
                raise

    def _scan_directory(self, source_kind: str, *, after: str = "", limit: int = 0) -> tuple[list, dict]:
        """Order-independent filename fingerprint, using constant digest memory."""
        count, digest = 0, 0

        def candidates():
            nonlocal count, digest
            for path in self._source_paths(source_kind):
                relative = path.relative_to(self.data_dir).as_posix()
                count += 1
                digest ^= int.from_bytes(hashlib.sha256(relative.encode()).digest(), "big")
                if relative > after:
                    yield relative, path

        if limit:
            batch = heapq.nsmallest(limit + 1, candidates(), key=lambda entry: entry[0])
        else:
            for _ in candidates():
                pass
            batch = []
        return batch, {"scheme": "sha256-xor-count-v1", "count": count, "digest": f"{digest:064x}"}

    def _restart_required(self, source_kind: str, key: str, progress: dict, *, operation: str, processed: int = 0) -> dict:
        result = {**progress, "scan_complete": False, "complete": False, "restart_required": True}
        self.store.set_meta(key, result)
        self.store._set_scan_state(source_kind, finished=False)
        projection = self.store.projection_status(source_kind)
        return {**result, "processed": processed, "source_kind": source_kind, "operation": operation,
                "complete": False, "state": projection["state"]}

    def backfill(self, source_kind: str = "session", *, limit: int = 100,
                 restart: bool = False, operation: str = "backfill") -> dict:
        """Process at most limit source files; resume by durable lexical path.

        Only directory entry names are scanned to find the next bounded batch.
        Source JSON is read for that batch alone. Explicit restart is required
        to discover newly added filenames before an already-completed cursor.
        """
        from .journal import maintenance_lock

        with maintenance_lock(self.data_dir, exclusive=True):
            self.store._ensure_ready(allow_initialize=True)
            return self._backfill(source_kind, limit=limit, restart=restart, operation=operation)

    def _backfill(self, source_kind: str, *, limit: int, restart: bool, operation: str) -> dict:
        if source_kind not in SOURCE_KINDS:
            raise ValueError("source_kind must be session, task or cron")
        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("offline batch limit must be between 1 and 10000")
        if operation not in {"backfill", "rebuild"}:
            raise ValueError("unknown offline operation")
        with self.store._offline_batch():
            return self._backfill_batch(source_kind, limit=limit, restart=restart, operation=operation)

    def _backfill_batch(self, source_kind: str, *, limit: int, restart: bool, operation: str) -> dict:
        key = f"scan:{operation}:{source_kind}"
        previous = None if restart else self.store.get_meta(key)
        if restart or (previous is None and operation == "rebuild"):
            self.store._mark_rebuild_pending(source_kind)
        if previous is not None and (previous.get("restart_required") or not isinstance(previous.get("directory_fingerprint"), dict)):
            return self._restart_required(source_kind, key, previous, operation=operation)
        previous = previous or {"cursor": "", "scan_complete": False, "attempted": 0, "indexed": 0, "errors": 0}
        if previous.get("scan_complete", previous.get("complete", False)):
            try:
                _, fingerprint = self._scan_directory(source_kind)
            except (OSError, ValueError) as error:
                self.store.mark_source_error(source_kind, "__scan__", error=error)
                projection = self.store.projection_status(source_kind)
                return {**previous, "processed": 0, "source_kind": source_kind, "operation": operation,
                        "scan_complete": False, "complete": False, "state": projection["state"],
                        "scan_error": type(error).__name__}
            if fingerprint != previous["directory_fingerprint"]:
                return self._restart_required(source_kind, key, previous, operation=operation)
            with self.store._connection(write=True) as connection:
                self.store._clear_error(connection, source_kind, "__scan__")
            # The process may have stopped after committing the end cursor
            # and before committing the corresponding coverage transition.
            self.store._set_scan_state(source_kind, finished=True)
            projection = self.store.projection_status(source_kind)
            return {**previous, "processed": 0, "source_kind": source_kind, "operation": operation,
                    "complete": projection["complete"], "state": projection["state"]}
        self.store._set_scan_state(source_kind, finished=False)
        after = previous["cursor"]
        try:
            batch, fingerprint = self._scan_directory(source_kind, after=after, limit=limit)
        except (OSError, ValueError) as error:
            self.store.mark_source_error(source_kind, "__scan__", error=error)
            projection = self.store.projection_status(source_kind)
            return {**previous, "processed": 0, "source_kind": source_kind, "operation": operation,
                    "scan_complete": False, "complete": False, "state": projection["state"],
                    "scan_error": type(error).__name__}
        expected = previous.get("directory_fingerprint", fingerprint)
        if fingerprint != expected:
            return self._restart_required(source_kind, key, previous, operation=operation)
        with self.store._connection(write=True) as connection:
            self.store._clear_error(connection, source_kind, "__scan__")
        result = {**previous, "directory_fingerprint": expected}
        processed = 0
        for relative, path in batch[:limit]:
            try:
                outcome = self._repair_source(source_kind, path)
            except ValueError as error:
                # A directory entry may be a symlink outside the data root.
                # Record it without reading it or persisting an outside path.
                source_id = (f"{Path(relative).parts[1]}/{path.stem}" if source_kind == "task"
                             else "jobs" if source_kind == "cron" else path.stem)
                self.store.mark_source_error(source_kind, source_id, error=error)
                outcome = {"state": "unknown"}
            result["attempted"] += 1
            result["indexed"] += outcome["state"] == "indexed"
            result["errors"] += outcome["state"] in {"unknown", "stale"}
            result["cursor"] = relative
            processed += 1
            # Progress and all source outcomes share the enclosing batch
            # transaction. A failure replays this bounded batch as a unit.
            self.store.set_meta(key, {**result, "scan_complete": False})
        result["scan_complete"] = len(batch) <= limit
        if result["scan_complete"]:
            try:
                _, final_fingerprint = self._scan_directory(source_kind)
            except (OSError, ValueError) as error:
                self.store.mark_source_error(source_kind, "__scan__", error=error)
                result["scan_complete"] = False
                self.store.set_meta(key, result)
                projection = self.store.projection_status(source_kind)
                return {**result, "processed": processed, "source_kind": source_kind, "operation": operation,
                        "complete": False, "state": projection["state"], "scan_error": type(error).__name__}
            if final_fingerprint != expected:
                return self._restart_required(source_kind, key, result, operation=operation, processed=processed)
        self.store.set_meta(key, result)
        if result["scan_complete"]:
            self.store._set_scan_state(source_kind, finished=True)
        projection = self.store.projection_status(source_kind)
        return {**result, "processed": processed, "source_kind": source_kind, "operation": operation,
                "complete": projection["complete"], "state": projection["state"]}

    def rebuild(self, source_kind: str = "session", *, limit: int = 100,
                restart: bool = False) -> dict:
        return self.backfill(source_kind, limit=limit, restart=restart, operation="rebuild")

    def prune_missing(self, *, limit: int = 100, dry_run: bool = False) -> dict:
        """Delete unknown session rows whose source file no longer exists.

        Only rows already marked ``unknown`` are examined, in session_id order
        and at most ``limit`` per call; a persisted cursor resumes past rows
        that were kept until the whole set has been examined once. A row is
        removed together with its error marker and pending intent only when
        ``lstat`` of its source path raises FileNotFoundError. Present,
        unreadable or unverifiable sources stay unknown. ``df_session_refs``
        rows are never touched: they belong to Task/Cron owners.
        """
        from .journal import maintenance_lock

        if type(limit) is not int or not 1 <= limit <= 10000:
            raise ValueError("offline batch limit must be between 1 and 10000")
        with maintenance_lock(self.data_dir, exclusive=True):
            self.store._ensure_ready(allow_initialize=True)
            if dry_run:
                return self._prune_missing(limit=limit, dry_run=True)
            with self.store._offline_batch():
                return self._prune_missing(limit=limit, dry_run=False)

    @staticmethod
    def _stat_source(path: Path):
        return os.lstat(path)

    def _missing_source(self, session_id: str, source_path: str) -> str | None:
        """None when the source is confirmed absent, else the reason to keep the row."""
        relative = Path(source_path)
        if (relative.is_absolute() or len(relative.parts) != 2 or relative.parts[0] != "sessions"
                or relative.suffix != ".json" or relative.stem != session_id):
            return "invalid_source_path"
        try:
            self._stat_source(self.data_dir / relative)
        except FileNotFoundError:
            return None
        except OSError as error:
            return type(error).__name__
        return "source_present"

    def _prune_missing(self, *, limit: int, dry_run: bool) -> dict:
        from .journal import PendingJournal

        counters = ("examined", "missing", "deleted", "intents_discarded")
        key = "scan:prune-missing:session"
        previous = None if dry_run else self.store.get_meta(key)
        if not isinstance(previous, dict) or previous.get("scan_complete", True) or not isinstance(previous.get("cursor"), str):
            previous = {**{name: 0 for name in counters}, "kept": {}, "cursor": ""}
        cursor = previous["cursor"]
        run = {**{name: 0 for name in counters}, "kept": {}}
        journal = PendingJournal(self.data_dir)
        table = self.store._table("df_session_index")
        has_more = False
        while run["examined"] < limit:
            size = min(limit - run["examined"], 1000)
            with self.store._connection() as connection:
                rows = self.store._execute(connection, f"SELECT session_id, source_path FROM {table} "
                                           "WHERE source_state='unknown' AND session_id > ? ORDER BY session_id LIMIT ?",
                                           (cursor, size + 1)).fetchall()
            batch = rows[:size]
            has_more = len(rows) > size
            for row in batch:
                cursor = row["session_id"]
                run["examined"] += 1
                reason = self._missing_source(row["session_id"], row["source_path"])
                if reason is not None:
                    run["kept"][reason] = run["kept"].get(reason, 0) + 1
                    continue
                run["missing"] += 1
                if dry_run:
                    continue
                run["deleted"] += self.store.delete_session(row["session_id"])
                # A deleted source can never be replayed; its intent would only
                # keep the pending set non-empty and the projection incomplete.
                run["intents_discarded"] += journal.discard(self.data_dir / row["source_path"])
            if not has_more:
                break
        if not dry_run:
            kept = dict(previous.get("kept") or {})
            for reason, count in run["kept"].items():
                kept[reason] = kept.get(reason, 0) + count
            self.store.set_meta(key, {**{name: previous.get(name, 0) + run[name] for name in counters},
                                      "kept": kept, "cursor": cursor, "scan_complete": not has_more})
        projection = self.store.projection_status("session")
        return {**run, "cursor": cursor, "scan_complete": not has_more, "dry_run": dry_run,
                "source_kind": "session", "operation": "prune-missing",
                "state": projection["state"], "complete": projection["complete"]}
