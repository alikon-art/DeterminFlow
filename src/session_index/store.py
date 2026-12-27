"""Synchronous, thread-safe SQL projections sharing the configured DF database."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import threading
import uuid

from .models import (
    DataRootMismatch, ERROR_LIMIT, IndexIncomplete, IndexNotInitialized, SessionIndexError,
    decode_cursor, encode_cursor, identifier, now_microseconds, public_session,
    revision_number, session_projection, source_fingerprint, source_relative_path,
)
from .schema import (
    SCHEMA_VERSION, SESSION_COLUMNS, initialize_schema, table_name, verify_schema,
)
from .store_pending import (
    merge_pending, pending_source_checker, pending_summary, probe_pending, source_is_pending,
)


ROOT_ID_FILE = ".df-session-index-id"
PROJECTION_FORMAT_VERSION = 1
SOURCE_KINDS = ("session", "task", "cron")


def _default_connection(settings, *, read_only=False):
    # Configuration owns all driver loading, connections and pool policy.
    from src.database import connect_database

    return connect_database(settings, read_only=read_only)


class SessionIndexStore:
    """A rebuildable projection, never a source of permission to remove history.

    Connection ownership is per operation so existing Session worker threads
    never share a sqlite3 connection.
    ``connection_factory`` is a narrow DB-API context-manager test seam.
    """

    def __init__(self, settings, data_dir: Path, *, connection_factory=None):
        self.settings = settings
        self.data_dir = Path(data_dir).expanduser().resolve()
        self._connect = connection_factory or _default_connection
        self._ready = False
        self._ready_lock = threading.Lock()
        self._root_identity = ""
        self._batch_local = threading.local()

    def _table(self, name: str) -> str:
        return table_name(name)

    def _execute(self, connection, sql: str, parameters=()):
        return connection.execute(sql, parameters)

    @contextmanager
    def _connection(self, *, write=False):
        batch = getattr(self._batch_local, "state", None)
        if batch is not None:
            if batch["failed"]:
                raise SessionIndexError("offline index batch is rollback-only")
            try:
                yield batch["connection"]
            except BaseException:
                batch["failed"] = True
                raise
            return
        context = (self._connect(self.settings, read_only=not write) if self._connect is _default_connection
                   else self._connect(self.settings))
        with context as connection:
            try:
                if write:
                    connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    @contextmanager
    def _offline_batch(self):
        """One explicit maintenance batch, scoped to this Store and thread.

        Nested operations borrow its transaction without committing it. An
        error in any borrowed SQL scope poisons the whole transaction, even
        when a caller catches that error. Normal saves never enter this scope.
        """
        current = getattr(self._batch_local, "state", None)
        if current is not None:
            try:
                yield current["connection"]
            except BaseException:
                current["failed"] = True
                raise
            return
        self._ensure_ready(allow_initialize=True)
        with self._connection(write=True) as connection:
            batch = {"connection": connection, "failed": False}
            self._batch_local.state = batch
            try:
                yield connection
                if batch["failed"]:
                    raise SessionIndexError("offline index batch is rollback-only")
            finally:
                del self._batch_local.state

    def initialize(self) -> dict:
        """Explicit additive setup; does not initialize or migrate native tables."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._connection(write=True) as connection:
            initialize_schema(connection)
            self._bind_root(connection)
            self._initialize_projection_states(connection)
        self._ready = True
        return self.verify()

    def _read_root_marker(self) -> str:
        try:
            value = (self.data_dir / ROOT_ID_FILE).read_text(encoding="ascii").strip()
            if len(value) != 32 or uuid.UUID(hex=value).hex != value:
                raise ValueError
            return value
        except (OSError, ValueError, UnicodeError):
            raise DataRootMismatch("session index data-root identity is missing or invalid") from None

    def _create_root_marker(self) -> str:
        marker = self.data_dir / ROOT_ID_FILE
        value = uuid.uuid4().hex
        try:
            descriptor = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return self._read_root_marker()
        try:
            with os.fdopen(descriptor, "w", encoding="ascii") as output:
                output.write(value + "\n")
                output.flush()
                os.fsync(output.fileno())
            if os.name != "nt":
                directory = os.open(self.data_dir, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
        except BaseException:
            marker.unlink(missing_ok=True)
            raise
        return value

    def _bind_root(self, connection) -> None:
        bound = self._get_meta(connection, "data_root")
        if bound is not None:
            self._check_root(connection)
            return
        marker = self.data_dir / ROOT_ID_FILE
        identity = self._read_root_marker() if marker.exists() else self._create_root_marker()
        self._set_meta(connection, "data_root", {"identity": identity})

    def _check_root(self, connection) -> str:
        bound = self._get_meta(connection, "data_root")
        if not isinstance(bound, dict) or bound.get("identity") != self._read_root_marker():
            raise DataRootMismatch("session index database belongs to another data root")
        return bound["identity"]

    def verify(self) -> dict:
        """Read-only schema/root verification."""
        if not Path(self.settings.sqlite_path).is_file():
            raise IndexNotInitialized("session index database is not initialized")
        with self._connection() as connection:
            verify_schema(connection)
            identity = self._check_root(connection)
            for kind in SOURCE_KINDS:
                self._projection_info(connection, kind)
        self._root_identity = identity
        self._ready = True
        return {"schema_version": SCHEMA_VERSION, "data_root_identity": identity,
                "projection_format_version": PROJECTION_FORMAT_VERSION}

    def _ensure_ready(self, *, allow_initialize: bool = False) -> None:
        if self._ready:
            return
        with self._ready_lock:
            if not self._ready:
                if allow_initialize:
                    self.initialize()
                else:
                    self.verify()

    def _get_meta(self, connection, key: str):
        sql = f"SELECT value FROM {self._table('df_index_meta')} WHERE key=?"
        row = self._execute(connection, sql, (key,)).fetchone()
        return json.loads(row["value"]) if row is not None else None

    def _set_meta(self, connection, key: str, value) -> None:
        self._execute(connection, f"""INSERT INTO {self._table('df_index_meta')}
            (key, value, updated_at_us) VALUES (?, ?, ?)
            ON CONFLICT (key) DO UPDATE SET value=excluded.value, updated_at_us=excluded.updated_at_us""",
            (key, json.dumps(value, ensure_ascii=False, separators=(",", ":")), now_microseconds()))

    @staticmethod
    def _projection_kind(source_kind: str) -> str:
        return "task" if source_kind == "node" else source_kind

    def _source_entry_exists(self, source_kind: str) -> bool:
        """Conservative first-entry probe only; never parse history on setup."""
        path = self.data_dir / {"session": "sessions", "task": "workflows", "cron": "cron/jobs.json"}[source_kind]
        if not path.resolve().is_relative_to(self.data_dir):
            raise ValueError("source directory escapes the durable data root")
        if source_kind == "cron":
            return path.exists() or path.is_symlink()
        try:
            with os.scandir(path) as entries:
                return next(entries, None) is not None
        except FileNotFoundError:
            return False

    def _initialize_projection_states(self, connection) -> None:
        for kind in SOURCE_KINDS:
            key = f"projection:{kind}"
            if self._get_meta(connection, key) is not None:
                self._projection_info(connection, kind)
                continue
            try:
                has_history = self._source_entry_exists(kind)
                state = "unbuilt" if has_history else "ready"
            except (OSError, ValueError):
                has_history, state = True, "repair_required"
            # Missing format metadata must not certify pre-existing cache data.
            if kind == "session":
                cached = self._execute(connection, f"SELECT 1 FROM {self._table('df_session_index')} LIMIT 1").fetchone()
                has_history = has_history or cached is not None
                if cached is not None and state == "ready":
                    state = "unbuilt"
            else:
                kinds = ("task", "node") if kind == "task" else (kind,)
                for ref_kind in kinds:
                    prefix = "reference:" + json.dumps([ref_kind], separators=(",", ":"))[:-1] + ",%"
                    cached = self._execute(connection, f"SELECT 1 FROM {self._table('df_index_meta')} "
                                           "WHERE key LIKE ? LIMIT 1", (prefix,)).fetchone()
                    if cached is not None:
                        has_history = True
                        if state == "ready":
                            state = "unbuilt"
            self._set_meta(connection, key, {"format_version": PROJECTION_FORMAT_VERSION,
                                            "coverage_state": "unbuilt" if has_history else "scanned", "state": state})

    def _projection_info(self, connection, source_kind: str, *, pending=None) -> dict:
        kind = self._projection_kind(source_kind)
        value = self._get_meta(connection, f"projection:{kind}")
        value = value if isinstance(value, dict) else {
            "format_version": PROJECTION_FORMAT_VERSION, "coverage_state": "unbuilt", "state": "unbuilt",
        }
        if value.get("format_version") != PROJECTION_FORMAT_VERSION:
            raise SessionIndexError("unsupported session index projection format version")
        if value.get("state") not in {"unbuilt", "building", "ready", "repair_required"}:
            raise SessionIndexError("invalid session index projection state")
        if value.get("coverage_state") not in {"unbuilt", "building", "scanned"} or (
            value["state"] == "ready" and value["coverage_state"] != "scanned"
        ):
            raise SessionIndexError("invalid session index projection coverage")
        info = {**value, "source_kind": kind, "complete": value["state"] == "ready"}
        if pending is not None and kind in pending["source_kinds"]:
            info.update(state="repair_required", complete=False, pending=True)
        return info

    def projection_status(self, source_kind: str, *, include_pending: bool = True) -> dict:
        """Projection health; ``include_pending=False`` reports the persisted state only.

        Startup hydration needs the durable coverage decision separately from
        short-lived intents that normal saves create and remove within a lock.
        """
        kind = self._projection_kind(source_kind)
        if kind not in SOURCE_KINDS:
            raise ValueError("unknown projection source kind")
        self._ensure_ready()
        pending = probe_pending(self.data_dir) if include_pending else None
        with self._connection() as connection:
            return self._projection_info(connection, kind, pending=pending)

    def delete_session(self, session_id: str) -> bool:
        """Remove one session's cached row after its owner deleted the source.

        Only the source owner's explicit deletion calls this; a rebuild never
        does. Dependency references stay: they belong to Task/Cron owners and a
        missing session is not evidence that those owners released it.
        """
        identifier(session_id, "session_id")
        self._ensure_ready()
        with self._connection(write=True) as connection:
            cursor = self._execute(connection, f"DELETE FROM {self._table('df_session_index')} WHERE session_id=?",
                                   (session_id,))
            deleted = cursor.rowcount > 0
            self._execute(connection, f"DELETE FROM {self._table('df_index_meta')} WHERE key=?",
                          ("source_error:" + self._source_key("session", session_id),))
            self._refresh_projection_state(connection, "session")
        return deleted

    def delete_task_references(self, ref_owner_id: str) -> int:
        """Drop a removed Task's holder rows and their version markers.

        Only the removal of the Task source itself calls this. Without the
        Task file nothing can replace the rows, and they would keep naming
        sessions on behalf of an owner that no longer exists.
        """
        self._ensure_ready()
        deleted = 0
        with self._connection(write=True) as connection:
            for kind in ("task", "node"):
                cursor = self._execute(
                    connection,
                    f"DELETE FROM {self._table('df_session_refs')} WHERE ref_kind=? AND ref_owner_id=?",
                    (kind, ref_owner_id))
                deleted += max(cursor.rowcount, 0)
                key = self._source_key(kind, ref_owner_id)
                self._execute(connection, f"DELETE FROM {self._table('df_index_meta')} WHERE key IN (?, ?)",
                              ("reference:" + key, "source_error:" + key))
            self._refresh_projection_state(connection, "task")
        return deleted

    def _refresh_projection_state(self, connection, source_kind: str) -> None:
        kind = self._projection_kind(source_kind)
        if kind not in SOURCE_KINDS:
            return
        current = self._projection_info(connection, kind)
        kinds = ("task", "node") if kind == "task" else (kind,)
        errors = False
        for error_kind in kinds:
            prefix = "source_error:" + json.dumps([error_kind], separators=(",", ":"))[:-1] + ","
            # Keys use binary/C collation. The prefix ends in ','; '-' is its
            # exclusive upper bound. Probe existence, never recount every
            # unresolved source for every row of a large rebuild.
            upper = prefix[:-1] + "-"
            errors = errors or self._execute(connection, f"SELECT 1 FROM {self._table('df_index_meta')} "
                                            "WHERE key >= ? AND key < ? LIMIT 1", (prefix, upper)).fetchone() is not None
        if kind == "session":
            errors = errors or self._execute(connection, f"SELECT 1 FROM {self._table('df_session_index')} "
                                            "WHERE source_state='unknown' LIMIT 1").fetchone() is not None
        coverage = current.get("coverage_state", "unbuilt")
        state = "repair_required" if errors else {"unbuilt": "unbuilt", "building": "building", "scanned": "ready"}[coverage]
        self._set_meta(connection, f"projection:{kind}", {"format_version": PROJECTION_FORMAT_VERSION,
                                                        "coverage_state": coverage, "state": state})

    def _set_scan_state(self, source_kind: str, *, finished: bool) -> None:
        self._ensure_ready(allow_initialize=True)
        kind = self._projection_kind(source_kind)
        if kind not in SOURCE_KINDS:
            raise ValueError("unknown projection source kind")
        with self._connection(write=True) as connection:
            self._set_meta(connection, f"projection:{kind}", {
                "format_version": PROJECTION_FORMAT_VERSION,
                "coverage_state": "scanned" if finished else "building", "state": "building",
            })
            self._refresh_projection_state(connection, kind)

    def get_meta(self, key: str):
        self._ensure_ready()
        with self._connection() as connection:
            return self._get_meta(connection, key)

    def set_meta(self, key: str, value) -> None:
        if key == "data_root" or key.startswith(("reference:", "source_error:", "projection:")):
            raise ValueError("reserved session index metadata key")
        self._ensure_ready(allow_initialize=True)
        with self._connection(write=True) as connection:
            self._set_meta(connection, key, value)

    @staticmethod
    def _source_key(kind: str, owner: str) -> str:
        # JSON avoids delimiter collisions in opaque owner IDs.
        return json.dumps([identifier(kind, "source_kind"), identifier(owner, "source_id")], separators=(",", ":"))

    def _clear_error(self, connection, kind: str, owner: str) -> None:
        self._execute(connection, f"DELETE FROM {self._table('df_index_meta')} WHERE key=?",
                      ("source_error:" + self._source_key(kind, owner),))
        self._refresh_projection_state(connection, kind)

    def _verify_repair_source(self, source_path: Path, source_revision: int) -> dict:
        with Path(source_path).open("r", encoding="utf-8") as source:
            current = json.load(source)
        if not isinstance(current, dict) or revision_number(current.get("storage_revision", 0)) != source_revision:
            raise ValueError("repair source revision does not match the current durable source")
        return current

    def _record_conflict(self, connection, kind: str, owner: str, relative: str, revision: int) -> None:
        self._set_meta(connection, "source_error:" + self._source_key(kind, owner),
                       {"source_kind": kind, "source_id": owner, "source_path": relative,
                        "source_revision": revision, "state": "unknown", "error": "same_revision_conflict"})
        self._refresh_projection_state(connection, kind)

    def upsert_session(self, data: dict, *, source_path: Path, source_revision: int, repair: bool = False) -> bool:
        """Accept newer or identical versions; conflicting equals stay unknown.

        Explicit offline repair may replace an equal revision only after
        verifying that the requested payload matches the current source file.
        Source hash describes canonical JSON UTF-8. Source size is the actual
        source file's stat size, or unknown when the source cannot be stated.
        """
        relative = source_relative_path(source_path, self.data_dir)
        values = session_projection(data, source_path=relative, source_revision=source_revision)
        try:
            values["source_size_bytes"] = Path(source_path).stat().st_size
        except OSError:
            values["source_size_bytes"] = None
        if Path(relative).stem != values["session_id"]:
            raise ValueError("session_id must match its source filename")
        if repair:
            current = self._verify_repair_source(source_path, source_revision)
            if source_fingerprint(current)[1] != values["source_hash"]:
                raise ValueError("repair payload does not match the current durable source")
        self._ensure_ready(allow_initialize=True)
        table = self._table("df_session_index")
        assignments = ", ".join(f"{name}=excluded.{name}" for name in SESSION_COLUMNS if name != "session_id")
        placeholders = ", ".join("?" for _ in SESSION_COLUMNS)
        with self._connection(write=True) as connection:
            equal_condition = "1=1" if repair else f"{table}.source_hash = excluded.source_hash"
            cursor = self._execute(connection, f"""INSERT INTO {table}
                ({', '.join(SESSION_COLUMNS)}) VALUES ({placeholders})
                ON CONFLICT (session_id) DO UPDATE SET {assignments}
                WHERE {table}.source_revision < excluded.source_revision
                   OR ({table}.source_revision = excluded.source_revision AND {equal_condition})""",
                tuple(values[name] for name in SESSION_COLUMNS))
            accepted = cursor.rowcount > 0
            if accepted:
                self._clear_error(connection, "session", values["session_id"])
            else:
                current = self._execute(connection, f"SELECT source_revision, source_hash FROM {table} WHERE session_id=?",
                                        (values["session_id"],)).fetchone()
                if current["source_revision"] == source_revision and current["source_hash"] != values["source_hash"]:
                    self._execute(connection, f"UPDATE {table} SET source_state='unknown', source_error='same_revision_conflict' WHERE session_id=?",
                                  (values["session_id"],))
                    self._record_conflict(connection, "session", values["session_id"], relative, source_revision)
            return accepted

    def replace_references(self, ref_kind: str, ref_owner_id: str, references: list[dict], *,
                           source_revision: int, source_path: Path | None = None, repair: bool = False) -> bool:
        """Replace a complete owner set, retaining a version even for empty sets.

        References deliberately have no foreign key to the session cache: a
        missing or rebuilt cache row cannot erase a real durable dependency.
        """
        if ref_kind not in {"task", "node", "cron"}:
            raise ValueError("reference kind must be task, node or cron")
        key = "reference:" + self._source_key(ref_kind, ref_owner_id)
        revision = revision_number(source_revision)
        relative = source_relative_path(source_path, self.data_dir) if source_path is not None else ""
        normalized = set()
        for reference in references:
            if not isinstance(reference, dict):
                raise ValueError("reference must be an object")
            turn_id = reference.get("turn_id", "")
            if turn_id is None:
                turn_id = ""
            if not isinstance(turn_id, str):
                raise ValueError("reference turn_id must be a string")
            normalized.add((identifier(reference.get("session_id"), "reference session_id"),
                            str(reference.get("node_id") or ""), str(reference.get("slot") or ""), turn_id))
        reference_hash = source_fingerprint({"references": sorted(normalized)})[1]
        if repair:
            if source_path is None:
                raise ValueError("reference repair requires a durable source path")
            current_source = self._verify_repair_source(source_path, source_revision)
            from .references import cron_references, task_owner_id, task_reference_sets

            if ref_kind == "cron":
                expected = cron_references(current_source)
                if ref_owner_id != "jobs":
                    raise ValueError("Cron repair owner does not match its durable source")
            else:
                if task_owner_id(current_source) != ref_owner_id:
                    raise ValueError("Task repair owner does not match its durable source")
                expected = task_reference_sets(current_source)[ref_kind]
            expected_normalized = {(item["session_id"], str(item.get("node_id") or ""), str(item.get("slot") or ""),
                                    item.get("turn_id") or "")
                                   for item in expected}
            if normalized != expected_normalized:
                raise ValueError("reference repair set does not match its durable source")
        self._ensure_ready(allow_initialize=True)
        meta = self._table("df_index_meta")
        refs = self._table("df_session_refs")
        with self._connection(write=True) as connection:
            self._execute(connection, f"""INSERT INTO {meta} (key, value, updated_at_us)
                VALUES (?, ?, ?) ON CONFLICT (key) DO NOTHING""",
                (key, '{"source_revision":-1}', now_microseconds()))
            current = self._get_meta(connection, key)
            if revision < current["source_revision"]:
                return False
            if revision == current["source_revision"] and current.get("reference_hash") != reference_hash and not repair:
                self._record_conflict(connection, ref_kind, ref_owner_id, relative, revision)
                return False
            self._execute(connection, f"DELETE FROM {refs} WHERE ref_kind=? AND ref_owner_id=?",
                          (ref_kind, ref_owner_id))
            stamp = now_microseconds()
            for session_id, node_id, slot, turn_id in sorted(normalized):
                self._execute(connection, f"""INSERT INTO {refs}
                    (ref_kind, ref_owner_id, session_id, node_id, slot, turn_id, source_revision, source_path, indexed_at_us)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (ref_kind, ref_owner_id, session_id, node_id, slot, turn_id, revision, relative, stamp))
            self._set_meta(connection, key, {"source_revision": revision, "source_path": relative,
                                            "reference_hash": reference_hash})
            self._clear_error(connection, ref_kind, ref_owner_id)
            return True

    def get_session(self, session_id: str) -> dict | None:
        self._ensure_ready()
        pending = probe_pending(self.data_dir)
        default_path = f"sessions/{session_id}.json"
        if self._session_is_pending(default_path, pending):
            raise IndexIncomplete("session", "repair_required")
        with self._connection() as connection:
            row = self._execute(connection, f"SELECT * FROM {self._table('df_session_index')} WHERE session_id=?",
                                (session_id,)).fetchone()
            pending = merge_pending(pending, probe_pending(self.data_dir))
            relative_path = row["source_path"] if row is not None else default_path
            if self._session_is_pending(relative_path, pending):
                raise IndexIncomplete("session", "repair_required")
            projection = self._projection_info(connection, "session", pending=pending)
        if row is None:
            if not projection["complete"]:
                raise IndexIncomplete("session", projection["state"])
            return None
        return {**public_session(row), "state": projection["state"], "complete": projection["complete"],
                "projection_format_version": projection["format_version"]}

    def _session_is_pending(self, source_path: str, pending: dict) -> bool:
        return (pending["unknown"] or pending["has_more"] or source_path in pending["source_paths"]
                or source_is_pending(self.data_dir, source_path))

    def list_sessions(self, *, resource_owner=None, runtime_scope=None, scope_hash=None,
                      session_type=None, status=None, task_id=None, workflow_id=None,
                      parent_id=None, node_id=None, source_state=None, lifecycle_profile=None,
                      limit: int = 100, cursor: str | None = None) -> dict:
        """Internal indexed query; callers supply their authorized owner/scope.

        Ordering is newest updated_at then descending ID, with unknown dates
        last. The opaque keyset cursor never uses OFFSET.
        """
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError("session query limit must be between 1 and 1000")
        clauses, parameters, filters = [], [], {}
        for name, value in (
            ("resource_owner", resource_owner), ("runtime_scope", runtime_scope),
            ("scope_hash", scope_hash), ("session_type", session_type), ("status", status),
            ("task_id", task_id), ("workflow_id", workflow_id), ("parent_id", parent_id),
            ("node_id", node_id), ("source_state", source_state), ("lifecycle_profile", lifecycle_profile),
        ):
            if value is not None:
                if not isinstance(value, str):
                    raise ValueError("session filters must be strings")
                clauses.append(f"{name}=?")
                parameters.append(value)
                filters[name] = value
        self._ensure_ready()
        context = hashlib.sha256(json.dumps([self._root_identity, filters], sort_keys=True,
                                           separators=(",", ":")).encode()).hexdigest()
        if cursor is not None:
            stamp, session_id = decode_cursor(cursor, context)
            if stamp is None:
                clauses.append("(updated_at_us IS NULL AND session_id < ?)")
                parameters.append(session_id)
            else:
                clauses.append("(updated_at_us < ? OR (updated_at_us = ? AND session_id < ?) OR updated_at_us IS NULL)")
                parameters.extend((stamp, stamp, session_id))
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        parameters.append(limit + 1)
        pending = probe_pending(self.data_dir)
        with self._connection() as connection:
            rows = self._execute(connection, f"SELECT * FROM {self._table('df_session_index')}{where} "
                                 "ORDER BY updated_at_us DESC NULLS LAST, session_id DESC LIMIT ?", tuple(parameters)).fetchall()
            pending = merge_pending(pending, probe_pending(self.data_dir))
            scanned = rows[:limit]
            if pending["unknown"] or pending["has_more"]:
                visible = []
            else:
                # List once, only now that the rows are read: an intent that
                # appeared during the query is then still seen.
                source_pending = pending_source_checker(self.data_dir)
                visible = [row for row in scanned if row["source_path"] not in pending["source_paths"]
                           and not source_pending(row["source_path"])]
            if len(visible) != len(scanned):
                pending["source_kinds"].add("session")
            projection = self._projection_info(connection, "session", pending=pending)
        items = [public_session(row) for row in visible]
        # Advance by inspected candidates, including hidden pending rows. A
        # bounded empty page must never reproduce the same cursor forever.
        next_cursor = encode_cursor(scanned[-1]["updated_at_us"], scanned[-1]["session_id"], context) if len(rows) > limit else None
        return {"items": items, "next_cursor": next_cursor, "state": projection["state"],
                "complete": projection["complete"], "projection_format_version": projection["format_version"],
                "pending": pending_summary(pending)}

    def get_references(self, session_id: str) -> list[dict]:
        self._ensure_ready()
        pending = probe_pending(self.data_dir)
        with self._connection() as connection:
            rows = self._execute(connection, f"SELECT * FROM {self._table('df_session_refs')} WHERE session_id=? "
                                 "ORDER BY ref_kind, ref_owner_id, node_id, slot, turn_id", (session_id,)).fetchall()
            pending = merge_pending(pending, probe_pending(self.data_dir))
            projections = [self._projection_info(connection, kind, pending=pending) for kind in ("task", "cron")]
        state = self._aggregate_state(projections)
        if pending["source_kinds"]:
            state = "repair_required"
        complete = state == "ready"
        if not rows and not complete:
            raise IndexIncomplete("references", state)
        return [{**dict(row), "complete": complete, "state": state} for row in rows]

    def mark_source_error(self, source_kind: str, source_id: str, *, source_path: Path | None = None,
                          error, source_revision: int | None = None) -> None:
        """Expose unknown sources without deleting cached rows or dependencies."""
        key = "source_error:" + self._source_key(source_kind, source_id)
        relative = source_relative_path(source_path, self.data_dir) if source_path is not None else ""
        revision = revision_number(source_revision) if source_revision is not None else None
        # Exception strings can contain source bodies or credentials. Persist
        # only the exception class; explicit caller classifications are bounded.
        message = (type(error).__name__ if isinstance(error, BaseException) else str(error))[:ERROR_LIMIT]
        self._ensure_ready(allow_initialize=True)
        with self._connection(write=True) as connection:
            if source_kind == "session":
                sql = f"SELECT source_revision FROM {self._table('df_session_index')} WHERE session_id=?"
                row = self._execute(connection, sql, (source_id,)).fetchone()
                if row is not None and revision is not None and revision < row["source_revision"]:
                    return
                self._execute(connection, f"UPDATE {self._table('df_session_index')} SET source_state=?, source_error=? "
                              "WHERE session_id=?", ("unknown", message, source_id))
            elif revision is not None and source_kind in {"task", "node", "cron"}:
                current = self._get_meta(connection, "reference:" + self._source_key(source_kind, source_id))
                if current is not None and revision < current["source_revision"]:
                    return
            self._set_meta(connection, key, {"source_kind": source_kind, "source_id": source_id,
                                            "source_path": relative, "source_revision": revision,
                                            "state": "unknown", "error": message})
            self._refresh_projection_state(connection, source_kind)

    def _mark_rebuild_pending(self, source_kind: str) -> None:
        """Only maintenance under its exclusive source gate calls this method.

        Mark, then rederive: files absent from a rebuild retain unknown cached
        rows/dependencies. No source/native row or version watermark is deleted.
        """
        self._ensure_ready(allow_initialize=True)
        with self._connection(write=True) as connection:
            if source_kind == "session":
                self._execute(connection, f"UPDATE {self._table('df_session_index')} "
                              "SET source_state='unknown', source_error='rebuild_pending' WHERE source_state='ready'")
                self._refresh_projection_state(connection, source_kind)
                return
            kinds = ("task", "node") if source_kind == "task" else (source_kind,)
            meta = self._table("df_index_meta")
            for kind in kinds:
                prefix = "reference:" + json.dumps([kind], separators=(",", ":"))[:-1] + ",%"
                cursor = self._execute(connection, f"SELECT key, value FROM {meta} WHERE key LIKE ? ORDER BY key", (prefix,))
                while batch := cursor.fetchmany(256):
                    for row in batch:
                        ref_kind, owner = json.loads(row["key"][len("reference:"):])
                        reference = json.loads(row["value"])
                        value = {"source_kind": ref_kind, "source_id": owner,
                                 "source_path": reference.get("source_path", ""),
                                 "source_revision": reference["source_revision"],
                                 "state": "unknown", "error": "rebuild_pending"}
                        self._execute(connection, f"""INSERT INTO {meta} (key, value, updated_at_us)
                            VALUES (?, ?, ?) ON CONFLICT (key) DO NOTHING""",
                            ("source_error:" + self._source_key(ref_kind, owner), json.dumps(value), now_microseconds()))
            self._refresh_projection_state(connection, source_kind)

    @staticmethod
    def _aggregate_state(projections) -> str:
        states = {projection["state"] for projection in projections}
        return next((state for state in ("repair_required", "building", "unbuilt") if state in states), "ready")

    def status(self, *, error_limit: int = 100) -> dict:
        if type(error_limit) is not int or not 1 <= error_limit <= 1000:
            raise ValueError("error_limit must be between 1 and 1000")
        result = self.verify()
        pending = probe_pending(self.data_dir)
        with self._connection() as connection:
            result["projections"] = {kind: self._projection_info(connection, kind, pending=pending) for kind in SOURCE_KINDS}
            result["state"] = self._aggregate_state(result["projections"].values())
            result["complete"] = result["state"] == "ready"
            result["pending"] = pending_summary(pending)
            for name, table in (("sessions", "df_session_index"), ("references", "df_session_refs")):
                result[name] = self._execute(connection, f"SELECT COUNT(*) AS count FROM {self._table(table)}").fetchone()["count"]
            result["unknown_sessions"] = self._execute(
                connection, f"SELECT COUNT(*) AS count FROM {self._table('df_session_index')} WHERE source_state='unknown'",
            ).fetchone()["count"]
            meta = self._table("df_index_meta")
            result["source_errors"] = self._execute(connection, f"SELECT COUNT(*) AS count FROM {meta} WHERE key LIKE ?",
                                                   ("source_error:%",)).fetchone()["count"]
            rows = self._execute(connection, f"SELECT value FROM {meta} WHERE key LIKE ? ORDER BY key LIMIT ?",
                                 ("source_error:%", error_limit)).fetchall()
            result["errors"] = [json.loads(row["value"]) for row in rows]
            progress = self._execute(connection, f"SELECT key, value FROM {meta} WHERE key LIKE ? ORDER BY key",
                                     ("scan:%",)).fetchall()
            result["progress"] = {row["key"]: json.loads(row["value"]) for row in progress}
        return result
