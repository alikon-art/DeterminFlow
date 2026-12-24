"""Only additive projection schema; native LangGraph tables are never managed."""

from __future__ import annotations

import hashlib
import json

from .models import IndexNotInitialized, SessionIndexError, now_microseconds


SCHEMA_VERSION = 1
MIGRATION_COMPONENT = "session_index"
TABLES = ("df_session_index", "df_session_refs", "df_index_meta", "df_schema_migrations")
SESSION_COLUMNS = (
    "session_id", "session_type", "runtime_scope", "resource_owner", "scope_hash",
    "parent_id", "agent_type", "lifecycle_profile", "workflow_id", "task_id", "node_id",
    "workspace_path", "external_ref", "title", "preview", "status", "message_count",
    "created_at_us", "updated_at_us", "source_revision", "source_path", "source_state",
    "source_error", "indexed_at_us",
    "checkpoint_restricted", "checkpoint_origin",
    "source_size_bytes", "source_hash",
    "checkpoint_thread_id", "checkpoint_turn_id", "result_saved_turn_id",
)
NULLABLE_COLUMNS = frozenset({"created_at_us", "updated_at_us", "source_size_bytes"})
REFERENCE_COLUMNS = ("ref_kind", "ref_owner_id", "session_id", "node_id", "slot", "turn_id",
                     "source_revision", "source_path", "indexed_at_us")
TABLE_COLUMNS = {
    "df_session_index": SESSION_COLUMNS,
    "df_session_refs": REFERENCE_COLUMNS,
    "df_index_meta": ("key", "value", "updated_at_us"),
    "df_schema_migrations": ("component", "version", "checksum", "applied_at_us"),
}
INDEX_PREFIXES = (
    ("df_session_index_updated", ""),
    ("df_session_index_owner_scope", "resource_owner, runtime_scope, scope_hash, "),
    ("df_session_index_owner", "resource_owner, "),
    ("df_session_index_task", "task_id, "),
    ("df_session_index_workflow", "workflow_id, "),
    ("df_session_index_parent", "parent_id, "),
    ("df_session_index_cleanup", "source_state, lifecycle_profile, status, "),
)
# A backend-neutral fingerprint of this component's migration, including the
# schema's ownership, nullable dates, binary ID order and required indexes.
MIGRATION_CHECKSUM = hashlib.sha256(json.dumps({
    "component": MIGRATION_COMPONENT, "version": SCHEMA_VERSION, "tables": TABLE_COLUMNS,
    "nullable_session_columns": sorted(NULLABLE_COLUMNS), "indexes": INDEX_PREFIXES,
    "ordering": "updated_at_us DESC NULLS LAST, session_id DESC; binary/C text collation",
    "refs_index": "session_id", "migration_primary_key": ["component", "version"],
    "references_primary_key": ["ref_kind", "ref_owner_id", "session_id", "node_id", "slot", "turn_id"],
}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def table_name(name: str) -> str:
    if name not in TABLES:
        raise ValueError("unknown session index table")
    return name


def _present_tables(connection) -> set[str]:
    rows = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {row["name"] for row in rows}


def _column_names(connection, table: str) -> set[str]:
    rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
    return {row["name"] for row in rows}


def _has_current_migration(connection) -> bool:
    if not set(TABLE_COLUMNS["df_schema_migrations"]).issubset(
        _column_names(connection, "df_schema_migrations")
    ):
        raise SessionIndexError("unsupported DF migration metadata; explicit migration is required")
    rows = connection.execute(
        f"SELECT version, checksum FROM {table_name('df_schema_migrations')} "
        "WHERE component=? ORDER BY version", (MIGRATION_COMPONENT,)).fetchall()
    if not rows:
        return False
    if [(row["version"], row["checksum"]) for row in rows] != [(SCHEMA_VERSION, MIGRATION_CHECKSUM)]:
        raise SessionIndexError("unsupported session index migration version or checksum")
    return True


def initialize_schema(connection) -> None:
    names = {name: table_name(name) for name in TABLES}
    present = _present_tables(connection)
    current = _has_current_migration(connection) if "df_schema_migrations" in present else False
    projection_tables = set(TABLES) - {"df_schema_migrations"}
    if current:
        verify_schema(connection)
    elif projection_tables & present:
        # Never relabel an unknown/pre-existing schema as this migration.
        raise SessionIndexError("untracked session index schema; explicit migration is required")
    session = names["df_session_index"]
    integers = {"message_count", "created_at_us", "updated_at_us", "source_revision", "indexed_at_us", "checkpoint_restricted", "source_size_bytes"}
    columns = [
        f"{name} {'BIGINT' if name in integers else 'TEXT'}" + ("" if name in NULLABLE_COLUMNS else " NOT NULL") + (
            " PRIMARY KEY" if name == "session_id" else ""
        ) for name in SESSION_COLUMNS
    ]
    connection.execute(f"CREATE TABLE IF NOT EXISTS {session} ({', '.join(columns)})")
    connection.execute(f"""CREATE TABLE IF NOT EXISTS {names['df_session_refs']} (
        ref_kind TEXT NOT NULL, ref_owner_id TEXT NOT NULL,
        session_id TEXT NOT NULL, node_id TEXT NOT NULL, slot TEXT NOT NULL,
        turn_id TEXT NOT NULL,
        source_revision BIGINT NOT NULL, source_path TEXT NOT NULL, indexed_at_us BIGINT NOT NULL,
        PRIMARY KEY (ref_kind, ref_owner_id, session_id, node_id, slot, turn_id)
    )""")
    connection.execute(f"""CREATE TABLE IF NOT EXISTS {names['df_index_meta']} (
        key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at_us BIGINT NOT NULL
    )""")
    connection.execute(f"""CREATE TABLE IF NOT EXISTS {names['df_schema_migrations']} (
        component TEXT NOT NULL, version INTEGER NOT NULL,
        checksum TEXT NOT NULL, applied_at_us BIGINT NOT NULL,
        PRIMARY KEY (component, version)
    )""")
    for name, prefix in INDEX_PREFIXES:
        connection.execute(f"CREATE INDEX IF NOT EXISTS {name} ON {session} ({prefix}updated_at_us DESC, session_id DESC)")
    connection.execute(
        f"CREATE INDEX IF NOT EXISTS df_session_refs_session ON {names['df_session_refs']} (session_id)")
    if not current:
        connection.execute(
            f"INSERT INTO {names['df_schema_migrations']} (component, version, checksum, applied_at_us) VALUES (?, ?, ?, ?)",
            (MIGRATION_COMPONENT, SCHEMA_VERSION, MIGRATION_CHECKSUM, now_microseconds()))
    verify_schema(connection)


def verify_schema(connection) -> None:
    present = _present_tables(connection)
    if not set(TABLES).issubset(present):
        raise IndexNotInitialized("session index schema is not initialized; run the explicit init command")
    if not _has_current_migration(connection):
        raise SessionIndexError("session index component migration is missing")
    for table, required in TABLE_COLUMNS.items():
        if not set(required).issubset(_column_names(connection, table)):
            raise SessionIndexError("session index schema has missing projection columns")
