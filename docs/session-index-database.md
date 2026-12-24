# DF database and session index

## Scope and source authority

Core keeps one local SQLite database. It holds the native session checkpoints and a small index of sessions,
Workflow Tasks and Cron runs. Session and Task JSON files stay the source of truth.

An index is a rebuildable projection, never a final permission to delete a session, resume a task or bypass
owner checks. Active execution, source saving, native checkpoint state and actual task dependencies remain
authoritative. An unreadable source is unknown, not a released reference.

Archive and deletion of inactive Workflow Tasks and their Sessions are described in
[storage retention](storage-retention.md); they remove a session's index row and a Task's holder rows under the
same locks as deletion.

## Database layout

New installations use `df.sqlite` in the data directory. `DF_DATABASE_SQLITE_PATH` selects another file.

| Table | Purpose |
| --- | --- |
| `df_session_index` | Bounded summary, owner/scope, source identity/revision, timestamps, lineage and health per session |
| `df_session_refs` | Actual task/node/Cron references, including their source and revision; independent of cache-row existence |
| `df_index_meta` | Data-root binding, projection format/build progress, health and reference-owner revision watermarks |
| `df_schema_migrations` | Versioned, checked DF-owned migrations; independent of native saver migrations |

All DF index tables are additive. Rebuilding projection data must not drop the database file, native tables, DF
migrations or unrelated Core tables. A stable data-root identity prevents accidentally attaching the index to
another source directory.

Timestamps are UTC microseconds. Missing or invalid source times remain unknown and cannot be interpreted as
expired. Payloads contain bounded title and last-message previews and counts, not complete conversations or
checkpoint bodies.

SQLite uses WAL and `synchronous=FULL`. The runtime must contain the
[WAL-reset concurrency fix](https://sqlite.org/wal.html): 3.51.3+, 3.50.x starting at 3.50.7, or 3.44.x starting
at 3.44.6. Unsupported runtimes are rejected before the database is opened. Only one Core process may use the
database.

## Source commits and replay

Normal persistence takes the data-root maintenance lock shared and the individual source lock exclusively.
Offline maintenance takes the root lock exclusively, then source locks in the same order. A source carries
`storage_revision`; saving a stale loaded object must fail rather than overwrite a newer source snapshot.

Before replacing a source file, Core persists a small pending intent. It then atomically writes the source,
updates the index from the committed source, and clears only the matching intent. If SQL fails after the source
succeeds, the source and intent are kept. Replay always rereads the latest source and conditionally applies its
revision. An empty reference set also advances its owner's watermark, preventing an old event from resurrecting
references.

`SESSION_INDEX_ENABLED=false` stops SQL synchronization and replay. If this data root already has an index
identity, source saves still retain minimal invalidation intents, so reenabling cannot expose stale cached
ownership as complete.

## Startup hydration

`SessionManager.load_sessions` builds its in-memory session catalog from `df_session_index` instead of parsing
every file under `data/sessions`. The index is trusted for this purpose when the session projection's persisted
`coverage_state` is `scanned`; rows whose `source_state` is not `ready` are skipped. When the projection is
`unbuilt` or `building`, Core runs the resumable session backfill before any other writer starts. If the index is
disabled, unreachable or still incomplete, the catalog falls back to the directory scan and logs the reason;
startup never fails because of the index.

Deleting a session removes its file, its pending intent and its `df_session_index` row in that order under the
same locks as a save. `df_session_refs` rows are kept: they belong to Task/Cron owners.

## Maintenance commands

Run the commands from the Core root. Stop DeterminFlow before every command marked offline.

```sh
# Explicit setup of the enabled native checkpoint and session index capabilities.
python scripts/database_setup.py

# Read-only checks and bounded queries.
python -m src.session_index.cli verify
python -m src.session_index.cli status
python -m src.session_index.cli references SESSION_ID

# Offline operations.
python -m src.session_index.cli backfill --offline --source-kind session --limit 1000
python -m src.session_index.cli backfill --offline --source-kind task --limit 1000
python -m src.session_index.cli backfill --offline --source-kind cron --limit 1000
python -m src.session_index.cli repair --offline session sessions/SESSION_ID.json
python -m src.session_index.cli prune-missing --offline --dry-run --limit 10000
python -m src.session_index.cli prune-missing --offline --limit 10000

# Retry only a bounded batch of durable intents.
python -m src.session_index.cli replay --limit 100
```

Repeat a backfill command until `scan_complete` is true. `complete` is a separate trust result and remains false
while source errors or pending work exist. Use `--restart` for a fresh enumeration after new paths appear before
a saved cursor; `rebuild --offline` rederives existing projection state while keeping all authoritative stores.

`prune-missing --offline` deletes an index row only when its recorded source file no longer exists. Rows whose
file is present but unreadable, or whose path cannot be checked, are kept and reported by reason.
`df_session_refs` rows are never touched. `--dry-run` only counts. Repeat until `scan_complete` is true.

## Backup and recovery

Stop DeterminFlow and copy the whole data directory. A complete recovery point includes the database file with its
`-wal` and `-shm` files, the source JSON, the data-root identity file `.df-session-index-id`, and the pending
intents under `.session-index`. A copy of the database alone is not enough.
