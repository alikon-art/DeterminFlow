"""Inspect the session index or explicitly initialize/repair its SQL projections.

Run as ``python -m src.session_index.cli`` from the Core root (``/app`` in the
images, which ship ``src/`` but not the checkout's ``scripts/`` directory).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import SessionIndexError, SessionIndexStore
from .maintenance import SessionIndexMaintenance, SOURCE_KINDS


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(prog="python -m src.session_index.cli", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    result.add_argument("--data-dir", type=Path, help="durable source data root")
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="explicitly create the four additive index tables")
    commands.add_parser("status", help="read schema, root identity, counts and source errors")
    commands.add_parser("verify", help="read-only schema and data-root verification")
    query = commands.add_parser("query", help="read one indexed page")
    for name in ("resource-owner", "runtime-scope", "scope-hash", "session-type", "status", "task-id", "workflow-id", "parent-id", "node-id", "source-state", "lifecycle-profile", "cursor"):
        query.add_argument(f"--{name}")
    query.add_argument("--limit", type=int, default=100)
    get = commands.add_parser("get")
    get.add_argument("session_id")
    refs = commands.add_parser("references")
    refs.add_argument("session_id")
    for name in ("backfill", "rebuild"):
        command = commands.add_parser(name, help="bounded resumable offline source projection")
        command.add_argument("--offline", action="store_true", required=True,
                             help="operator confirms all source writers are stopped")
        command.add_argument("--source-kind", choices=SOURCE_KINDS, default="session")
        command.add_argument("--limit", type=int, default=100)
        command.add_argument("--restart", action="store_true", help="start a fresh bounded scan")
    prune = commands.add_parser("prune-missing",
                                help="delete unknown session rows whose source file no longer exists")
    prune.add_argument("--offline", action="store_true", required=True,
                       help="operator confirms all source writers are stopped")
    prune.add_argument("--limit", type=int, default=100, help="unknown rows examined per call")
    prune.add_argument("--dry-run", action="store_true", help="count missing sources without deleting")
    repair = commands.add_parser("repair", help="re-read and reproject one offline source")
    repair.add_argument("--offline", action="store_true", required=True)
    repair.add_argument("source_kind", choices=SOURCE_KINDS)
    repair.add_argument("source_path", type=Path)
    replay = commands.add_parser("replay", help="explicitly replay durable pending source intents")
    replay.add_argument("--limit", type=int, default=100)
    return result


def main(argv: list[str] | None = None, *, store: SessionIndexStore | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        if store is None:
            from src.config import DATA_DIR
            from src.database import get_database_settings, load_database_settings

            data_dir = arguments.data_dir.expanduser().resolve() if arguments.data_dir else DATA_DIR
            settings = load_database_settings(data_dir=data_dir) if arguments.data_dir else get_database_settings()
            store = SessionIndexStore(settings, data_dir)
        elif arguments.data_dir and arguments.data_dir.expanduser().resolve() != store.data_dir:
            raise ValueError("CLI data root differs from the supplied store")
        command = arguments.command
        if command == "init":
            output = store.initialize()
        elif command == "status":
            output = store.status()
        elif command == "verify":
            output = store.verify()
        elif command == "query":
            output = store.list_sessions(**{name: getattr(arguments, name) for name in (
                "resource_owner", "runtime_scope", "scope_hash", "session_type", "status", "task_id", "workflow_id", "cursor", "limit",
                "parent_id", "node_id", "source_state", "lifecycle_profile",
            )})
        elif command == "get":
            output = store.get_session(arguments.session_id)
        elif command == "references":
            output = store.get_references(arguments.session_id)
        elif command in {"backfill", "rebuild"}:
            output = getattr(SessionIndexMaintenance(store), command)(
                arguments.source_kind, limit=arguments.limit, restart=arguments.restart,
            )
        elif command == "prune-missing":
            output = SessionIndexMaintenance(store).prune_missing(limit=arguments.limit, dry_run=arguments.dry_run)
        elif command == "repair":
            source = arguments.source_path
            if not source.is_absolute():
                source = store.data_dir / source
            output = SessionIndexMaintenance(store).repair_source(arguments.source_kind, source)
        else:
            from .sync import replay_pending

            output = replay_pending(store.data_dir, store=store, limit=arguments.limit)
        print(json.dumps(output, ensure_ascii=False, sort_keys=True))
        return 0
    except (SessionIndexError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except Exception as error:
        # Driver messages can contain connection credentials or source content.
        print(f"session index operation failed ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
