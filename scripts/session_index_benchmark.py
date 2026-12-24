#!/usr/bin/env python3
"""Explicit local synthetic index benchmark; all generated data is disposable."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def benchmark(count: int) -> dict:
    from src.database import DatabaseSettings
    from src.session_index.maintenance import SessionIndexMaintenance
    from src.session_index.store import SessionIndexStore

    with tempfile.TemporaryDirectory(prefix="df-index-benchmark-") as temp:
        root = Path(temp)
        sessions = root / "sessions"
        sessions.mkdir()
        epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
        for number in range(count):
            sid = f"bench-{number:08d}"
            stamp = (epoch + timedelta(seconds=number // 5)).isoformat()
            data = {
                "session_id": sid, "session_type": "sub", "status": "completed",
                "runtime_scope": "interactive", "lifecycle_profile": "task",
                "resource_owner": f"bench-owner-{number % 10}", "scope_hash": "bench-scope",
                "created_at": stamp, "updated_at": stamp, "storage_revision": 1,
                "task_description": "Synthetic index benchmark",
                "record": [{"type": "user", "content": "Synthetic input"},
                           {"type": "assistant", "content": "Synthetic output. " * 32}],
            }
            (sessions / f"{sid}.json").write_text(json.dumps(data), encoding="utf-8")
        settings = DatabaseSettings(sqlite_path=root / "df.sqlite", pool_max_size=4, pool_timeout_seconds=5)
        store = SessionIndexStore(settings, root)
        store.initialize()
        maintenance = SessionIndexMaintenance(store)
        started = time.perf_counter()
        result = maintenance.backfill(limit=1000, restart=True)
        while not result["scan_complete"]:
            result = maintenance.backfill(limit=1000)
        build_seconds = time.perf_counter() - started
        status = store.status()
        if not result["complete"] or status["sessions"] != count or status["source_errors"]:
            raise RuntimeError("benchmark backfill was incomplete")
        latencies: list[float] = []
        cursor = None
        for _ in range(100):
            started = time.perf_counter()
            page = store.list_sessions(resource_owner="bench-owner-0", scope_hash="bench-scope",
                                       limit=50, cursor=cursor)
            latencies.append((time.perf_counter() - started) * 1000)
            if any(row["resource_owner"] != "bench-owner-0" for row in page["items"]):
                raise RuntimeError("benchmark owner filter failed")
            cursor = page["next_cursor"]
        size = sum(p.stat().st_size for p in root.glob("df.sqlite*"))
        return {"sessions": count, "backfill_seconds": round(build_seconds, 3),
                "query_samples": len(latencies), "query_p50_ms": round(statistics.median(latencies), 3),
                "query_p95_ms": round(sorted(latencies)[94], 3), "database_bytes": int(size),
                "source_errors": status["source_errors"], "synthetic": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    counts = args.count or [50_000, 100_000]
    if any(count < 1 or count > 100_000 for count in counts):
        parser.error("count must be between 1 and 100000")
    results = []
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    for count in counts:
        results.append(benchmark(count))
        if args.output:
            args.output.write_text(json.dumps({"complete": False, "results": results}, indent=2) + "\n")
        sys.stderr.write(f"completed synthetic sessions={count}\n")
    output = json.dumps({"complete": True, "results": results}, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
