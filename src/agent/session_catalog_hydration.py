"""启动时会话目录的来源决策：优先会话索引，退回目录扫描。

Controller（或单进程）在 lifespan 里调用本模块时，执行器、Cron、插件和持久化
管理器都还没启动，没有其他会话写入者，因此可以在此处内联运行现有的离线回填。
执行器进程只读索引，索引不可用时退回扫描。任何索引异常都不会让启动失败。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from src.agent.session_catalog import SessionCatalog
from src.session_index.models import SessionIndexError

logger = logging.getLogger(__name__)

BACKFILL_BATCH_LIMIT = 1000
REPLAY_LIMIT = 1000
REPLAY_ROUNDS = 10
MAX_RESTARTS = 1


def hydrate_session_catalog(
    catalog: SessionCatalog,
    *,
    sessions_dir: Path,
    allow_backfill: bool,
) -> dict[str, Any]:
    """Populate ``catalog`` from the index when its coverage is complete.

    ``allow_backfill`` is true only for the process that owns startup (no
    executor). The result always carries ``source`` (``index`` or ``scan``),
    the scan counters, ``reason`` for a fallback and the ``backfill`` summary.
    """
    data_dir = Path(sessions_dir).parent
    backfill: dict[str, Any] | None = None
    try:
        from src.session_index.store_pending import probe_pending
        from src.session_index.sync import _get_default_store, index_enabled, replay_pending

        if not index_enabled():
            return _legacy_scan(catalog, sessions_dir, "index_disabled", backfill)
        store = _get_default_store(data_dir)
        if store is None:
            return _legacy_scan(catalog, sessions_dir, "data_root_mismatch", backfill)
        store.verify()
        coverage = _coverage(store)
        if coverage != "scanned" and allow_backfill:
            backfill = run_inline_backfill(store, restart=coverage == "unbuilt")
            coverage = _coverage(store)
        elif allow_backfill:
            pending = probe_pending(data_dir.resolve())
            if ("session" in pending["source_kinds"]
                    and not (pending["has_more"] or pending["unknown"])):
                replay_pending(data_dir, store=store, limit=REPLAY_LIMIT)
        if coverage != "scanned":
            return _legacy_scan(catalog, sessions_dir, f"coverage_{coverage}", backfill)
        result = catalog.hydrate_from_index(store)
    except Exception as exc:
        # Driver errors may carry connection details; only index errors are quoted.
        reason = f"{type(exc).__name__}: {exc}" if isinstance(exc, SessionIndexError) else type(exc).__name__
        return _legacy_scan(catalog, sessions_dir, reason, backfill)
    from src.session_runtime.catalog import hydrate_delegate_metadata
    hydrate_delegate_metadata(catalog, sessions_dir)
    logger.info(
        "Session catalog hydrated from the session index: entries=%s skipped=%s errors=%s",
        result["scanned"], result["skipped"], result["errors"],
    )
    return {**result, "source": "index", "reason": "", "backfill": backfill}


def run_inline_backfill(
    store: Any,
    *,
    restart: bool,
    batch_limit: int = BACKFILL_BATCH_LIMIT,
    max_restarts: int = MAX_RESTARTS,
) -> dict[str, Any]:
    """Run the existing resumable session backfill until coverage is scanned.

    ``restart`` marks every cached row unknown first, so rows whose files were
    removed while the index was never complete cannot survive as healthy
    entries. An interrupted earlier run resumes from its committed cursor.
    """
    from src.session_index.maintenance import SessionIndexMaintenance
    from src.session_index.sync import replay_pending

    started = time.monotonic()
    summary: dict[str, Any] = {
        "batches": 0, "attempted": 0, "indexed": 0, "errors": 0,
        "restarts": 0, "replayed": 0, "outcome": "incomplete",
    }
    for _ in range(REPLAY_ROUNDS):
        replay = replay_pending(store.data_dir, store=store, limit=REPLAY_LIMIT)
        summary["replayed"] += replay["succeeded"]
        if not replay["has_more"]:
            break
    maintenance = SessionIndexMaintenance(store)
    while True:
        result = maintenance.backfill("session", limit=batch_limit, restart=restart)
        restart = False
        summary["batches"] += 1
        for key in ("attempted", "indexed", "errors"):
            summary[key] = result.get(key, summary[key])
        logger.info(
            "Session index startup backfill: batch=%s attempted=%s indexed=%s errors=%s elapsed=%.1fs",
            summary["batches"], summary["attempted"], summary["indexed"], summary["errors"],
            time.monotonic() - started,
        )
        if result.get("scan_error"):
            summary["outcome"] = "scan_error"
            break
        if result.get("restart_required"):
            if summary["restarts"] >= max_restarts:
                summary["outcome"] = "restart_exhausted"
                break
            summary["restarts"] += 1
            restart = True
            continue
        if result.get("scan_complete"):
            summary["outcome"] = "complete"
            break
        if result.get("processed", 0) == 0:
            summary["outcome"] = "no_progress"
            break
    summary["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return summary


def _coverage(store: Any) -> str:
    return str(store.projection_status("session", include_pending=False).get("coverage_state", "unbuilt"))


def _legacy_scan(
    catalog: SessionCatalog,
    sessions_dir: Path,
    reason: str,
    backfill: dict[str, Any] | None,
) -> dict[str, Any]:
    logger.warning(
        "Session catalog hydrated by directory scan: reason=%s "
        "(run `python -m src.session_index.cli backfill --offline --source-kind session` to enable the index)",
        reason,
    )
    result = catalog.scan(sessions_dir)
    return {**result, "skipped": 0, "source": "scan", "reason": reason, "backfill": backfill}
