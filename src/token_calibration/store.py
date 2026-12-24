"""Sample and coefficient tables on the shared Core database.

Creating the tables is idempotent and runs once per store before the first
read or write.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

SAMPLES_TABLE = "df_token_calibration_samples"
COEFFICIENTS_TABLE = "df_token_calibration_coefficients"

STATUS_ACTIVE = "active"
STATUS_INSUFFICIENT = "insufficient_samples"
STATUS_OUT_OF_RANGE = "out_of_range"
STATUSES = (STATUS_ACTIVE, STATUS_INSUFFICIENT, STATUS_OUT_OF_RANGE)

SOURCE_SAMPLES = "samples"
SOURCE_BACKFILL = "backfill"



def now_us() -> int:
    return time.time_ns() // 1000


@dataclass(frozen=True)
class CalibrationSample:
    call_id: str
    model: str
    local_tokens: int
    provider_input_tokens: int
    workflow_id: str = ""
    node_id: str = ""
    created_at_us: int = 0


@dataclass(frozen=True)
class CoefficientRow:
    model: str
    median_coefficient: float | None
    p95_coefficient: float | None
    sample_count: int
    window_start_us: int
    window_end_us: int
    computed_at_us: int
    status: str
    source: str = SOURCE_SAMPLES

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "median_coefficient": self.median_coefficient,
            "p95_coefficient": self.p95_coefficient,
            "sample_count": self.sample_count,
            "window_start_us": self.window_start_us,
            "window_end_us": self.window_end_us,
            "computed_at_us": self.computed_at_us,
            "status": self.status,
            "source": self.source,
        }


def _default_connection(settings, *, read_only: bool = False):
    from src.database import connect_database

    return connect_database(settings, read_only=read_only)


class CalibrationStore:
    """Short-lived connection per operation; safe to call from worker threads.

    ``connection_factory(settings)`` is a narrow DB-API context-manager seam
    for tests, the same shape the session index uses.
    """

    def __init__(self, settings: Any, *, connection_factory=None) -> None:
        self.settings = settings
        self._connect = connection_factory
        self._ready = False
        self._ready_lock = threading.Lock()

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        if self._connect is None:
            context = _default_connection(self.settings)
        else:
            context = self._connect(self.settings)
        with context as connection:
            yield connection

    # -- schema ----------------------------------------------------------

    def ensure_schema(self) -> None:
        if self._ready:
            return
        with self._ready_lock:
            if self._ready:
                return
            with self._connection() as connection:
                self._create_tables(connection)
            self._ready = True

    def _create_tables(self, connection: Any) -> None:
        connection.execute(f"""CREATE TABLE IF NOT EXISTS {SAMPLES_TABLE} (
            call_id TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            local_tokens BIGINT NOT NULL,
            provider_input_tokens BIGINT NOT NULL,
            workflow_id TEXT NOT NULL DEFAULT '',
            node_id TEXT NOT NULL DEFAULT '',
            created_at_us BIGINT NOT NULL
        )""")
        connection.execute(
            f"CREATE INDEX IF NOT EXISTS {SAMPLES_TABLE}_created ON {SAMPLES_TABLE} (created_at_us)"
        )
        connection.execute(
            f"CREATE INDEX IF NOT EXISTS {SAMPLES_TABLE}_model ON {SAMPLES_TABLE} (model, created_at_us)"
        )
        connection.execute(f"""CREATE TABLE IF NOT EXISTS {COEFFICIENTS_TABLE} (
            model TEXT PRIMARY KEY,
            median_coefficient REAL,
            p95_coefficient REAL,
            sample_count INTEGER NOT NULL,
            window_start_us BIGINT NOT NULL,
            window_end_us BIGINT NOT NULL,
            computed_at_us BIGINT NOT NULL,
            status TEXT NOT NULL,
            source TEXT NOT NULL
        )""")

    # -- samples ---------------------------------------------------------

    def insert_sample(self, sample: CalibrationSample) -> bool:
        """Insert once per call ID. Returns False when the call was already recorded."""
        self.ensure_schema()
        with self._connection() as connection:
            cursor = connection.execute(
                f"INSERT INTO {SAMPLES_TABLE} (call_id, model, local_tokens, "
                "provider_input_tokens, workflow_id, node_id, created_at_us) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (call_id) DO NOTHING",
                (
                    sample.call_id,
                    sample.model,
                    int(sample.local_tokens),
                    int(sample.provider_input_tokens),
                    sample.workflow_id or "",
                    sample.node_id or "",
                    int(sample.created_at_us or now_us()),
                ),
            )
            return getattr(cursor, "rowcount", 1) != 0

    def sample_ratios_since(self, since_us: int) -> dict[str, list[float]]:
        """Provider input / local count for every sample at or after ``since_us``."""
        self.ensure_schema()
        ratios: dict[str, list[float]] = defaultdict(list)
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT model, local_tokens, provider_input_tokens FROM {SAMPLES_TABLE} "
                "WHERE created_at_us >= ? AND local_tokens > 0",
                (int(since_us),),
            ).fetchall()
        for row in rows:
            ratios[str(row["model"])].append(
                int(row["provider_input_tokens"]) / int(row["local_tokens"])
            )
        return dict(ratios)

    def count_samples(self) -> int:
        self.ensure_schema()
        with self._connection() as connection:
            row = connection.execute(
                f"SELECT COUNT(*) AS n FROM {SAMPLES_TABLE}"
            ).fetchone()
        return int(row["n"])

    def prune_samples(self, before_us: int) -> int:
        self.ensure_schema()
        with self._connection() as connection:
            cursor = connection.execute(
                f"DELETE FROM {SAMPLES_TABLE} WHERE created_at_us < ?",
                (int(before_us),),
            )
            return max(0, int(getattr(cursor, "rowcount", 0) or 0))

    # -- coefficients ----------------------------------------------------

    def upsert_coefficient(self, row: CoefficientRow) -> None:
        if row.status not in STATUSES:
            raise ValueError("unknown coefficient status")
        self.ensure_schema()
        with self._connection() as connection:
            connection.execute(
                f"INSERT INTO {COEFFICIENTS_TABLE} (model, median_coefficient, "
                "p95_coefficient, sample_count, window_start_us, window_end_us, computed_at_us, "
                "status, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (model) DO UPDATE SET "
                "median_coefficient = excluded.median_coefficient, "
                "p95_coefficient = excluded.p95_coefficient, "
                "sample_count = excluded.sample_count, "
                "window_start_us = excluded.window_start_us, "
                "window_end_us = excluded.window_end_us, "
                "computed_at_us = excluded.computed_at_us, "
                "status = excluded.status, source = excluded.source",
                (
                    row.model,
                    row.median_coefficient,
                    row.p95_coefficient,
                    int(row.sample_count),
                    int(row.window_start_us),
                    int(row.window_end_us),
                    int(row.computed_at_us),
                    row.status,
                    row.source,
                ),
            )

    def list_coefficients(self) -> list[CoefficientRow]:
        self.ensure_schema()
        with self._connection() as connection:
            rows = connection.execute(
                f"SELECT model, median_coefficient, p95_coefficient, sample_count, window_start_us, "
                f"window_end_us, computed_at_us, status, source FROM {COEFFICIENTS_TABLE} "
                "ORDER BY model"
            ).fetchall()
        return [
            CoefficientRow(
                model=str(row["model"]),
                median_coefficient=(
                    None if row["median_coefficient"] is None else float(row["median_coefficient"])
                ),
                p95_coefficient=None if row["p95_coefficient"] is None else float(row["p95_coefficient"]),
                sample_count=int(row["sample_count"]),
                window_start_us=int(row["window_start_us"]),
                window_end_us=int(row["window_end_us"]),
                computed_at_us=int(row["computed_at_us"]),
                status=str(row["status"]),
                source=str(row["source"]),
            )
            for row in rows
        ]


# -- process binding ------------------------------------------------------

_store: CalibrationStore | None = None
_store_lock = threading.Lock()


def bind_store(store: CalibrationStore | None) -> None:
    """Enable (or disable with None) calibration storage for this process."""
    global _store
    with _store_lock:
        _store = store


def active_store() -> CalibrationStore | None:
    return _store
