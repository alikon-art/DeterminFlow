"""Calibration tables on real SQLite: samples, aggregation, retention, API.

Each test runs inside one transaction that is rolled back at the end.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.token_calibration.aggregator import aggregate, prune_expired_samples
from src.token_calibration.backfill import write_rows
from src.token_calibration.routes import router
from src.token_calibration.settings import CalibrationSettings
from src.token_calibration.store import (
    SOURCE_BACKFILL,
    SOURCE_SAMPLES,
    STATUS_ACTIVE,
    STATUS_INSUFFICIENT,
    STATUS_OUT_OF_RANGE,
    CalibrationSample,
    CalibrationStore,
    CoefficientRow,
    bind_store,
)

DAY_US = 86_400 * 1_000_000
NOW = 1_800_000_000 * 1_000_000


@dataclass
class _Settings:
    sqlite_path: Path


@pytest.fixture
def store(tmp_path):
    settings = _Settings(sqlite_path=tmp_path / "df.sqlite")
    connection = sqlite3.connect(settings.sqlite_path, isolation_level=None, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute("BEGIN")

    @contextmanager
    def shared(_settings):
        yield connection

    try:
        yield CalibrationStore(settings, connection_factory=shared)
    finally:
        connection.rollback()
        connection.close()


def _sample(call_id, model, ratio, *, days_ago=1, local=10_000):
    return CalibrationSample(
        call_id=call_id, model=model, local_tokens=local,
        provider_input_tokens=round(local * ratio), workflow_id="wf", node_id="n",
        created_at_us=NOW - days_ago * DAY_US,
    )


def test_samples_are_recorded_once_and_expire_after_retention(store):
    assert store.insert_sample(_sample("c1", "p:m", 0.8)) is True
    assert store.insert_sample(_sample("c1", "p:m", 0.9)) is False
    store.insert_sample(_sample("old", "p:m", 0.8, days_ago=31))

    assert store.sample_ratios_since(NOW - 14 * DAY_US) == {"p:m": [0.8]}
    assert prune_expired_samples(store, CalibrationSettings(), now=NOW) == 1
    assert store.count_samples() == 1


def test_aggregation_marks_active_insufficient_and_out_of_range(store):
    settings = CalibrationSettings()
    for index in range(60):
        store.insert_sample(_sample(f"q{index}", "qwen:max", 0.78 + index / 1000))
        store.insert_sample(_sample(f"x{index}", "odd:model", 2.0))
    for index in range(10):
        store.insert_sample(_sample(f"f{index}", "few:model", 0.9))
    for index in range(60):
        # Outside the 14-day window: ignored by aggregation.
        store.insert_sample(_sample(f"s{index}", "few:model", 0.5, days_ago=20))
    store.upsert_coefficient(CoefficientRow(
        "seeded:model", 0.82, 0.9, 70, 0, 1, 1, STATUS_ACTIVE, SOURCE_BACKFILL,
    ))

    aggregate(store, settings, now=NOW)
    rows = {row.model: row for row in store.list_coefficients()}

    qwen = rows["qwen:max"]
    assert qwen.status == STATUS_ACTIVE and qwen.sample_count == 60
    assert qwen.median_coefficient == pytest.approx(0.8095, abs=1e-3)
    assert qwen.p95_coefficient == pytest.approx(0.836, abs=1e-3)
    assert rows["odd:model"].status == STATUS_OUT_OF_RANGE
    assert (rows["few:model"].status, rows["few:model"].sample_count) == (STATUS_INSUFFICIENT, 10)
    # Too few live samples must not discard the backfilled starting point.
    assert rows["seeded:model"].source == SOURCE_BACKFILL
    assert rows["seeded:model"].status == STATUS_ACTIVE


def test_backfill_never_replaces_a_coefficient_learned_from_live_samples(store):
    live = CoefficientRow("a:m", 0.8, 0.85, 90, 0, 1, 1, STATUS_ACTIVE, SOURCE_SAMPLES)
    store.upsert_coefficient(live)
    written = write_rows(store, [
        CoefficientRow("a:m", 0.7, 0.75, 60, 0, 1, 2, STATUS_ACTIVE, SOURCE_BACKFILL),
        CoefficientRow("b:m", 0.7, 0.75, 60, 0, 1, 2, STATUS_ACTIVE, SOURCE_BACKFILL),
    ])
    assert [row.model for row in written] == ["b:m"]
    assert {row.model: row.source for row in store.list_coefficients()} == {
        "a:m": SOURCE_SAMPLES, "b:m": SOURCE_BACKFILL,
    }


def test_read_only_api_lists_coefficients(store):
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    assert client.get("/api/token-calibration/coefficients").status_code == 503
    store.upsert_coefficient(CoefficientRow("a:m", 0.8, 0.85, 90, 0, 1, 1, STATUS_ACTIVE, SOURCE_SAMPLES))
    bind_store(store)
    try:
        body = client.get("/api/token-calibration/coefficients").json()
    finally:
        bind_store(None)
    assert [(item["model"], item["status"], item["sample_count"]) for item in body["items"]] == [
        ("a:m", STATUS_ACTIVE, 90),
    ]
