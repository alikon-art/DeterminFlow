"""Connection budget, SQLite runtime policy, and read-only connections."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

import src.config as config
from src.agent.checkpoint_storage import (
    get_checkpointer,
)
from src.config import load_session_checkpoint_settings
from src.database import connect_database, load_database_settings
from src.database.budget import ConnectionBudget, budget_for, process_connection_maximum
from src.database.connect import require_sqlite_wal_reset_fix



def test_sync_slot_does_not_consume_the_native_ceiling() -> None:
    budget = ConnectionBudget(1, 0.05)

    assert budget.max_size == process_connection_maximum(1) == 2
    assert budget.sync_slots == 1

    async def scenario() -> None:
        await budget.acquire_async()
        budget.acquire()
        assert budget.native_held == 1
        assert budget.sync_held == 1
        assert budget.held == budget.max_size
        with pytest.raises(TimeoutError, match="database_connection_budget"):
            budget.acquire()
        with pytest.raises(TimeoutError, match="database_connection_budget"):
            await budget.acquire_async()
        assert budget.native_held == 1
        assert budget.sync_held == 1
        budget.release_sync()
        budget.release()
        assert budget.held == 0

    asyncio.run(scenario())


_FIXED_SQLITE = ("3.51.3", "3.52.0", "3.50.7", "3.50.8", "3.44.6", "3.44.7")
_UNFIXED_SQLITE = (
    "3.51.2",
    "3.50.6",
    "3.49.1",
    "3.45.0",
    "3.44.5",
    "nope",
)


@pytest.mark.parametrize("version", _FIXED_SQLITE)
def test_sqlite_wal_reset_policy_accepts_fixed_versions(version: str) -> None:
    require_sqlite_wal_reset_fix(version)


@pytest.mark.parametrize("version", _UNFIXED_SQLITE)
def test_sqlite_wal_reset_policy_rejects_unfixed_versions(version: str) -> None:
    with pytest.raises(ValueError, match="WAL-reset") as caught:
        require_sqlite_wal_reset_fix(version)

    text = str(caught.value)
    assert "3.51.3" in text
    assert "3.50.7" in text
    assert "3.44.6" in text
    assert "uv python install 3.11.16" in text
    assert "/" not in text
    if version == "nope":
        assert version not in text
    else:
        assert version in text


def test_sync_sqlite_rejects_unfixed_runtime_before_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.50.4")
    settings = load_database_settings(
        {"DF_DATABASE_SQLITE_PATH": str(tmp_path / "absent" / "app.sqlite")},
        data_dir=tmp_path,
    )

    with pytest.raises(ValueError, match="3.50.4") as caught:
        with connect_database(settings):
            raise AssertionError("unfixed sqlite opened a file")

    assert "WAL-reset" in str(caught.value)
    assert not (tmp_path / "absent").exists()
    assert budget_for(settings).sync_held == 0


def test_native_sqlite_rejects_unfixed_runtime_before_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sqlite3, "sqlite_version", "3.44.5")
    path = tmp_path / "newdir" / "native.sqlite"
    environ = {
        "SESSION_CHECKPOINT_ENABLED": "true",
        "SESSION_CHECKPOINT_BACKEND": "sqlite",
        "DF_DATABASE_SQLITE_PATH": str(path),
        "DF_DATABASE_POOL_MAX_SIZE": "1",
        "DF_DATABASE_POOL_TIMEOUT_SECONDS": "0.2",
    }
    database = load_database_settings(environ, data_dir=tmp_path)
    checkpoint = load_session_checkpoint_settings(
        environ,
        data_dir=tmp_path,
        executor_mode="inline",
    )
    monkeypatch.setattr(config, "SESSION_CHECKPOINT", checkpoint)

    async def scenario() -> None:
        with pytest.raises(ValueError, match="WAL-reset") as caught:
            await get_checkpointer()
        text = str(caught.value)
        assert "3.44.6" in text
        assert str(path) not in text

    asyncio.run(scenario())
    assert not path.exists()
    assert not path.parent.exists()
    assert budget_for(database).held == 0


def test_sqlite_read_only_does_not_create_files_or_change_journal(tmp_path: Path) -> None:
    missing = tmp_path / "missing" / "none.sqlite"
    settings = load_database_settings(
        {"DF_DATABASE_SQLITE_PATH": str(missing)},
        data_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="不会创建"):
        with connect_database(settings, read_only=True):
            raise AssertionError("read-only connection created a file")
    assert not missing.parent.exists()
    assert budget_for(settings).sync_held == 0

    delete_mode = tmp_path / "delete.sqlite"
    raw = sqlite3.connect(delete_mode)
    raw.execute("PRAGMA journal_mode=DELETE")
    raw.execute("CREATE TABLE sample (id INTEGER)")
    raw.execute("INSERT INTO sample (id) VALUES (4)")
    raw.commit()
    raw.close()
    before = sorted(path.name for path in tmp_path.iterdir())
    readable = load_database_settings(
        {"DF_DATABASE_SQLITE_PATH": str(delete_mode)},
        data_dir=tmp_path,
    )
    with connect_database(readable, read_only=True) as connection:
        mode = connection.execute("PRAGMA journal_mode").fetchone()
        synchronous = connection.execute("PRAGMA synchronous").fetchone()
        query_only = connection.execute("PRAGMA query_only").fetchone()
        assert mode is not None and str(mode[0]).lower() == "delete"
        assert synchronous is not None and int(synchronous[0]) == 2
        assert query_only is not None and int(query_only[0]) == 1
        row = connection.execute("SELECT id FROM sample").fetchone()
        assert row is not None and row["id"] == 4
        with pytest.raises(sqlite3.OperationalError):
            connection.execute("CREATE TABLE blocked (id INTEGER)")
    assert sorted(path.name for path in tmp_path.iterdir()) == before
    assert not Path(str(delete_mode) + "-wal").exists()
    assert budget_for(readable).sync_held == 0
    with connect_database(readable) as connection:
        mode = connection.execute("PRAGMA journal_mode").fetchone()
        assert mode is not None and str(mode[0]).lower() == "wal"
        row = connection.execute("SELECT id FROM sample").fetchone()
        assert row is not None and row["id"] == 4


def test_sync_slot_is_released_when_open_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = load_database_settings(
        {
            "DF_DATABASE_SQLITE_PATH": "slot.sqlite",
            "DF_DATABASE_POOL_TIMEOUT_SECONDS": "0.2",
        },
        data_dir=tmp_path,
    )

    def broken_open(*args: object, **kwargs: object) -> sqlite3.Connection:
        raise sqlite3.OperationalError("open failed")

    monkeypatch.setattr(sqlite3, "connect", broken_open)
    with pytest.raises(sqlite3.OperationalError, match="open failed"):
        with connect_database(settings):
            raise AssertionError("broken open yielded a connection")
    assert budget_for(settings).sync_held == 0
    assert not settings.sqlite_path.exists()
