"""Unified database settings and short connections."""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest

import src.config as config
from src.agent.checkpoint_storage import (
    CheckpointUnavailableError,
    _open_sqlite,
    close_checkpointer,
    get_checkpointer,
)
from src.config import load_session_checkpoint_settings
from src.database import (
    DatabaseSettings,
    connect_database,
    get_database_settings,
    load_database_settings,
    session_index_enabled,
)
from src.database.budget import (
    budget_for,
    process_connection_maximum,
)
from src.database.connect import sqlite_wal_reset_fix_present

SECRET = "database-settings-secret"
CANARY = f"postgresql://index_user:{SECRET}@127.0.0.1:1/df_index"


def test_new_install_uses_df_sqlite_without_creating_it(tmp_path: Path) -> None:
    settings = load_database_settings({}, data_dir=tmp_path)

    assert settings.sqlite_path == (tmp_path / "df.sqlite").resolve()
    assert settings.pool_max_size == 4
    assert settings.pool_timeout_seconds == 5.0
    assert session_index_enabled({}) is True
    assert not settings.sqlite_path.exists()
    assert not (tmp_path / "checkpoints.sqlite").exists()


def test_existing_checkpoint_file_is_adopted_in_place(tmp_path: Path) -> None:
    legacy = tmp_path / "checkpoints.sqlite"
    payload = b"legacy-bytes-not-moved"
    legacy.write_bytes(payload)

    settings = load_database_settings({}, data_dir=tmp_path)

    assert settings.sqlite_path == legacy.resolve()
    assert legacy.read_bytes() == payload
    assert not (tmp_path / "df.sqlite").exists()


def test_existing_df_sqlite_without_legacy_file_stays_the_new_path(tmp_path: Path) -> None:
    target = tmp_path / "df.sqlite"
    target.write_bytes(b"new")

    settings = load_database_settings({}, data_dir=tmp_path)

    assert settings.sqlite_path == target.resolve()
    assert target.read_bytes() == b"new"


def test_both_default_sqlite_files_without_explicit_path_are_rejected(tmp_path: Path) -> None:
    new_file = tmp_path / "df.sqlite"
    legacy = tmp_path / "checkpoints.sqlite"
    new_file.write_bytes(b"new")
    legacy.write_bytes(b"old")

    with pytest.raises(ValueError, match="df.sqlite") as caught:
        load_database_settings({}, data_dir=tmp_path)

    text = str(caught.value)
    assert "checkpoints.sqlite" in text
    assert "DF_DATABASE_SQLITE_PATH" in text
    assert new_file.read_bytes() == b"new"
    assert legacy.read_bytes() == b"old"


def test_explicit_path_still_resolves_when_both_default_files_exist(tmp_path: Path) -> None:
    (tmp_path / "df.sqlite").write_bytes(b"new")
    (tmp_path / "checkpoints.sqlite").write_bytes(b"old")

    chosen = load_database_settings(
        {"DF_DATABASE_SQLITE_PATH": "chosen.sqlite"},
        data_dir=tmp_path,
    )
    legacy = load_database_settings(
        {"SESSION_CHECKPOINT_SQLITE_PATH": str(tmp_path / "checkpoints.sqlite")},
        data_dir=tmp_path,
    )

    assert chosen.sqlite_path == (tmp_path / "chosen.sqlite").resolve()
    assert not chosen.sqlite_path.exists()
    assert legacy.sqlite_path == (tmp_path / "checkpoints.sqlite").resolve()


def test_explicit_legacy_path_is_kept_when_the_file_is_absent(tmp_path: Path) -> None:
    settings = load_database_settings(
        {"SESSION_CHECKPOINT_SQLITE_PATH": "checkpoints.sqlite"},
        data_dir=tmp_path,
    )

    assert settings.sqlite_path == (tmp_path / "checkpoints.sqlite").resolve()
    assert not settings.sqlite_path.exists()
    assert not (tmp_path / "df.sqlite").exists()


def test_explicit_unified_path_wins_over_an_existing_default_file(tmp_path: Path) -> None:
    legacy = tmp_path / "checkpoints.sqlite"
    legacy.write_bytes(b"keep")

    settings = load_database_settings(
        {"DF_DATABASE_SQLITE_PATH": "custom.sqlite"},
        data_dir=tmp_path,
    )

    assert settings.sqlite_path == (tmp_path / "custom.sqlite").resolve()
    assert not settings.sqlite_path.exists()
    assert legacy.read_bytes() == b"keep"


def test_equivalent_sqlite_paths_are_one_location(tmp_path: Path) -> None:
    target = tmp_path / "same.sqlite"
    settings = load_database_settings(
        {
            "DF_DATABASE_SQLITE_PATH": "same.sqlite",
            "SESSION_CHECKPOINT_SQLITE_PATH": str(target),
        },
        data_dir=tmp_path,
    )

    assert settings.sqlite_path == target.resolve()


# Path, pool size and timeout conflicts each check a different legacy alias.
# In-memory SQLite, size bounds/type and timeout bounds/type cover independent
# validators.
@pytest.mark.parametrize(
    ("updates", "match"),
    [
        (
            {
                "DF_DATABASE_SQLITE_PATH": "a.sqlite",
                "SESSION_CHECKPOINT_SQLITE_PATH": "b.sqlite",
            },
            "配置冲突",
        ),
        (
            {
                "DF_DATABASE_POOL_MAX_SIZE": "4",
                "SESSION_CHECKPOINT_POOL_MAX_SIZE": "8",
            },
            "配置冲突",
        ),
        (
            {
                "DF_DATABASE_POOL_TIMEOUT_SECONDS": "2",
                "SESSION_CHECKPOINT_POOL_TIMEOUT_SECONDS": "5",
            },
            "配置冲突",
        ),
        ({"DF_DATABASE_SQLITE_PATH": ":memory:"}, "文件路径"),
        ({"DF_DATABASE_POOL_MAX_SIZE": "0"}, "大于 0"),
        ({"DF_DATABASE_POOL_MAX_SIZE": "four"}, "必须是整数"),
        ({"DF_DATABASE_POOL_TIMEOUT_SECONDS": "0"}, "大于 0"),
        ({"DF_DATABASE_POOL_TIMEOUT_SECONDS": "abc"}, "必须是数字"),
    ],
)
def test_explicit_conflicts_and_invalid_values_reject(
    tmp_path: Path,
    updates: dict[str, str],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        load_database_settings(updates, data_dir=tmp_path)


# A PostgreSQL backend or connection string must stop startup. Neither the
# value nor the file it names may appear in the message.
@pytest.mark.parametrize("updates", [
    {"DF_DATABASE_BACKEND": "postgres"},
    {"DF_DATABASE_BACKEND": "mysql"},
    {"SESSION_CHECKPOINT_BACKEND": "postgres"},
    {"DF_DATABASE_BACKEND": "sqlite", "SESSION_CHECKPOINT_BACKEND": "postgres"},
    {"DF_DATABASE_POSTGRES_DSN": CANARY},
    {"SESSION_CHECKPOINT_POSTGRES_DSN": CANARY},
    {"DF_DATABASE_POSTGRES_DSN_FILE": f"/run/secrets/{SECRET}"},
    {"SESSION_CHECKPOINT_POSTGRES_DSN_FILE": f"/run/secrets/{SECRET}"},
    {"DF_DATABASE_BACKEND": "sqlite", "DF_DATABASE_POSTGRES_DSN": CANARY},
])
def test_postgres_configuration_is_rejected_without_echoing_it(
    tmp_path: Path,
    updates: dict[str, str],
) -> None:
    for environ, defaults in ((updates, None), ({}, updates)):
        with pytest.raises(ValueError, match="社区版只支持 SQLite") as caught:
            load_database_settings(environ, data_dir=tmp_path, settings_defaults=defaults)
        assert SECRET not in str(caught.value)
        assert "postgresql://" not in str(caught.value)


def test_sqlite_backend_and_empty_postgres_values_are_accepted(tmp_path: Path) -> None:
    settings = load_database_settings(
        {
            "DF_DATABASE_BACKEND": "SQLite",
            "SESSION_CHECKPOINT_BACKEND": "",
            "DF_DATABASE_POSTGRES_DSN": "",
            "SESSION_CHECKPOINT_POSTGRES_DSN_FILE": " ",
        },
        data_dir=tmp_path,
    )
    assert settings.sqlite_path == (tmp_path / "df.sqlite").resolve()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("false", False), ("0", False), ("no", False), ("off", False)],
)
def test_session_index_flag_defaults_enabled(raw: str, expected: bool) -> None:
    assert session_index_enabled({}) is True
    assert session_index_enabled({"SESSION_INDEX_ENABLED": raw}) is expected


def test_process_settings_are_the_loaded_snapshot() -> None:
    loaded = get_database_settings()

    assert loaded is config.DATABASE
    assert isinstance(loaded, DatabaseSettings)
    assert loaded == load_database_settings()


def test_sqlite_connection_is_lazy_wal_and_transactional(tmp_path: Path) -> None:
    settings = load_database_settings(
        {"DF_DATABASE_SQLITE_PATH": "app.sqlite"},
        data_dir=tmp_path,
    )
    assert not settings.sqlite_path.exists()

    with connect_database(settings) as connection:
        assert connection.row_factory is sqlite3.Row
        names = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
        assert names == []
        connection.execute("CREATE TABLE sample (id INTEGER)")
        connection.execute("INSERT INTO sample (id) VALUES (1)")
    assert settings.sqlite_path.is_file()
    assert budget_for(settings).held == 0

    with connect_database(settings) as connection:
        row = connection.execute("SELECT id FROM sample").fetchone()
        assert row is not None
        assert row["id"] == 1
        mode = connection.execute("PRAGMA journal_mode").fetchone()
        assert mode is not None
        assert str(mode[0]).lower() == "wal"
        synchronous = connection.execute("PRAGMA synchronous").fetchone()
        assert synchronous is not None
        assert int(synchronous[0]) == 2
    assert budget_for(settings).held == 0
    assert sqlite_wal_reset_fix_present(sqlite3.sqlite_version)


def test_sqlite_exception_rolls_back_and_releases_the_budget(tmp_path: Path) -> None:
    settings = load_database_settings(
        {"DF_DATABASE_SQLITE_PATH": "rollback.sqlite", "DF_DATABASE_POOL_MAX_SIZE": "2"},
        data_dir=tmp_path,
    )
    with connect_database(settings) as connection:
        connection.execute("CREATE TABLE sample (id INTEGER)")
    with pytest.raises(RuntimeError, match="fail"):
        with connect_database(settings) as connection:
            connection.execute("INSERT INTO sample (id) VALUES (7)")
            raise RuntimeError("fail")
    with connect_database(settings) as connection:
        count = connection.execute("SELECT count(*) AS n FROM sample").fetchone()
        assert count is not None
        assert count["n"] == 0
    assert budget_for(settings).held == 0


def test_idle_native_sqlite_saver_leaves_the_sync_slot_free(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "shared.sqlite"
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
    budget = budget_for(database)
    assert budget_for(checkpoint) is budget
    assert budget.max_size == process_connection_maximum(1) == 2
    assert budget.sync_slots == 1

    async def scenario() -> None:
        try:
            saver = await get_checkpointer()
            assert saver is not None
            async with saver.conn.execute("PRAGMA synchronous") as cursor:
                synchronous = await cursor.fetchone()
            assert synchronous is not None
            assert int(synchronous[0]) == 2
            assert budget.native_held == 1
            assert budget.sync_held == 0
            with connect_database(database) as connection:
                assert budget.sync_held == 1
                assert budget.native_held == 1
                connection.execute("CREATE TABLE sample (id INTEGER)")
                with pytest.raises(TimeoutError, match="database_connection_budget"):
                    with connect_database(database):
                        raise AssertionError("second sync connection took another slot")
                assert budget.native_held == 1
            assert budget.sync_held == 0
            assert budget.native_held == 1
            with pytest.raises(RuntimeError, match="fail"):
                with connect_database(database) as connection:
                    connection.execute("INSERT INTO sample (id) VALUES (1)")
                    raise RuntimeError("fail")
            assert budget.sync_held == 0
            assert budget.native_held == 1
            with pytest.raises(CheckpointUnavailableError) as blocked:
                await _open_sqlite(checkpoint)
            assert blocked.value.reason == "connection_failed"
            assert budget.native_held == 1
            assert budget.sync_held == 0
        finally:
            await close_checkpointer()

    asyncio.run(scenario())
    assert budget.held == 0
    with connect_database(database) as connection:
        count = connection.execute("SELECT count(*) AS n FROM sample").fetchone()
        names = {
            str(row["name"])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert count is not None
    assert count["n"] == 0
    assert "checkpoints" in names
    assert budget.held == 0
