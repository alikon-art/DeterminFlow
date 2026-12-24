"""Open one short-lived DB-API connection from resolved database settings.

SQLite creates its file on first read-write connection. A read-only connection
does not create a directory or a file, and no application tables are created.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from src.database.budget import budget_for
from src.database.settings import DatabaseSettings


SQLITE_SYNCHRONOUS_FULL = "PRAGMA synchronous=FULL"
SQLITE_SYNCHRONOUS_QUERY = "PRAGMA synchronous"
SQLITE_SYNCHRONOUS_FULL_VALUE = 2
_WAL_RESET_MESSAGE = (
    "当前 SQLite {version} 含有 WAL-reset 缺陷，不能打开数据库。"
    "请改用已修复的 SQLite：3.51.3 及以上，"
    "或 3.50 系列里不低于 3.50.7 的版本，"
    "或 3.44 系列里不低于 3.44.6 的版本。"
    "SQLite 随 Python 一起提供，要更换的是 Python。从源码运行时，"
    "用 uv 安装 Python 3.11.16（自带 SQLite 3.53.1），删掉旧的 .venv 后重建："
    "先运行 uv python install 3.11.16，"
    "再运行 uv venv --managed-python --python 3.11.16，"
    "最后运行 uv pip install -r requirements.lock。"
)


def _sqlite_version_tuple(version: str) -> tuple[int, int, int] | None:
    parts = version.strip().split(".")
    if len(parts) < 3:
        return None
    numbers: list[int] = []
    for part in parts[:3]:
        if not part.isdigit():
            return None
        numbers.append(int(part))
    return numbers[0], numbers[1], numbers[2]


def sqlite_wal_reset_fix_present(version: str) -> bool:
    """Return whether this SQLite runtime contains the WAL-reset fix.

    Fixed lines are 3.51.3 and newer, 3.50.7 and newer on the 3.50 line,
    and 3.44.6 and newer on the 3.44 line. Other releases are rejected.
    """

    parsed = _sqlite_version_tuple(version)
    if parsed is None:
        return False
    major, minor, patch = parsed
    if (major, minor, patch) >= (3, 51, 3):
        return True
    if (major, minor) == (3, 50) and patch >= 7:
        return True
    if (major, minor) == (3, 44) and patch >= 6:
        return True
    return False


def require_sqlite_wal_reset_fix(version: str | None = None) -> None:
    """Reject an unfixed SQLite runtime before any database file is opened.

    ``version`` injects a version string for tests. The default is the
    running ``sqlite3`` library.
    """

    runtime = sqlite3.sqlite_version if version is None else str(version)
    if sqlite_wal_reset_fix_present(runtime):
        return
    parsed = _sqlite_version_tuple(runtime)
    label = ".".join(str(part) for part in parsed) if parsed is not None else "无法识别的版本"
    raise ValueError(_WAL_RESET_MESSAGE.format(version=label))


def apply_sqlite_synchronous_full(connection: Any) -> None:
    """Set this connection to synchronous FULL and read the value back."""

    connection.execute(SQLITE_SYNCHRONOUS_FULL)
    row = connection.execute(SQLITE_SYNCHRONOUS_QUERY).fetchone()
    value = int(row[0]) if row is not None else -1
    if value != SQLITE_SYNCHRONOUS_FULL_VALUE:
        raise ValueError("SQLite synchronous 必须是 FULL")


@contextmanager
def connect_database(
    settings: DatabaseSettings,
    *,
    read_only: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Yield a connection whose rows are ``sqlite3.Row``.

    The connection takes the one shared synchronous slot until it closes.
    A successful exit commits. An exception rolls the transaction back.
    ``read_only=True`` does not create files, change SQLite WAL mode, or run DDL.
    """

    require_sqlite_wal_reset_fix()
    budget = budget_for(settings)
    budget.acquire()
    connection: Any = None
    try:
        connection = _open_sqlite(settings, read_only=read_only)
        try:
            yield connection
        except BaseException:
            _rollback(connection)
            raise
        else:
            connection.commit()
    finally:
        try:
            if connection is not None:
                connection.close()
        finally:
            budget.release_sync()


def _open_sqlite(settings: DatabaseSettings, *, read_only: bool) -> sqlite3.Connection:
    require_sqlite_wal_reset_fix()
    path = settings.sqlite_path
    if read_only:
        if not path.is_file():
            raise ValueError(
                "只读 SQLite 连接不会创建目录或数据库文件，"
                "目标必须是已经存在的数据库文件"
            )
        connection = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=settings.pool_timeout_seconds,
        )
    else:
        if path.exists() and not path.is_file():
            raise ValueError("数据库 SQLite 路径必须是一个文件路径")
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(path), timeout=settings.pool_timeout_seconds)
    try:
        _configure_sqlite(connection, settings, read_only=read_only)
    except Exception:
        connection.close()
        raise
    return connection


def _configure_sqlite(
    connection: sqlite3.Connection,
    settings: DatabaseSettings,
    *,
    read_only: bool,
) -> None:
    connection.row_factory = sqlite3.Row
    apply_sqlite_synchronous_full(connection)
    busy_ms = max(1, int(settings.pool_timeout_seconds * 1000))
    connection.execute(f"PRAGMA busy_timeout={busy_ms}")
    if read_only:
        connection.execute("PRAGMA query_only=ON")
        flag = connection.execute("PRAGMA query_only").fetchone()
        if flag is None or int(flag[0]) != 1:
            raise ValueError("SQLite 只读连接必须启用 query_only")
        return
    mode = connection.execute("PRAGMA journal_mode=WAL").fetchone()
    journal = str(mode[0]).lower() if mode else ""
    if journal != "wal":
        raise ValueError("SQLite journal_mode 必须是 wal")


def _rollback(connection: Any) -> None:
    try:
        connection.rollback()
    except Exception:
        return
