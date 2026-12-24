"""Native LangGraph checkpoint storage for one process.

Disabled mode does not import or connect a database. Opening the store calls
native ``setup()`` because the approved inline store is a single WAL file.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import src.config as config
from src.config import SessionCheckpointSettings
from src.database.budget import budget_for

logger = logging.getLogger(__name__)

_PUBLIC_MESSAGE = "会话检查点存储不可用"

_STORES: dict[asyncio.AbstractEventLoop, "_OpenStore"] = {}
_LOCKS: dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}


class CheckpointUnavailableError(RuntimeError):
    """Raised when an enabled checkpoint store cannot be used."""

    code = "checkpoint_unavailable"
    status_code = 503

    def __init__(
        self,
        message: str = _PUBLIC_MESSAGE,
        *,
        reason: str = "unavailable",
    ) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass
class _OpenStore:
    loop: asyncio.AbstractEventLoop
    fingerprint: tuple[object, ...]
    saver: Any
    closer: Callable[[], Awaitable[None]]


def _unavailable(reason: str) -> CheckpointUnavailableError:
    logger.warning("session checkpoint store unavailable (%s)", reason)
    return CheckpointUnavailableError(reason=reason)


def _settings() -> SessionCheckpointSettings:
    return config.SESSION_CHECKPOINT


def _discard_closed_loops() -> None:
    for loop in [item for item in _STORES if item.is_closed()]:
        _STORES.pop(loop, None)
        _LOCKS.pop(loop, None)


def _loop_lock(loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
    lock = _LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _LOCKS[loop] = lock
    return lock


async def close_checkpointer() -> None:
    """Close the checkpoint resources cached for the running event loop."""
    _discard_closed_loops()
    loop = asyncio.get_running_loop()
    lock = _LOCKS.get(loop)
    if lock is None:
        _STORES.pop(loop, None)
        return
    async with lock:
        store = _STORES.pop(loop, None)
    if store is not None:
        await store.closer()


async def get_checkpointer() -> Any | None:
    """Return the cached native saver, or None when checkpointing is disabled."""
    settings = _settings()
    if not settings.enabled:
        return None
    return await _open_cached(settings)


async def require_checkpoint_available() -> Any | None:
    """Read the store before a new run. Disabled returns None; failure raises 503."""
    settings = _settings()
    if not settings.enabled:
        return None
    saver = await _open_cached(settings)
    try:
        await _probe_readonly(saver)
    except CheckpointUnavailableError:
        await close_checkpointer()
        raise
    except Exception:
        await close_checkpointer()
        raise _unavailable("connection_failed") from None
    return saver


async def setup_configured_checkpoint() -> None:
    """Initialize native tables."""
    settings = _settings()
    if not settings.enabled:
        raise ValueError(
            "SESSION_CHECKPOINT_ENABLED 为 false，初始化命令不会连接数据库"
        )
    conn, _saver, closer = await _open_sqlite(settings)
    try:
        await _assert_sqlite_wal(conn)
    finally:
        await closer()


async def _open_cached(settings: SessionCheckpointSettings) -> Any:
    _discard_closed_loops()
    loop = asyncio.get_running_loop()
    fingerprint = settings.cache_key()
    async with _loop_lock(loop):
        current = _STORES.get(loop)
        if current is not None and current.fingerprint == fingerprint:
            return current.saver
        if current is not None:
            _STORES.pop(loop, None)
            await current.closer()
        store = await _open_store(settings, loop, fingerprint)
        _STORES[loop] = store
        return store.saver


async def _open_store(
    settings: SessionCheckpointSettings,
    loop: asyncio.AbstractEventLoop,
    fingerprint: tuple[object, ...],
) -> _OpenStore:
    if settings.executor_mode != "inline":
        raise ValueError(config.PROCESS_EXECUTOR_REJECTED)
    _conn, saver, closer = await _open_sqlite(settings)
    return _OpenStore(
        loop=loop,
        fingerprint=fingerprint,
        saver=saver,
        closer=closer,
    )


async def _open_sqlite(
    settings: SessionCheckpointSettings,
) -> tuple[Any, Any, Callable[[], Awaitable[None]]]:
    from src.database.connect import (
        SQLITE_SYNCHRONOUS_FULL,
        SQLITE_SYNCHRONOUS_FULL_VALUE,
        SQLITE_SYNCHRONOUS_QUERY,
        require_sqlite_wal_reset_fix,
    )

    require_sqlite_wal_reset_fix()
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    budget = budget_for(settings)
    try:
        await budget.acquire_async()
    except TimeoutError:
        raise _unavailable("connection_failed") from None
    path = settings.sqlite_path
    if path.exists() and not path.is_file():
        budget.release()
        raise _unavailable("not_a_file")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(path))
    except Exception:
        budget.release()
        raise _unavailable("connection_failed") from None
    try:
        await _assert_sqlite_synchronous_full(
            conn,
            SQLITE_SYNCHRONOUS_FULL,
            SQLITE_SYNCHRONOUS_QUERY,
            SQLITE_SYNCHRONOUS_FULL_VALUE,
        )
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
        await _assert_sqlite_wal(conn)
        await _assert_sqlite_synchronous_full(
            conn,
            SQLITE_SYNCHRONOUS_FULL,
            SQLITE_SYNCHRONOUS_QUERY,
            SQLITE_SYNCHRONOUS_FULL_VALUE,
        )
    except (CheckpointUnavailableError, ValueError):
        await conn.close()
        budget.release()
        raise
    except Exception:
        await conn.close()
        budget.release()
        raise _unavailable("connection_failed") from None

    async def closer() -> None:
        try:
            await conn.close()
        finally:
            budget.release()

    return conn, saver, closer


async def _assert_sqlite_wal(conn: Any) -> None:
    async with conn.execute("PRAGMA journal_mode") as cursor:
        row = await cursor.fetchone()
    mode = str(row[0]).lower() if row else ""
    if mode != "wal":
        raise _unavailable("journal_mode")


async def _assert_sqlite_synchronous_full(
    conn: Any,
    statement: str,
    query: str,
    expected: int,
) -> None:
    await conn.execute(statement)
    async with conn.execute(query) as cursor:
        row = await cursor.fetchone()
    value = int(row[0]) if row else -1
    if value != expected:
        raise ValueError("SQLite synchronous 必须是 FULL")


async def _probe_readonly(saver: Any) -> None:
    async with saver.conn.execute("SELECT 1") as cursor:
        row = await cursor.fetchone()
    if row is None or int(row[0]) != 1:
        raise _unavailable("connection_failed")
