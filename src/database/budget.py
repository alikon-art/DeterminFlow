"""Process connection ceiling for one resolved database.

Native checkpoint connections share ``pool_max_size`` slots and keep them
until they close. Every synchronous Core connection shares one extra slot, so
open native connections cannot block ``connect_database``. The per-process
total for the same SQLite path is ``pool_max_size + 1``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any


SYNCHRONOUS_CONNECTION_SLOTS = 1


def process_connection_maximum(pool_max_size: int) -> int:
    """Return the native pool ceiling plus the one shared synchronous slot."""

    native_max = int(pool_max_size)
    if native_max < 1:
        raise ValueError("数据库原生连接上限必须大于 0")
    return native_max + SYNCHRONOUS_CONNECTION_SLOTS


class ConnectionBudget:
    """Bound native connections and the single synchronous slot separately.

    ``acquire`` takes the synchronous slot and may block.
    ``acquire_async`` takes a native slot and does not block the event loop.
    The two kinds do not consume each other's slots.
    """

    def __init__(self, native_max: int, timeout_seconds: float) -> None:
        if native_max < 1:
            raise ValueError("数据库原生连接上限必须大于 0")
        if timeout_seconds <= 0:
            raise ValueError("数据库连接预算的超时必须大于 0")
        self.native_max = native_max
        self.sync_slots = SYNCHRONOUS_CONNECTION_SLOTS
        self.max_size = process_connection_maximum(native_max)
        self.timeout_seconds = timeout_seconds
        self._native_held = 0
        self._sync_held = 0
        self._condition = threading.Condition()
        self._async_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []

    @property
    def held(self) -> int:
        with self._condition:
            return self._native_held + self._sync_held

    @property
    def native_held(self) -> int:
        with self._condition:
            return self._native_held

    @property
    def sync_held(self) -> int:
        with self._condition:
            return self._sync_held

    def acquire(self) -> None:
        """Take the one synchronous slot shared by every sync Core caller."""

        deadline = time.monotonic() + self.timeout_seconds
        with self._condition:
            while self._sync_held >= self.sync_slots:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("database_connection_budget")
                self._condition.wait(remaining)
            self._sync_held += 1

    async def acquire_async(self) -> None:
        """Take one native slot. The ceiling stays ``native_max`` across pools."""

        loop = asyncio.get_running_loop()
        deadline = time.monotonic() + self.timeout_seconds
        future: asyncio.Future[None] | None = None
        try:
            while True:
                with self._condition:
                    if self._native_held < self.native_max:
                        self._native_held += 1
                        return
                    if future is None or future.done():
                        if future is not None:
                            _discard(self._async_waiters, future)
                        future = loop.create_future()
                        self._async_waiters.append((loop, future))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("database_connection_budget")
                try:
                    await asyncio.wait_for(asyncio.shield(future), remaining)
                except TimeoutError:
                    raise TimeoutError("database_connection_budget") from None
        finally:
            if future is not None:
                with self._condition:
                    _discard(self._async_waiters, future)

    def release(self) -> None:
        """Release one native slot. Synchronous callers use ``release_sync``."""

        futures: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]]
        with self._condition:
            if self._native_held <= 0:
                return
            self._native_held -= 1
            futures = [
                item for item in self._async_waiters if not item[1].done()
            ]
            self._condition.notify_all()
        for loop, future in futures:
            if not future.done():
                loop.call_soon_threadsafe(_resolve_future, future)

    def release_sync(self) -> None:
        """Release the shared synchronous slot."""

        with self._condition:
            if self._sync_held <= 0:
                return
            self._sync_held -= 1
            self._condition.notify_all()


def _discard(
    waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]],
    future: asyncio.Future[None],
) -> None:
    waiters[:] = [item for item in waiters if item[1] is not future]


def _resolve_future(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


_BUDGETS: dict[tuple[object, ...], ConnectionBudget] = {}
_BUDGET_GUARD = threading.Lock()


def budget_for(settings: Any) -> ConnectionBudget:
    """Return the shared budget for this SQLite path and pool ceiling.

    Native connections with the same path, pool max, and timeout share one
    native ceiling. Synchronous Core connections
    on that same identity share the extra slot. The total is
    ``process_connection_maximum(pool_max_size)``.
    """

    native_max = int(settings.pool_max_size)
    timeout = float(settings.pool_timeout_seconds)
    key = (str(settings.sqlite_path), native_max, timeout)
    with _BUDGET_GUARD:
        budget = _BUDGETS.get(key)
        if budget is None:
            budget = ConnectionBudget(native_max, timeout)
            _BUDGETS[key] = budget
        return budget
