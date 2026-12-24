"""Process wiring: bind storage, preload coefficients, run the periodic job."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from .aggregator import aggregate, prune_expired_samples
from .coefficients import coefficient_cache
from .collector import shutdown_collector
from .settings import get_settings, load_settings, set_settings
from .store import CalibrationStore, active_store, bind_store

logger = logging.getLogger(__name__)


def build_default_store() -> CalibrationStore | None:
    """Store on this process's Core database, or None when it is unusable."""
    try:
        from src.database import get_database_settings

        settings = get_database_settings()
    except Exception as exc:
        logger.warning("Token 校准存储未启用：数据库配置不可用 (error=%s)", type(exc).__name__)
        return None
    return CalibrationStore(settings)


class TokenCalibrationService:
    """Aggregates at start and then every ``interval_seconds``. Controller only."""

    def __init__(self, store: CalibrationStore) -> None:
        self._store = store
        self._task: asyncio.Task | None = None
        self._stop = asyncio.Event()

    async def run_once(self) -> list[Any]:
        rows = await asyncio.to_thread(aggregate, self._store, get_settings())
        await asyncio.to_thread(coefficient_cache().refresh)
        return rows

    async def start(self) -> None:
        if self._task and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="token-calibration")

    async def stop(self) -> None:
        self._stop.set()
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Token 校准汇总失败")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=get_settings().interval_seconds)
                break
            except asyncio.TimeoutError:
                continue


async def start_token_calibration(*, controller: bool) -> TokenCalibrationService | None:
    """Enable sample recording and coefficient reads; start aggregation on the Controller.

    Any failure leaves calibration off and model calls fall back to defaults.
    """
    set_settings(load_settings())
    store = build_default_store()
    if store is None:
        return None
    try:
        await asyncio.to_thread(store.ensure_schema)
    except Exception as exc:
        logger.warning("Token 校准表初始化失败，校准未启用 (error=%s)", type(exc).__name__)
        return None
    bind_store(store)
    await asyncio.to_thread(coefficient_cache().refresh)
    if not controller:
        return None
    service = TokenCalibrationService(store)
    await service.start()
    return service


async def stop_token_calibration(service: TokenCalibrationService | None) -> None:
    if service is not None:
        await service.stop()
    await asyncio.to_thread(shutdown_collector, True)
    bind_store(None)
    coefficient_cache().clear()


def prune_samples_now() -> int:
    """Delete samples past the retention window; 0 when storage is off."""
    store = active_store()
    if store is None:
        return 0
    return prune_expired_samples(store, get_settings())
