"""Resolve the coefficient for one model.

Order: a manual value in the model configuration, then an active row of the
coefficient table, then the default of the model's provider type, then 1.0.
Manual and default values are used for both the median and the P95 kind.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

from .settings import get_settings
from .store import STATUS_ACTIVE, CoefficientRow, active_store

logger = logging.getLogger(__name__)

SOURCE_MANUAL = "manual"
SOURCE_CALIBRATED = "calibrated"
SOURCE_PROVIDER_DEFAULT = "provider_default"
SOURCE_FALLBACK = "fallback"

# Model configuration key for a manual coefficient (model-level, then Provider-level).
MANUAL_COEFFICIENT_KEY = "tokenCoefficient"


@dataclass(frozen=True)
class ResolvedCoefficient:
    value: float
    source: str
    model: str | None


class CoefficientCache:
    """In-memory copy of the coefficient table, refreshed in the background.

    A stale read returns the previous copy and starts one refresh in a worker
    thread, so a model call never waits on the database.
    """

    def __init__(self) -> None:
        self._rows: dict[str, CoefficientRow] = {}
        # None means never loaded. monotonic() may count from boot, so 0.0 would
        # look fresh on a host that has been up for less than one TTL.
        self._loaded_at: float | None = None
        self._refreshing = False
        self._lock = threading.Lock()

    def snapshot(self) -> dict[str, CoefficientRow]:
        with self._lock:
            return dict(self._rows)

    def replace(self, rows: list[CoefficientRow]) -> None:
        with self._lock:
            self._rows = {row.model: row for row in rows}
            self._loaded_at = time.monotonic()

    def clear(self) -> None:
        with self._lock:
            self._rows = {}
            self._loaded_at = None
            self._refreshing = False

    def refresh(self) -> bool:
        store = active_store()
        if store is None:
            return False
        try:
            rows = store.list_coefficients()
        except Exception as exc:
            logger.warning("Token 系数表读取失败，沿用内存副本 (error=%s)", type(exc).__name__)
            with self._lock:
                # Back off for one TTL instead of retrying on every call.
                self._loaded_at = time.monotonic()
            return False
        self.replace(rows)
        return True

    def _refresh_in_background(self) -> None:
        try:
            self.refresh()
        finally:
            with self._lock:
                self._refreshing = False

    def get(self, model: str) -> CoefficientRow | None:
        if active_store() is None:
            return None
        ttl = get_settings().cache_ttl_seconds
        with self._lock:
            stale = self._loaded_at is None or time.monotonic() - self._loaded_at >= ttl
            start = stale and not self._refreshing
            if start:
                self._refreshing = True
            row = self._rows.get(model)
        if start:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                loop.run_in_executor(None, self._refresh_in_background)
            else:
                self._refresh_in_background()
                with self._lock:
                    row = self._rows.get(model)
        return row


_cache = CoefficientCache()


def coefficient_cache() -> CoefficientCache:
    return _cache


def _valid_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number != number or number <= 0:
        return None
    return number


_DEFAULT_MODEL_TTL_SECONDS = 30.0
_default_model: tuple[float, str | None] | None = None


def _default_model_id() -> str | None:
    """The default model, looked up at most every 30 s.

    ``get_default_model`` reads a file and logs a warning when it has to fall
    back; estimates run far more often than that should be logged.
    """
    global _default_model
    now = time.monotonic()
    cached = _default_model
    if cached is not None and now - cached[0] < _DEFAULT_MODEL_TTL_SECONDS:
        return cached[1]
    try:
        from src.core.model_manager import get_model_manager

        value = get_model_manager().get_default_model()
    except Exception:
        value = None
    _default_model = (now, value if isinstance(value, str) else None)
    return _default_model[1]


def reset_default_model_cache() -> None:
    global _default_model
    _default_model = None


def _resolve_model_id(model: str | None) -> str | None:
    if model and ":" in model:
        return model
    default = _default_model_id()
    if default and ":" in default:
        return default
    return model or None


def _model_config(model: str) -> tuple[dict, dict, str | None]:
    """Read (model config, Provider config, provider type) without changing ModelManager."""
    provider_id, model_name = model.split(":", 1)
    try:
        from src.core.model_manager import get_model_manager

        manager = get_model_manager()
        provider = manager.get_all_providers().get(provider_id)
        if not isinstance(provider, dict):
            return {}, {}, None
        models_config = provider.get("models_config")
        model_config = models_config.get(model_name) if isinstance(models_config, dict) else None
        if not isinstance(model_config, dict):
            model_config = {}
        try:
            provider_type = manager.get_model_provider_type(provider_id, model_name)
        except Exception:
            provider_type = None
        return model_config, provider, provider_type
    except Exception:
        return {}, {}, None


def manual_coefficient(model_config: dict, provider_config: dict) -> float | None:
    settings = get_settings()
    for source in (model_config, provider_config):
        value = _valid_number(source.get(MANUAL_COEFFICIENT_KEY)) if source else None
        if value is None:
            continue
        if settings.in_range(value):
            return value
        logger.warning("忽略超出范围的手工 Token 系数: %s", value)
    return None


def resolve_coefficient(model: str | None, kind: str = "median") -> ResolvedCoefficient:
    settings = get_settings()
    model_id = _resolve_model_id(model)
    if not model_id or ":" not in model_id:
        return ResolvedCoefficient(settings.default_coefficient, SOURCE_FALLBACK, model_id)
    model_config, provider_config, provider_type = _model_config(model_id)
    manual = manual_coefficient(model_config, provider_config)
    if manual is not None:
        return ResolvedCoefficient(manual, SOURCE_MANUAL, model_id)
    row = _cache.get(model_id)
    if row is not None and row.status == STATUS_ACTIVE:
        value = row.p95_coefficient if kind == "p95" else row.median_coefficient
        number = _valid_number(value)
        if number is not None and settings.in_range(number):
            return ResolvedCoefficient(number, SOURCE_CALIBRATED, model_id)
    if provider_type:
        default = _valid_number(settings.provider_type_defaults.get(provider_type))
        if default is not None:
            return ResolvedCoefficient(default, SOURCE_PROVIDER_DEFAULT, model_id)
    return ResolvedCoefficient(settings.default_coefficient, SOURCE_FALLBACK, model_id)
