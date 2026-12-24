"""Turn recent samples into per-model median and P95 coefficients."""

from __future__ import annotations

import logging
import math
from typing import Iterable

from .settings import CalibrationSettings
from .store import (
    SOURCE_BACKFILL,
    SOURCE_SAMPLES,
    STATUS_ACTIVE,
    STATUS_INSUFFICIENT,
    STATUS_OUT_OF_RANGE,
    CalibrationStore,
    CoefficientRow,
    now_us,
)

logger = logging.getLogger(__name__)

_DAY_US = 86_400 * 1_000_000


def percentile(values: Iterable[float], fraction: float) -> float:
    """Linear interpolation between closest ranks (the common "type 7" rule)."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of no values")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def coefficient_row(
    model: str,
    ratios: list[float],
    settings: CalibrationSettings,
    *,
    window_start_us: int,
    window_end_us: int,
    computed_at_us: int,
    source: str = SOURCE_SAMPLES,
) -> CoefficientRow:
    count = len(ratios)
    if count < settings.min_samples:
        return CoefficientRow(
            model=model, median_coefficient=None, p95_coefficient=None, sample_count=count,
            window_start_us=window_start_us, window_end_us=window_end_us,
            computed_at_us=computed_at_us, status=STATUS_INSUFFICIENT, source=source,
        )
    median = round(percentile(ratios, 0.5), 6)
    p95 = round(percentile(ratios, 0.95), 6)
    status = STATUS_ACTIVE
    if not (settings.in_range(median) and settings.in_range(p95)):
        status = STATUS_OUT_OF_RANGE
        logger.warning(
            "Token 校准系数异常，不采用: model=%s median=%.4f p95=%.4f samples=%s",
            model, median, p95, count,
        )
    return CoefficientRow(
        model=model, median_coefficient=median, p95_coefficient=p95, sample_count=count,
        window_start_us=window_start_us, window_end_us=window_end_us,
        computed_at_us=computed_at_us, status=status, source=source,
    )


def aggregate(
    store: CalibrationStore,
    settings: CalibrationSettings,
    *,
    now: int | None = None,
) -> list[CoefficientRow]:
    """Recompute every model with samples in the window, or with a learned row.

    An active backfill row is kept while live samples are still too few to
    replace it; otherwise the backfilled starting point would be lost at the
    first run after deployment.
    """
    end = now if now is not None else now_us()
    start = end - settings.window_days * _DAY_US
    ratios = store.sample_ratios_since(start)
    existing = {row.model: row for row in store.list_coefficients()}
    written: list[CoefficientRow] = []
    for model in sorted(set(ratios) | set(existing)):
        row = coefficient_row(
            model, ratios.get(model, []), settings,
            window_start_us=start, window_end_us=end, computed_at_us=end,
        )
        previous = existing.get(model)
        if (
            row.status == STATUS_INSUFFICIENT
            and previous is not None
            and previous.source == SOURCE_BACKFILL
            and previous.status == STATUS_ACTIVE
        ):
            continue
        store.upsert_coefficient(row)
        written.append(row)
    logger.info(
        "Token 校准汇总完成: models=%s active=%s",
        len(written), sum(1 for row in written if row.status == STATUS_ACTIVE),
    )
    return written


def prune_expired_samples(
    store: CalibrationStore,
    settings: CalibrationSettings,
    *,
    now: int | None = None,
) -> int:
    end = now if now is not None else now_us()
    return store.prune_samples(end - settings.sample_retention_days * _DAY_US)
