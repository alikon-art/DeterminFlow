"""Read-only view of the per-model coefficients."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException

from .settings import get_settings
from .store import active_store

router = APIRouter(prefix="/api/token-calibration")


@router.get("/coefficients")
async def list_coefficients():
    store = active_store()
    if store is None:
        raise HTTPException(503, "Token 校准存储未启用")
    try:
        rows = await asyncio.to_thread(store.list_coefficients)
    except Exception as exc:
        raise HTTPException(503, "Token 系数表读取失败") from exc
    settings = get_settings()
    return {
        "items": [row.to_dict() for row in rows],
        "settings": {
            "window_days": settings.window_days,
            "min_samples": settings.min_samples,
            "min_coefficient": settings.min_coefficient,
            "max_coefficient": settings.max_coefficient,
            "provider_type_defaults": dict(settings.provider_type_defaults),
            "default_coefficient": settings.default_coefficient,
        },
    }
