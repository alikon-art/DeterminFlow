"""One synchronous-tool deadline and optional per-tool overrides."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping


def _seconds(value) -> float:
    try:
        result = float(value)
    except (ValueError, TypeError) as error:
        raise ValueError("同步工具超时必须是大于0的有限秒数") from error
    if isinstance(value, bool) or not math.isfinite(result) or result <= 0:
        raise ValueError("同步工具超时必须是大于0的有限秒数")
    return result


def parse_sync_tool_timeouts(default=60, overrides=None) -> tuple[float, dict[str, float]]:
    if isinstance(overrides, str):
        try:
            overrides = json.loads(overrides)
        except ValueError as error:
            raise ValueError("同步工具超时覆盖必须是工具名到秒数的JSON对象") from error
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, Mapping) or any(
        not isinstance(name, str) or not name.strip() or len(name) > 128 for name in overrides
    ):
        raise ValueError("同步工具超时覆盖必须是工具名到秒数的JSON对象")
    return _seconds(default), {name: _seconds(value) for name, value in overrides.items()}
