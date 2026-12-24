"""Calibration parameters. Defaults live here; an optional JSON file overrides them."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

CONFIG_FILE_NAME = "token_calibration.json"


def _default_provider_coefficients() -> dict[str, float]:
    # qwen measured on the 2026-11-15 volume-outline sample: 121036 / 149505.
    return {"qwen": 0.81}


@dataclass(frozen=True)
class CalibrationSettings:
    # Sample admission
    min_local_tokens: int = 2000
    sample_retention_days: int = 30
    # Aggregation
    window_days: int = 14
    min_samples: int = 50
    interval_seconds: int = 6 * 3600
    min_coefficient: float = 0.5
    max_coefficient: float = 1.5
    # Fallbacks when neither a manual value nor an active learned value exists
    provider_type_defaults: Mapping[str, float] = field(default_factory=_default_provider_coefficients)
    default_coefficient: float = 1.0
    # How long a process trusts its in-memory copy of the coefficient table
    cache_ttl_seconds: int = 300

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["provider_type_defaults"] = dict(self.provider_type_defaults)
        return data

    def in_range(self, value: float) -> bool:
        return self.min_coefficient <= value <= self.max_coefficient


_INT_FIELDS = {"min_local_tokens", "sample_retention_days", "window_days", "min_samples",
               "interval_seconds", "cache_ttl_seconds"}
_FLOAT_FIELDS = {"min_coefficient", "max_coefficient", "default_coefficient"}


def parse_settings(raw: Mapping[str, Any]) -> CalibrationSettings:
    if not isinstance(raw, Mapping):
        raise ValueError("token calibration settings must be an object")
    known = {item.name for item in fields(CalibrationSettings)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError("unknown token calibration settings: " + ", ".join(sorted(unknown)))
    values: dict[str, Any] = {}
    for key, value in raw.items():
        if key in _INT_FIELDS:
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
            values[key] = value
        elif key in _FLOAT_FIELDS:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"{key} must be a positive number")
            values[key] = float(value)
        elif key == "provider_type_defaults":
            if not isinstance(value, Mapping):
                raise ValueError("provider_type_defaults must be an object")
            parsed: dict[str, float] = {}
            for name, number in value.items():
                if isinstance(number, bool) or not isinstance(number, (int, float)) or number <= 0:
                    raise ValueError("provider_type_defaults values must be positive numbers")
                parsed[str(name)] = float(number)
            values[key] = parsed
    settings = replace(CalibrationSettings(), **values)
    if settings.min_coefficient >= settings.max_coefficient:
        raise ValueError("min_coefficient must be below max_coefficient")
    return settings


def load_settings(config_dir: Path | None = None) -> CalibrationSettings:
    """Read ``token_calibration.json`` from the config directory when present."""
    if config_dir is None:
        try:
            import src.config as config

            config_dir = Path(config.CONFIG_DIR)
        except Exception:
            return CalibrationSettings()
    path = Path(config_dir) / CONFIG_FILE_NAME
    if not path.is_file():
        return CalibrationSettings()
    try:
        return parse_settings(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        logger.warning("Token 校准配置无效，使用默认值: %s", exc)
        return CalibrationSettings()


_active = CalibrationSettings()


def get_settings() -> CalibrationSettings:
    return _active


def set_settings(settings: CalibrationSettings) -> None:
    global _active
    _active = settings
