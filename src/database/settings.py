"""Resolve one database location for native checkpoints and the session index.

Loading settings never opens a connection and never creates a database file.
The community edition stores everything in one SQLite file. A configured
PostgreSQL backend or connection string is rejected, never ignored.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TRUE = {"true", "1", "yes", "on"}
_BOOL_WORDS = {"true", "false", "yes", "no", "on", "off"}
_LEGACY_SQLITE_NAME = "checkpoints.sqlite"
_NEW_SQLITE_NAME = "df.sqlite"

_UNIFIED_BACKEND = "DF_DATABASE_BACKEND"
_LEGACY_BACKEND = "SESSION_CHECKPOINT_BACKEND"
_UNIFIED_SQLITE = "DF_DATABASE_SQLITE_PATH"
_LEGACY_SQLITE = "SESSION_CHECKPOINT_SQLITE_PATH"
_REJECTED_DSN_KEYS = (
    "DF_DATABASE_POSTGRES_DSN",
    "DF_DATABASE_POSTGRES_DSN_FILE",
    "SESSION_CHECKPOINT_POSTGRES_DSN",
    "SESSION_CHECKPOINT_POSTGRES_DSN_FILE",
)
_UNIFIED_POOL_MAX = "DF_DATABASE_POOL_MAX_SIZE"
_LEGACY_POOL_MAX = "SESSION_CHECKPOINT_POOL_MAX_SIZE"
_UNIFIED_POOL_TIMEOUT = "DF_DATABASE_POOL_TIMEOUT_SECONDS"
_LEGACY_POOL_TIMEOUT = "SESSION_CHECKPOINT_POOL_TIMEOUT_SECONDS"
_INDEX_ENABLED = "SESSION_INDEX_ENABLED"


@dataclass(frozen=True)
class DatabaseSettings:
    """Resolved SQLite location and connection limits."""

    sqlite_path: Path
    pool_max_size: int = 4
    pool_timeout_seconds: float = 5.0


def session_index_enabled(
    environ: Mapping[str, str] | None = None,
    *,
    settings_defaults: Mapping[str, Any] | None = None,
) -> bool:
    """Return the session-index writer flag. The default is enabled."""

    source, defaults = _bindings(environ, settings_defaults)
    raw, present = _explicit(source, defaults, _INDEX_ENABLED)
    if not present:
        return True
    return _as_bool(raw)


def load_database_settings(
    environ: Mapping[str, str] | None = None,
    *,
    data_dir: Path | None = None,
    settings_defaults: Mapping[str, Any] | None = None,
) -> DatabaseSettings:
    """Read unified and legacy database settings.

    A new installation uses ``data_dir/df.sqlite``. A configured legacy
    checkpoint path is kept. The default ``checkpoints.sqlite`` is adopted
    in place only when ``df.sqlite`` is absent. If both default files exist
    and neither path is explicit, loading raises ``ValueError``. Explicit
    unified and legacy values that disagree also raise ``ValueError``, and so
    does any PostgreSQL backend or connection string.
    """

    source, defaults = _bindings(environ, settings_defaults)
    root = _data_dir(data_dir)
    _require_sqlite(source, defaults)
    sqlite_path = _sqlite_path(source, defaults, root)
    pool_max_size = _pool_int(source, defaults, _UNIFIED_POOL_MAX, _LEGACY_POOL_MAX, "4")
    if pool_max_size < 1:
        raise ValueError(f"数据库连接上限必须大于 0，当前为 {pool_max_size}")
    pool_timeout_seconds = _pool_timeout(source, defaults)
    return DatabaseSettings(
        sqlite_path=sqlite_path,
        pool_max_size=pool_max_size,
        pool_timeout_seconds=pool_timeout_seconds,
    )


def get_database_settings() -> DatabaseSettings:
    """Return the settings loaded for this process."""

    import src.config as config

    settings = getattr(config, "DATABASE", None)
    if not isinstance(settings, DatabaseSettings):
        raise RuntimeError("数据库配置尚未加载")
    return settings


def _bindings(
    environ: Mapping[str, str] | None,
    settings_defaults: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any], Mapping[str, Any] | None]:
    if environ is None:
        defaults = settings_defaults
        if defaults is None:
            import src.config as config

            defaults = config._settings_defaults
        return os.environ, defaults
    return environ, settings_defaults


def _data_dir(data_dir: Path | None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    import src.config as config

    return config.DATA_DIR


def _explicit(
    source: Mapping[str, Any],
    defaults: Mapping[str, Any] | None,
    key: str,
) -> tuple[Any, bool]:
    if key in source and source[key] is not None:
        return source[key], True
    if defaults is None or key not in defaults or defaults[key] is None:
        return None, False
    return defaults[key], True


def _as_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in _TRUE


def _require_sqlite(source: Mapping[str, Any], defaults: Mapping[str, Any] | None) -> None:
    """Reject every setting that asks for another database. Values are not echoed."""

    for key in (_UNIFIED_BACKEND, _LEGACY_BACKEND):
        raw, present = _explicit(source, defaults, key)
        if present and str(raw).strip().lower() not in {"", "sqlite"}:
            raise ValueError(f"社区版只支持 SQLite，{key} 只能是 sqlite 或不设置")
    for key in _REJECTED_DSN_KEYS:
        raw, present = _explicit(source, defaults, key)
        if present and str(raw).strip():
            raise ValueError(f"社区版只支持 SQLite，请移除 PostgreSQL 连接配置 {key}")


def _file_path(raw: Any, data_dir: Path) -> Path:
    text = str(raw).strip()
    if not text or text == ":memory:":
        raise ValueError("数据库 SQLite 路径必须是一个文件路径")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = data_dir / path
    return path.resolve()


def _sqlite_path(
    source: Mapping[str, Any],
    defaults: Mapping[str, Any] | None,
    data_dir: Path,
) -> Path:
    unified, has_unified = _explicit(source, defaults, _UNIFIED_SQLITE)
    legacy, has_legacy = _explicit(source, defaults, _LEGACY_SQLITE)
    if has_unified and has_legacy:
        unified_path = _file_path(unified, data_dir)
        legacy_path = _file_path(legacy, data_dir)
        if unified_path != legacy_path:
            raise ValueError(
                "DF_DATABASE_SQLITE_PATH 与 SESSION_CHECKPOINT_SQLITE_PATH 配置冲突"
            )
        return unified_path
    if has_unified:
        return _file_path(unified, data_dir)
    if has_legacy:
        return _file_path(legacy, data_dir)
    legacy_default = (data_dir / _LEGACY_SQLITE_NAME).resolve()
    new_default = (data_dir / _NEW_SQLITE_NAME).resolve()
    if legacy_default.exists() and new_default.exists():
        raise ValueError(
            "数据目录里同时存在 df.sqlite 和 checkpoints.sqlite。"
            "没有显式设置 DF_DATABASE_SQLITE_PATH 或 "
            "SESSION_CHECKPOINT_SQLITE_PATH 时无法确定数据库文件。"
            "请显式配置其中一个路径。"
        )
    if legacy_default.exists():
        if not legacy_default.is_file():
            raise ValueError("数据库 SQLite 路径必须是一个文件路径")
        return legacy_default
    return new_default


def _pool_int(
    source: Mapping[str, Any],
    defaults: Mapping[str, Any] | None,
    unified_key: str,
    legacy_key: str,
    default: str,
) -> int:
    unified, has_unified = _explicit(source, defaults, unified_key)
    legacy, has_legacy = _explicit(source, defaults, legacy_key)
    unified_value = _parse_int(unified, unified_key) if has_unified else None
    legacy_value = _parse_int(legacy, legacy_key) if has_legacy else None
    if (
        unified_value is not None
        and legacy_value is not None
        and unified_value != legacy_value
    ):
        raise ValueError(f"{unified_key} 与 {legacy_key} 配置冲突")
    if unified_value is not None:
        return unified_value
    if legacy_value is not None:
        return legacy_value
    return _parse_int(default, unified_key)


def _parse_int(raw: Any, key: str) -> int:
    try:
        text = str(raw).strip()
        if text.lower() in _BOOL_WORDS:
            raise ValueError
        return int(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"配置项 {key} 必须是整数") from exc


def _pool_timeout(
    source: Mapping[str, Any],
    defaults: Mapping[str, Any] | None,
) -> float:
    unified, has_unified = _explicit(source, defaults, _UNIFIED_POOL_TIMEOUT)
    legacy, has_legacy = _explicit(source, defaults, _LEGACY_POOL_TIMEOUT)
    unified_value = _parse_timeout(unified, _UNIFIED_POOL_TIMEOUT) if has_unified else None
    legacy_value = _parse_timeout(legacy, _LEGACY_POOL_TIMEOUT) if has_legacy else None
    if (
        unified_value is not None
        and legacy_value is not None
        and unified_value != legacy_value
    ):
        raise ValueError(
            "DF_DATABASE_POOL_TIMEOUT_SECONDS 与 "
            "SESSION_CHECKPOINT_POOL_TIMEOUT_SECONDS 配置冲突"
        )
    if unified_value is not None:
        return unified_value
    if legacy_value is not None:
        return legacy_value
    return _parse_timeout("5", _UNIFIED_POOL_TIMEOUT)


def _parse_timeout(raw: Any, key: str) -> float:
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} 必须是数字") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} 必须是大于 0 的有限数字")
    return value
