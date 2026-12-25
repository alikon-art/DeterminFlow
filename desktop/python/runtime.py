"""Prepare an isolated writable runtime for the desktop backend."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tomllib
from pathlib import Path

# Official plugins older than this do not work with this backend. An installed one is replaced by the
# bundled revision; every other installed plugin keeps its own update path.
MINIMUM_PLUGIN_VERSIONS = {
    # Older ones call the backend by a host name that the local host check refuses.
    "public-api": (0, 1, 38),
}


def bundle_root() -> Path:
    """Return the PyInstaller resource root or the source checkout root."""
    frozen_root = getattr(sys, "_MEIPASS", None)
    if frozen_root:
        return Path(frozen_root).resolve()
    return Path(__file__).resolve().parents[2]


def default_config_dir() -> Path:
    """Locate sanitized defaults created by the desktop staging step."""
    root = bundle_root()
    if getattr(sys, "frozen", False):
        return root / "config"
    return root / "desktop" / "generated" / "default-config"


def bundled_plugins_dir() -> Path:
    """Locate an optional Full-edition Plugin snapshot."""
    root = bundle_root()
    if getattr(sys, "frozen", False):
        return root / "bundled-plugins"
    return root / "desktop" / "generated" / "bundled-plugins"


def seed_user_config(user_root: Path, defaults_dir: Path | None = None) -> list[Path]:
    """Copy missing defaults without overwriting user configuration."""
    source_dir = defaults_dir or default_config_dir()
    if not source_dir.is_dir():
        raise RuntimeError(f"桌面默认配置目录不存在: {source_dir}")

    config_dir = user_root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    for source in sorted(source_dir.glob("*.json")):
        target = config_dir / source.name
        if target.exists():
            continue
        temporary = target.with_suffix(".json.tmp")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
        created.append(target)
    return created


def refresh_official_plugin_sources(
    user_root: Path,
    defaults_dir: Path | None = None,
) -> bool:
    """Refresh Core-owned official and community sources; keep user custom sources."""
    source_dir = defaults_dir or default_config_dir()
    packaged_path = source_dir / "plugin-sources.json"
    user_path = user_root / "config" / "plugin-sources.json"
    if not packaged_path.is_file() or not user_path.is_file():
        return False
    packaged = json.loads(packaged_path.read_text(encoding="utf-8"))
    current = json.loads(user_path.read_text(encoding="utf-8"))
    official = packaged.get("official_sources")
    community = packaged.get("community_sources", [])
    custom = current.get("custom_sources", [])
    if (
        not isinstance(official, list)
        or not isinstance(community, list)
        or not isinstance(custom, list)
    ):
        raise RuntimeError("plugin-sources.json 的仓库列表无效")
    updated = {
        "schema_version": 1,
        "official_sources": official,
        "community_sources": community,
        "custom_sources": custom,
    }
    if updated == current:
        return False
    _write_json_atomic(user_path, updated)
    return True


def _write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _plugin_version(checkout: Path) -> tuple[int, ...] | None:
    try:
        manifest = tomllib.loads((checkout / "extension.toml").read_text(encoding="utf-8"))
        return tuple(int(part) for part in str(manifest["extension"]["version"]).split("."))
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _checkout_path(plugins_root: Path, plugin_id: str, record: dict) -> Path:
    checkout = record.get("active_revision", {}).get("checkout")
    relative = Path(checkout) if isinstance(checkout, str) else Path()
    if (
        not isinstance(checkout, str)
        or relative.is_absolute()
        or ".." in relative.parts
        or relative.parts[:2] != ("checkouts", plugin_id)
    ):
        raise RuntimeError(f"桌面 Full Plugin checkout 无效: {plugin_id}")
    return plugins_root / relative


def _copy_checkout(source: Path, target: Path) -> None:
    """Copy a revision. The directory name holds its digest, so an existing one is the same revision."""
    if not source.is_dir():
        raise RuntimeError(f"桌面 Full Plugin checkout 不存在: {source}")
    if target.exists():
        return
    temporary = target.with_name(f".{target.name}.tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, temporary)
    os.replace(temporary, target)


def _replacement_record(
    plugins_root: Path, source_root: Path, plugin_id: str, current: dict, bundled: dict
) -> dict | None:
    """The record that moves an incompatible official plugin to the bundled revision, else nothing."""
    minimum = MINIMUM_PLUGIN_VERSIONS.get(plugin_id)
    if (
        minimum is None
        or current.get("trust") != "official"
        or current.get("source") != bundled.get("source")
        or current.get("pending_action") == "remove"
    ):
        return None
    installed = _plugin_version(_checkout_path(plugins_root, plugin_id, current))
    offered = _plugin_version(_checkout_path(source_root, plugin_id, bundled))
    if installed is None or offered is None or installed >= minimum or offered < minimum:
        return None
    revision = bundled["active_revision"]
    override = current.get("resource_prefix_override")
    earlier = [item for item in current.get("history", []) if item.get("checkout") != revision["checkout"]]
    return {
        **bundled,
        "resource_prefix": bundled.get("resource_prefix") if override is None else override,
        "resource_prefix_override": override,
        # Same as an update from the plugin page: the old revision stays available for a rollback.
        "history": [current["active_revision"], *earlier],
        "pending_action": None,
    }


def _offered_before(plugins_root: Path) -> set[str]:
    """Plugins this user already had once. One that is missing now was uninstalled on purpose."""
    offered: set[str] = set()
    for marker in (plugins_root / ".desktop-bundles").glob("*.json"):
        offered.update(json.loads(marker.read_text(encoding="utf-8")).get("plugins", []))
    return offered


def seed_bundled_plugins(
    user_root: Path,
    snapshot_dir: Path | None = None,
) -> list[str]:
    """Merge a Full installer snapshot and return the plugins it installed or replaced.

    Windows updates always carry a snapshot, so this must respect what the user did with the plugins:
    installed ones keep their revision unless it is incompatible, disabled ones stay disabled and
    uninstalled ones stay away.
    """
    source_root = snapshot_dir or bundled_plugins_dir()
    metadata_path = source_root / "release-plugins.json"
    lock_path = source_root / "plugins.lock.json"
    if not metadata_path.is_file() or not lock_path.is_file():
        return []

    metadata_bytes = metadata_path.read_bytes()
    bundle_id = hashlib.sha256(metadata_bytes).hexdigest()
    plugins_root = user_root / "data" / "plugins"
    marker = plugins_root / ".desktop-bundles" / f"{bundle_id}.json"

    metadata = json.loads(metadata_bytes)
    bundled_lock = json.loads(lock_path.read_text(encoding="utf-8"))
    bundled_records = bundled_lock.get("plugins")
    bundled_metadata = metadata.get("plugins")
    if not isinstance(bundled_records, dict) or not isinstance(
        bundled_metadata, dict
    ):
        raise RuntimeError("桌面 Full Plugin 快照无效")
    plugin_ids = sorted(bundled_records)
    if set(plugin_ids) != set(bundled_metadata):
        raise RuntimeError("桌面 Full Plugin 快照元数据不一致")

    destination_lock = plugins_root / "plugins.lock.json"
    if destination_lock.is_file():
        current_lock = json.loads(destination_lock.read_text(encoding="utf-8"))
    else:
        current_lock = {"schema_version": 1, "plugins": {}}
    current_records = current_lock.get("plugins")
    if current_lock.get("schema_version") != 1 or not isinstance(
        current_records, dict
    ):
        raise RuntimeError("用户 Plugin 锁文件无效，无法合并 Full 快照")

    offered_before = _offered_before(plugins_root)
    installed: list[str] = []
    replaced: list[str] = []
    for plugin_id in plugin_ids:
        bundled = bundled_records[plugin_id]
        if plugin_id in current_records:
            record = _replacement_record(
                plugins_root, source_root, plugin_id, current_records[plugin_id], bundled
            )
            if record is None:
                continue
            replaced.append(plugin_id)
        elif plugin_id in offered_before:
            continue
        else:
            record = bundled
            installed.append(plugin_id)
        _copy_checkout(
            _checkout_path(source_root, plugin_id, bundled),
            _checkout_path(plugins_root, plugin_id, bundled),
        )
        current_records[plugin_id] = record

    if installed or replaced:
        _write_json_atomic(destination_lock, current_lock)

    if installed:
        config_path = user_root / "config" / "extensions.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        enabled = config.get("enabled")
        if not isinstance(enabled, list):
            raise RuntimeError("extensions.json 的 enabled 必须是数组")
        config["enabled"] = list(dict.fromkeys([*enabled, *installed]))
        _write_json_atomic(config_path, config)
    if not marker.is_file():
        _write_json_atomic(marker, {"bundle_id": bundle_id, "plugins": plugin_ids})
    return sorted([*installed, *replaced])


def prepare_runtime(user_root: Path, port: int) -> None:
    """Create writable directories and publish their paths before app import."""
    resolved_root = user_root.expanduser().resolve()
    seed_user_config(resolved_root)
    refresh_official_plugin_sources(resolved_root)
    seed_bundled_plugins(resolved_root)

    data_dir = resolved_root / "data"
    logs_dir = resolved_root / "logs"
    config_dir = resolved_root / "config"
    for directory in (data_dir, logs_dir, config_dir):
        directory.mkdir(parents=True, exist_ok=True)

    environment = {
        "DETERMINFLOW_DATA_DIR": str(data_dir),
        "DETERMINFLOW_LOGS_DIR": str(logs_dir),
        "DETERMINFLOW_CONFIG_DIR": str(config_dir),
        "DETERMINFLOW_DESKTOP": "1",
        "WEB_HOST": "127.0.0.1",
        "WEB_PORT": str(port),
    }
    os.environ.update(environment)
