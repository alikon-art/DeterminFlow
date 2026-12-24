"""Read-only plugin JSON resources with field-level Agent model overrides."""

from __future__ import annotations

import copy
import errno
import json
import logging
import os
import shutil
import stat
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from src.extension_api.registrar import OwnedPath
from src.resources.policy import ResourceReadOnlyError, editable_plugin_fields

# Keep the operational logger name stable for existing filters.
logger = logging.getLogger("src.extension_host.resources")
OVERRIDE_SCHEMA_VERSION = 2
PAIRED_SECTIONS = {"skills": ("skills", "skill_configs"), "rules": ("rules", "rule_configs")}


class ResourceConflictError(ValueError):
    pass


def _lock_file(fd: int) -> None:
    """Block until this process holds the exclusive lock on an open file."""
    if os.name == "nt":
        import msvcrt

        # LK_LOCK gives up after about ten seconds; flock waits indefinitely.
        while True:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EDEADLK}:
                    raise
                time.sleep(0.05)
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_EX)


def _unlock_file(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


def _set_file_mode(fd: int, mode: int) -> None:
    # Windows has no POSIX permission bits; files inherit the directory's ACL.
    if os.name != "nt":
        os.fchmod(fd, mode)


@dataclass(frozen=True)
class _OwnedItem:
    owner: str
    value: Any


class LayeredJsonConfig:
    """Resolve core and extension JSON documents while preserving ownership.

    Plugin definitions always come from the installed version. Only Agent model
    fields may differ; bulk saves ignore all other plugin changes.
    """

    def __init__(
        self,
        base_file: Path,
        layers: Iterable[OwnedPath] = (),
        *,
        dict_sections: Iterable[str] = (),
        list_sections: Iterable[str] = (),
        override_file: Path | None = None,
        owner_enabled: Callable[[str], bool] | None = None,
        resource_type: str | None = None,
    ):
        self.base_file = Path(base_file)
        self.layers = list(layers)
        self.dict_sections = tuple(dict_sections)
        self.list_sections = tuple(list_sections)
        self.override_file = override_file or (
            self.base_file.parent / "extension-overrides" / self.base_file.name
        )
        self.owner_enabled = owner_enabled or (lambda owner: True)
        self.resource_type = resource_type or self.base_file.stem.removesuffix("_config")

    @staticmethod
    def _read(path: Path) -> dict:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"配置文件顶层必须是对象: {path}")
        return data

    @staticmethod
    def _atomic_write(path: Path, data: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600
        fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        temp_path = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, ensure_ascii=False, indent=2)
                handle.flush()
                _set_file_mode(handle.fileno(), mode)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    @contextmanager
    def _migration_lock(self):
        self.override_file.parent.mkdir(parents=True, exist_ok=True)
        path = self.override_file.with_name(f"{self.override_file.name}.lock")
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        with os.fdopen(fd, "a") as handle:
            _set_file_mode(handle.fileno(), 0o600)
            _lock_file(handle.fileno())
            try:
                yield
            finally:
                _unlock_file(handle.fileno())

    @staticmethod
    def _backup(path: Path, stamp: str) -> None:
        backup = path.with_name(f"{path.name}.bak-{stamp}")
        fd = os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as target, path.open("rb") as source:
            _set_file_mode(target.fileno(), 0o600)
            shutil.copyfileobj(source, target)

    @staticmethod
    def _list_by_id(values: Any, source: Path | None = None) -> dict[str, dict]:
        result: dict[str, dict] = {}
        for value in values or []:
            if not isinstance(value, dict) or not value.get("id"):
                label = f" in {source}" if source else ""
                raise ValueError(f"列表资源必须包含 id{label}")
            result[str(value["id"])] = value
        return result

    def _load_sources(
        self,
        *,
        include_inactive: bool = False,
        starting_owner: str | None = None,
    ) -> tuple[dict, dict[tuple[str, str], _OwnedItem]]:
        base = self._read(self.base_file)
        owned: dict[tuple[str, str], _OwnedItem] = {}

        for layer in self.layers:
            if not include_inactive and layer.owner != starting_owner and not self.owner_enabled(layer.owner):
                continue
            document = self._read(layer.path)
            for section in self.dict_sections:
                values = document.get(section, {})
                if not isinstance(values, dict):
                    raise ValueError(f"{layer.path}: {section} 必须是对象")
                for item_id, value in values.items():
                    key = (section, str(item_id))
                    if (section not in self._paired_sections and item_id in base.get(section, {})) or key in owned:
                        raise ResourceConflictError(
                            f"扩展资源冲突: {section}.{item_id} ({layer.owner})"
                        )
                    owned[key] = _OwnedItem(layer.owner, copy.deepcopy(value))

            for section in self.list_sections:
                base_values = self._list_by_id(base.get(section, []), self.base_file)
                for item_id, value in self._list_by_id(document.get(section, []), layer.path).items():
                    key = (section, item_id)
                    if item_id in base_values or key in owned:
                        raise ResourceConflictError(
                            f"扩展资源冲突: {section}.{item_id} ({layer.owner})"
                        )
                    owned[key] = _OwnedItem(layer.owner, copy.deepcopy(value))

        # Ownership covers both halves of a Skill/Rule setting. An undeclared
        # half is empty so that existing Core getters supply runtime defaults.
        for (section, item_id), item in list(owned.items()):
            if section not in self._paired_sections:
                continue
            for paired_section in self._paired_sections:
                key = (paired_section, item_id)
                existing = owned.get(key)
                if existing is not None and existing.owner != item.owner:
                    raise ResourceConflictError(f"扩展资源冲突: {paired_section}.{item_id}")
                owned.setdefault(key, _OwnedItem(item.owner, {}))
        return base, owned

    @property
    def _paired_sections(self) -> tuple[str, ...]:
        return tuple(section for section in PAIRED_SECTIONS.get(self.resource_type, ())
                     if section in self.dict_sections)

    def _base_plugin_entries(self, base, owned) -> dict:
        entries = {}
        for section in self._paired_sections:
            for item_id, value in base.get(section, {}).items():
                item = owned.get((section, str(item_id)))
                if item is not None:
                    entries.setdefault(item.owner, {"values": {}})["values"].setdefault(section, {})[str(item_id)] = value
        return entries

    def _without_plugin_base(self, base, owned) -> dict:
        result = copy.deepcopy(base)
        for section in self._paired_sections:
            for item_id in self._extension_ids(section, owned):
                result.setdefault(section, {}).pop(item_id, None)
        return result

    def owners(self, section: str, *, include_inactive: bool = False) -> dict[str, str]:
        """Owners for the write guard's sections; only active plugins by default."""
        _, owned = self._load_sources(include_inactive=include_inactive)
        owners = {}
        if self.resource_type in {"skills", "rules"} and section != "groups":
            for (name, item_id), item in owned.items():
                if name != "groups":
                    owners.setdefault(item_id, item.owner)
        owners.update({item_id: item.owner for (name, item_id), item in owned.items() if name == section})
        return owners

    def assert_writable(self, section, item_id, fields=(), *, operation="update"):
        owner = self.owners(section, include_inactive=True).get(item_id)
        if owner is None:
            return
        forbidden = set(fields) - self._allowed_fields(section)
        if operation != "update" or forbidden:
            raise ResourceReadOnlyError(
                self.resource_type, section, item_id, owner,
                forbidden if operation == "update" else fields, operation,
            )

    def _allowed_fields(self, section: str) -> frozenset[str]:
        return editable_plugin_fields(self.resource_type, section)

    def _extension_ids(self, section, owned) -> set[str]:
        paired = self.resource_type in {"skills", "rules"} and section != "groups"
        return {item_id for (name, item_id) in owned
                if name == section or paired and name != "groups"}

    def validate_sources(self) -> None:
        """Parse all declared layers and validate section shape and ownership."""
        self._load_sources(include_inactive=True)

    def load(self, *, starting_owner: str | None = None) -> dict:
        base, owned = self._load_sources(starting_owner=starting_owner)
        _, all_owned = self._load_sources(include_inactive=True)
        result = self._without_plugin_base(base, all_owned)

        overrides = self._read_overrides(all_owned, migrate=True)
        for (section, item_id), item in owned.items():
            value = copy.deepcopy(item.value)
            fields = overrides.get(item.owner, {}).get("values", {}).get(section, {}).get(item_id, {})
            if fields:
                value.update(copy.deepcopy(fields))
            if section in self.dict_sections:
                result.setdefault(section, {})[item_id] = value
            else:
                values = self._list_by_id(result.get(section, []))
                values[item_id] = value
                result[section] = list(values.values())
        return result

    def save(self, resolved: dict) -> None:
        base, owned = self._load_sources()
        _, all_owned = self._load_sources(include_inactive=True)
        extension_overrides = self._read_overrides(all_owned, migrate=True)

        for section in self.dict_sections:
            resolved_values = copy.deepcopy(resolved.get(section, {}))
            extension_ids = self._extension_ids(section, all_owned)
            base[section] = {
                item_id: value
                for item_id, value in resolved_values.items()
                if item_id not in extension_ids
            }
            self._update_overrides(section, resolved_values, owned, extension_overrides)

        for section in self.list_sections:
            resolved_values = self._list_by_id(resolved.get(section, []))
            extension_ids = self._extension_ids(section, all_owned)
            base[section] = [
                value for item_id, value in resolved_values.items()
                if item_id not in extension_ids
            ]
            self._update_overrides(section, resolved_values, owned, extension_overrides)

        extension_overrides = self._sanitize_overrides(
            extension_overrides,
            all_owned,
        )

        managed_sections = set(self.dict_sections) | set(self.list_sections)
        for key, value in resolved.items():
            if key not in managed_sections:
                base[key] = copy.deepcopy(value)

        self._atomic_write(self.base_file, base)
        if extension_overrides or self.override_file.exists():
            self._atomic_write(self.override_file, {
                "schema_version": OVERRIDE_SCHEMA_VERSION,
                "extensions": extension_overrides,
            })

    def _read_overrides(self, owned, *, migrate: bool = False) -> dict:
        if not migrate:
            return self._sanitize_overrides(self._read(self.override_file).get("extensions", {}), owned)
        with self._migration_lock():
            # Both files must be read again after taking the interprocess lock.
            root = self._read(self.override_file)
            base = self._read(self.base_file)
            base_entries = self._base_plugin_entries(base, owned)
            overrides = self._sanitize_overrides(root.get("extensions", {}), owned)
            legacy_override = self.override_file.exists() and root.get("schema_version") != OVERRIDE_SCHEMA_VERSION
            if not legacy_override and not base_entries:
                return overrides
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            if base_entries:
                self._backup(self.base_file, stamp)
            if self.override_file.exists():
                self._backup(self.override_file, stamp)
            report = self._migration_report(root.get("extensions", {}), overrides, owned)
            report += self._migration_report(base_entries, {}, owned, source="base_config")
            for entry in report:
                for discarded in entry["discarded_fields"]:
                    logger.info("Discarded plugin override resource_type=%s source=%s id=%s field=%s",
                                self.resource_type, entry["source"], entry["resource_id"], discarded["field"])
            if base_entries:
                self._atomic_write(self.base_file, self._without_plugin_base(base, owned))
            # Write the version marker last, after base cleanup has succeeded.
            self._atomic_write(self.override_file, {
                "schema_version": OVERRIDE_SCHEMA_VERSION, "extensions": overrides,
            })
            return overrides

    def preview_migration(self) -> list[dict]:
        """Report field decisions without migration, backups, writes or values.

        Field names include their JSON section. A null difference means the
        declared owner/item has no installed default available for comparison.
        """
        base, owned = self._load_sources(include_inactive=True)
        old = self._read(self.override_file).get("extensions", {})
        retained = self._sanitize_overrides(old, owned)
        return (self._migration_report(old, retained, owned)
                + self._migration_report(self._base_plugin_entries(base, owned), {}, owned, source="base_config"))

    def _migration_report(self, old, retained, owned, *, source="extension_overrides") -> list[dict]:
        entries = []
        if not isinstance(old, dict):
            return entries
        for owner, data in old.items():
            if not isinstance(data, dict):
                continue
            raw_values = data.get("values", {})
            raw_deleted = data.get("deleted", {})
            for section, values in (raw_values.items() if isinstance(raw_values, dict) else ()):
                if not isinstance(values, dict):
                    continue
                for item_id, value in values.items():
                    kept = retained.get(owner, {}).get("values", {}).get(section, {}).get(item_id, {})
                    item = owned.get((section, str(item_id)))
                    default = item.value if item is not None and item.owner == owner else None
                    discarded = []
                    raw_fields = value if isinstance(value, dict) else {"*": value}
                    for field, field_value in sorted(raw_fields.items()):
                        if field in kept:
                            continue
                        different = None
                        if isinstance(default, dict):
                            different = field not in default or field_value != default[field]
                        discarded.append({"field": f"{section}.{field}", "differs_from_default": different})
                    entries.append({
                        "source": source,
                        "resource_type": self.resource_type, "resource_id": str(item_id),
                        "retained_fields": [f"{section}.{field}" for field in sorted(kept)],
                        "discarded_fields": discarded,
                    })
            for section, ids in (raw_deleted.items() if isinstance(raw_deleted, dict) else ()):
                for item_id in ids if isinstance(ids, list) else ():
                    item = owned.get((section, str(item_id)))
                    known = item is not None and item.owner == owner
                    entries.append({
                        "source": source,
                        "resource_type": self.resource_type, "resource_id": str(item_id),
                        "retained_fields": [], "discarded_fields": [{
                            "field": f"{section}.deleted", "differs_from_default": True if known else None,
                        }],
                    })
        return entries

    def modified_resources(self) -> list[dict]:
        """Read-only inspection; values are redacted by the HTTP boundary."""
        _, owned = self._load_sources(include_inactive=True)
        overrides = self._read_overrides(owned)
        result = []
        for (section, item_id), item in owned.items():
            fields = overrides.get(item.owner, {}).get("values", {}).get(section, {}).get(item_id, {})
            if fields:
                result.append({
                    "resource_type": self.resource_type, "section": section,
                    "resource_id": item_id, "resource_owner": item.owner,
                    "active": self.owner_enabled(item.owner), "fields": sorted(fields),
                    "defaults": {key: copy.deepcopy(item.value.get(key)) for key in fields},
                    "effective": copy.deepcopy(fields),
                })
        return result

    def _sanitize_overrides(
        self,
        overrides: Any,
        owned: dict[tuple[str, str], _OwnedItem],
    ) -> dict:
        """Keep only allowed fields that differ from the installed defaults."""
        if not isinstance(overrides, dict):
            return {}

        sanitized: dict[str, dict[str, Any]] = {}
        for (section, item_id), item in owned.items():
            owner_data = overrides.get(item.owner, {})
            if not isinstance(owner_data, dict) or not isinstance(item.value, dict):
                continue
            values = owner_data.get("values", {})
            if not isinstance(values, dict) or not isinstance(values.get(section, {}), dict):
                continue
            raw = values.get(section, {}).get(item_id, {})
            if not isinstance(raw, dict):
                continue
            fields = self._field_differences(section, raw, item.value)
            if fields:
                sanitized.setdefault(item.owner, {"values": {}})["values"].setdefault(section, {})[item_id] = fields
        return sanitized

    def _field_differences(self, section, value, default) -> dict:
        if not isinstance(value, dict) or not isinstance(default, dict):
            return {}
        return {key: copy.deepcopy(value[key]) for key in self._allowed_fields(section)
                if key in value and value[key] != default.get(key)}

    def _update_overrides(
        self,
        section: str,
        resolved_values: dict[str, Any],
        owned: dict[tuple[str, str], _OwnedItem],
        extension_overrides: dict,
    ) -> None:
        for (item_section, item_id), item in owned.items():
            if item_section != section or item_id not in resolved_values:
                continue  # Bulk omission is not a plugin deletion or model reset.
            fields = self._field_differences(section, resolved_values[item_id], item.value)
            values = extension_overrides.setdefault(item.owner, {"values": {}})["values"].setdefault(section, {})
            if fields:
                values[item_id] = fields
            else:
                values.pop(item_id, None)


def preview_override_migrations(stores: Iterable[LayeredJsonConfig]) -> list[dict]:
    """Preview a group of explicitly supplied override files and resource layers."""
    return [entry for store in stores for entry in store.preview_migration()]
