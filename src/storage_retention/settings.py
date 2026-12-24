"""Durable switches for automatic archive and deletion; everything defaults to off."""
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

MIN_DAYS = 1
MAX_DAYS = 3650


GROUPS = ("workflow", "chat")


@dataclass(frozen=True)
class StorageSettings:
    workflow_auto_archive: bool = False
    workflow_archive_days: int = 7
    workflow_auto_delete: bool = False
    workflow_delete_days: int = 30
    chat_auto_archive: bool = False
    chat_archive_days: int = 7
    chat_auto_delete: bool = False
    chat_delete_days: int = 30

    def to_dict(self) -> dict:
        return asdict(self)

    def group(self, name: str) -> tuple[bool, int, bool, int]:
        """``(auto archive, archive days, auto delete, delete days)`` of one group."""
        return (getattr(self, f"{name}_auto_archive"), getattr(self, f"{name}_archive_days"),
                getattr(self, f"{name}_auto_delete"), getattr(self, f"{name}_delete_days"))

    @property
    def enabled(self) -> bool:
        return any(archive or delete for archive, _a, delete, _d in map(self.group, GROUPS))


def parse_storage_settings(raw: dict) -> StorageSettings:
    if not isinstance(raw, dict) or set(raw) - StorageSettings.__dataclass_fields__.keys():
        raise ValueError("存储配置包含未知字段")
    values = {**StorageSettings().to_dict(), **raw}
    for group in GROUPS:
        archive, delete = f"{group}_auto_archive", f"{group}_auto_delete"
        archive_days, delete_days = f"{group}_archive_days", f"{group}_delete_days"
        if type(values[archive]) is not bool or type(values[delete]) is not bool:
            raise ValueError("存储开关必须是布尔值")
        for key in (archive_days, delete_days):
            if type(values[key]) is not int or not MIN_DAYS <= values[key] <= MAX_DAYS:
                raise ValueError(f"天数必须为 {MIN_DAYS} 至 {MAX_DAYS} 的整数")
        if values[archive] and values[delete] and values[delete_days] <= values[archive_days]:
            raise ValueError("同时开启自动归档和自动删除时，删除天数必须大于归档天数")
    return StorageSettings(**values)


class StorageSettingsStore:
    def __init__(self, path: Path | None = None):
        self.path = path
        self._settings = None
        self.read_error = False

    def load(self) -> StorageSettings:
        if self._settings is not None:
            return self._settings
        if self.path is None or not self.path.exists():
            return StorageSettings()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._settings = parse_storage_settings(raw["settings"])
        except (OSError, ValueError, KeyError, TypeError):
            # An unreadable file never turns automation on.
            self.read_error = True
            return StorageSettings()
        return self._settings

    def save(self, settings: StorageSettings) -> None:
        settings = parse_storage_settings(settings.to_dict())
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(prefix=".storage-settings-", dir=self.path.parent)
            try:
                with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                    json.dump({"version": 1, "settings": settings.to_dict()}, handle)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(name, self.path)
            finally:
                Path(name).unlink(missing_ok=True)
        self._settings = settings
        self.read_error = False
