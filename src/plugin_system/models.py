"""Strongly typed contracts for installable plugin packages."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath


_PLUGIN_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_RESOURCE_PREFIX_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


@dataclass(frozen=True)
class PluginRevision:
    """One immutable, content-addressed plugin checkout."""

    commit: str
    content_sha256: str
    checkout_path: str
    requested_ref: str

    @property
    def resolved_commit(self) -> str:
        return self.commit


@dataclass(frozen=True)
class PluginLockRecord:
    """Desired plugin package state persisted in plugins.lock.json."""

    plugin_id: str
    source: str
    source_kind: str
    trust: str
    subdirectory: str
    active_revision: PluginRevision
    resource_prefix: str = ""
    resource_prefix_override: str | None = None
    history: tuple[PluginRevision, ...] = ()
    pending_action: str | None = None

    @property
    def source_trust(self) -> str:
        return self.trust

    @property
    def pending_remove(self) -> bool:
        return self.pending_action == "remove"


def validate_plugin_id(plugin_id: str) -> str:
    normalized = str(plugin_id).strip()
    if len(normalized) > 128 or not _PLUGIN_ID_RE.fullmatch(normalized):
        raise ValueError(f"invalid plugin id: {plugin_id}")
    return normalized


def validate_plugin_ref(ref: str) -> str:
    normalized = str(ref).strip()
    if (
        not normalized
        or len(normalized) > 512
        or any(
            ord(character) < 32 or ord(character) == 127
            for character in normalized
        )
    ):
        raise ValueError("invalid Git ref")
    return normalized


def validate_resource_prefix(
    resource_prefix: str,
    *,
    allow_empty: bool = True,
) -> str:
    """Normalize a user-visible resource prefix without rewriting resource IDs."""
    normalized = str(resource_prefix).strip()
    if not normalized and allow_empty:
        return ""
    if len(normalized) > 128 or not _RESOURCE_PREFIX_RE.fullmatch(normalized):
        raise ValueError(f"invalid resource prefix: {resource_prefix}")
    return normalized


def validate_plugin_subdirectory(subdirectory: str) -> str:
    raw = str(subdirectory).strip().replace("\\", "/")
    if raw in {"", "."}:
        return ""
    path = PurePosixPath(raw)
    if path.is_absolute() or any(
        part in {"", ".", ".."} for part in path.parts
    ):
        raise ValueError(
            f"plugin subdirectory must be a safe relative path: {subdirectory}"
        )
    return path.as_posix()
