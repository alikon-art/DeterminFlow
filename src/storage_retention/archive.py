"""Pack, restore and delete one storage unit.

A unit is packed into ``<archive_dir>/<YYYY-MM>/<unit_id>.tar.gz``. The first
member is ``manifest.json``; every other member keeps its path relative to the
data directory. ``<unit_id>.meta.json`` next to the package repeats the
manifest so a listing never opens packages; it is rebuilt from the package
when missing.

The package is durably in place before any source is removed, so a crash
leaves the sources, the package, or both, never neither. A later run carries
the members that are already gone over from the earlier package.

Archiving leaves checkpoint threads and session workspaces alone: a restored
unit is complete again. They are removed when the unit is deleted. Images
returned by tools are neither packed nor kept.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import tarfile
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agent.session_catalog import _TERMINAL_STATUSES
from src.session_index.journal import (
    PendingJournal, atomic_write_json, durable_mkdir, fsync_directory, maintenance_lock,
)
from src.storage_retention.units import (
    TASK_TERMINAL_STATUSES, StorageUnit, parse_timestamp, task_last_active, task_session_ids,
)

logger = logging.getLogger(__name__)

ARCHIVE_SUFFIX = ".tar.gz"
META_SUFFIX = ".meta.json"
MANIFEST_NAME = "manifest.json"
TASK_SIDECAR_SUFFIXES = (".meter.json", ".memory-grant.json")
_BUCKET_PATTERN = re.compile(r"^\d{4}-\d{2}$")
_UNIT_ID_PATTERN = re.compile(r"^[a-z]+(\.[A-Za-z0-9_-]+){1,2}$")
_MEMBER_PATTERN = re.compile(
    r"^(sessions/[A-Za-z0-9_-]+\.json"
    r"|workflows/[A-Za-z0-9_-]+/tasks/[A-Za-z0-9_-]+(\.meter|\.memory-grant)?\.json)$"
)
_SUMMARY_KEYS = ("unit_id", "kind", "title", "workflow_id", "task_id", "root_session_id", "last_active_at",
                 "archived_at", "session_count", "task_count", "original_bytes")


class UnitChanged(RuntimeError):
    """The unit is no longer what discovery saw; it stays in place this run."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class ArchiveCorrupt(RuntimeError):
    """A package cannot be read back safely; nothing was written from it."""


def checkpoint_threads(session_data: dict[str, Any]) -> set[str]:
    reference = session_data.get("session_checkpoint")
    if not isinstance(reference, dict):
        return set()
    threads = {reference.get("thread_id")}
    branches = reference.get("branches")
    if isinstance(branches, dict):
        threads.update(item.get("thread_id") for item in branches.values() if isinstance(item, dict))
    return {thread for thread in threads if isinstance(thread, str) and thread}


def find_archive(archive_dir: Path, unit_id: str) -> Path | None:
    if not _UNIT_ID_PATTERN.fullmatch(unit_id):
        return None
    try:
        buckets = sorted(archive_dir.iterdir(), reverse=True)
    except FileNotFoundError:
        return None
    for bucket in buckets:
        if not _BUCKET_PATTERN.fullmatch(bucket.name) or bucket.is_symlink() or not bucket.is_dir():
            continue
        package = bucket / f"{unit_id}{ARCHIVE_SUFFIX}"
        if package.is_file() and not package.is_symlink():
            return package
    return None


def _meta_path(package: Path) -> Path:
    return package.with_name(package.name[: -len(ARCHIVE_SUFFIX)] + META_SUFFIX)


def read_package(package: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Return the manifest and every member's bytes, rejecting unsafe names."""
    contents: dict[str, bytes] = {}
    manifest: dict[str, Any] | None = None
    try:
        with tarfile.open(package, "r:gz") as archive:
            for member in archive:
                if not member.isfile():
                    raise ArchiveCorrupt(f"unexpected entry type: {member.name}")
                handle = archive.extractfile(member)
                raw = handle.read() if handle is not None else b""
                if member.name == MANIFEST_NAME:
                    manifest = json.loads(raw.decode("utf-8"))
                elif _MEMBER_PATTERN.fullmatch(member.name):
                    contents[member.name] = raw
                else:
                    raise ArchiveCorrupt(f"unexpected member: {member.name}")
    except (OSError, EOFError, tarfile.TarError, UnicodeError, ValueError) as exc:
        raise ArchiveCorrupt(f"{package.name}: {type(exc).__name__}") from exc
    if not isinstance(manifest, dict):
        raise ArchiveCorrupt(f"{package.name}: manifest is missing")
    return manifest, contents


def _write_package(target: Path, manifest: dict[str, Any], contents: dict[str, bytes], stamp: int) -> None:
    temporary = target.with_name(target.name + ".tmp")
    members = [(MANIFEST_NAME, json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode("utf-8"))]
    members.extend(sorted(contents.items()))
    with open(temporary, "wb") as handle:
        with tarfile.open(fileobj=handle, mode="w:gz") as archive:
            for name, raw in members:
                info = tarfile.TarInfo(name)
                info.size = len(raw)
                info.mtime = stamp
                info.mode = 0o600
                archive.addfile(info, io.BytesIO(raw))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    fsync_directory(target.parent)


def _write_meta(package: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    meta = {**{key: manifest.get(key) for key in _SUMMARY_KEYS}, "archive_bytes": package.stat().st_size}
    atomic_write_json(_meta_path(package), meta)
    return meta


def _task_count(contents: dict[str, bytes]) -> int:
    return sum(name.startswith("workflows/") and not name.endswith(TASK_SIDECAR_SUFFIXES) for name in contents)


def archive_unit(unit: StorageUnit, *, data_dir: Path, archive_dir: Path,
                 cutoff: datetime | None, now: datetime, pack: bool = True) -> dict[str, Any]:
    """Move a unit's sources into its package, or only remove them (``pack=False``).

    Every member is read again under its source lock. A unit that became
    active, changed its members or cannot be read raises ``UnitChanged`` and
    nothing is removed. Returns the manifest, which names the checkpoint
    threads and sub-session workspaces a later deletion has to clear.
    """
    from src.core.tool_images import remove_session_images
    from src.session_index.sync import remove_source

    data_dir = Path(data_dir).resolve()
    archive_dir = Path(archive_dir)
    sessions_dir = data_dir / "sessions"
    journal = PendingJournal(data_dir)
    session_paths = {session_id: sessions_dir / f"{session_id}.json" for session_id in unit.session_ids}
    task_paths = unit.task_paths
    lock_paths = sorted([*session_paths.values(), *task_paths])

    def relative(path: Path) -> str:
        return path.resolve().relative_to(data_dir).as_posix()

    with maintenance_lock(data_dir), ExitStack() as stack:
        for path in lock_paths:
            stack.enter_context(journal.source_lock(path))
        contents: dict[str, bytes] = {}
        sidecars: list[Path] = []
        threads: set[str] = set()
        sub_sessions: list[str] = []
        present: list[str] = []
        last_active = None
        task_status = None
        for task_path in task_paths:
            try:
                raw = task_path.read_bytes()
                task = json.loads(raw.decode("utf-8"))
                modified = task_path.stat().st_mtime
            except FileNotFoundError as exc:
                raise UnitChanged("task_missing") from exc
            except (OSError, UnicodeError, ValueError) as exc:
                raise UnitChanged("task_unreadable") from exc
            if not isinstance(task, dict):
                raise UnitChanged("task_unreadable")
            task_status = task.get("status")
            if task_status not in TASK_TERMINAL_STATUSES:
                raise UnitChanged("task_active")
            task_time = task_last_active(task)
            if task_time is None:
                raise UnitChanged("timestamp_unknown")
            # A restored Workflow unit keeps its timestamps; its fresh file keeps it in place.
            if cutoff is not None and (task_time > cutoff
                                       or (unit.kind == "workflow" and modified > cutoff.timestamp())):
                raise UnitChanged("retained")
            last_active = task_time if last_active is None else max(last_active, task_time)
            try:
                referenced = task_session_ids(task)
            except ValueError as exc:
                raise UnitChanged("task_unreadable") from exc
            if any(session_id not in session_paths and (sessions_dir / f"{session_id}.json").exists()
                   for session_id in referenced):
                raise UnitChanged("members_changed")
            contents[relative(task_path)] = raw
            for suffix in TASK_SIDECAR_SUFFIXES:
                sidecar = task_path.with_name(f"{task_path.stem}{suffix}")
                if sidecar.is_file() and not sidecar.is_symlink():
                    contents[relative(sidecar)] = sidecar.read_bytes()
                    sidecars.append(sidecar)
        for session_id, path in session_paths.items():
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                continue
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeError, ValueError) as exc:
                raise UnitChanged("session_unreadable") from exc
            if not isinstance(data, dict):
                raise UnitChanged("session_unreadable")
            updated = parse_timestamp(data.get("updated_at"))
            if updated is None:
                raise UnitChanged("timestamp_unknown")
            if cutoff is not None and updated > cutoff:
                raise UnitChanged("retained")
            if unit.kind == "workflow" and not task_paths and data.get("status") not in _TERMINAL_STATUSES:
                raise UnitChanged("not_terminal")
            contents[relative(path)] = raw
            present.append(session_id)
            threads |= checkpoint_threads(data)
            if data.get("session_type", "sub") == "sub":
                sub_sessions.append(session_id)
            last_active = updated if last_active is None else max(last_active, updated)
        if not contents or last_active is None:
            raise UnitChanged("empty")
        if unit.root_session_id and unit.root_session_id not in present:
            raise UnitChanged("members_changed")

        manifest = {
            "version": 1, "unit_id": unit.unit_id, "kind": unit.kind, "title": unit.title,
            "workflow_id": unit.workflow_id, "task_id": unit.task_id,
            "task_status": task_status if unit.kind == "workflow" else None,
            "root_session_id": unit.root_session_id, "task_count": _task_count(contents),
            "last_active_at": last_active.isoformat(), "archived_at": now.isoformat(),
            "session_ids": sorted(present), "session_count": len(present),
            "sub_session_ids": sorted(sub_sessions), "checkpoint_threads": sorted(threads),
            "original_bytes": sum(len(raw) for raw in contents.values()),
        }
        package = None
        if pack:
            package = find_archive(archive_dir, unit.unit_id)
            if package is not None:
                # An interrupted earlier run already removed some sources.
                earlier, carried = read_package(package)
                for name, raw in carried.items():
                    if name not in contents and not (data_dir / name).exists():
                        contents[name] = raw
                for key in ("session_ids", "sub_session_ids", "checkpoint_threads"):
                    manifest[key] = sorted({*manifest[key], *(earlier.get(key) or [])})
                manifest["session_count"] = len(manifest["session_ids"])
                manifest["original_bytes"] = sum(len(raw) for raw in contents.values())
                manifest["task_count"] = _task_count(contents)
                if unit.kind == "workflow" and not task_paths:
                    # The Task itself went into the earlier package; keep how it was described.
                    for key in ("title", "task_status"):
                        manifest[key] = earlier.get(key) or manifest[key]
            else:
                bucket = archive_dir / now.strftime("%Y-%m")
                durable_mkdir(bucket)
                package = bucket / f"{unit.unit_id}{ARCHIVE_SUFFIX}"
            manifest["members"] = sorted(contents)
            _write_package(package, manifest, contents, int(now.timestamp()))

        # Images are not packed; they go while the conversation is still on disk, for the same reason.
        for session_id in manifest["session_ids"]:
            remove_session_images(session_id, data_dir=data_dir)
        # The conversation itself goes last: an interrupted run leaves it on disk,
        # so the next pass finds the unit again and finishes it.
        for session_id in present:
            if session_id != unit.root_session_id:
                remove_source("session", session_paths[session_id], data_dir=data_dir)
        for sidecar in sidecars:
            sidecar.unlink(missing_ok=True)
        for task_path in task_paths:
            remove_source("task", task_path, data_dir=data_dir)
        if unit.root_session_id:
            remove_source("session", session_paths[unit.root_session_id], data_dir=data_dir)
        if package is not None:
            _write_meta(package, manifest)
    return manifest


def restore_unit(unit_id: str, *, data_dir: Path, archive_dir: Path,
                 now: datetime | None = None) -> dict[str, Any]:
    """Put every member back at its original path and drop the package.

    Refuses when any target already exists. A restored unit stays out of the
    next pass: a Workflow unit through the fresh modification time of its
    files, a conversation because restoring counts as its latest activity.
    """
    from src.session_index.sync import _get_default_store, index_enabled, sync_source

    data_dir = Path(data_dir).resolve()
    package = find_archive(Path(archive_dir), unit_id)
    if package is None:
        raise LookupError(unit_id)
    manifest, contents = read_package(package)
    root_member = f"sessions/{manifest.get('root_session_id')}.json"
    if manifest.get("kind") == "chat" and root_member in contents:
        try:
            root = json.loads(contents[root_member].decode("utf-8"))
            root["updated_at"] = (now or datetime.now(timezone.utc)).isoformat()
        except (UnicodeError, ValueError, TypeError) as exc:
            raise ArchiveCorrupt(f"{package.name}: conversation is unreadable") from exc
        contents[root_member] = json.dumps(root, ensure_ascii=False).encode("utf-8")
    # Sessions first: a Task never reappears before the sessions it names.
    ordered = sorted(contents, key=lambda name: (not name.startswith("sessions/"), name))
    with maintenance_lock(data_dir):
        for name in ordered:
            if (data_dir / name).exists():
                raise FileExistsError(name)
        for name in ordered:
            target = data_dir / name
            durable_mkdir(target.parent)
            temporary = target.with_name(target.name + ".restore.tmp")
            with open(temporary, "wb") as handle:
                handle.write(contents[name])
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, target)
            fsync_directory(target.parent)
        store = _get_default_store(data_dir) if index_enabled() else None
        if store is not None:
            for name in ordered:
                if name.endswith((".meter.json", ".memory-grant.json")):
                    continue
                kind = "session" if name.startswith("sessions/") else "task"
                try:
                    sync_source(kind, data_dir / name, store=store, data_dir=data_dir)
                except Exception as exc:
                    logger.warning("Restored source is not indexed yet: source=%s error=%s",
                                   name, type(exc).__name__)
        _remove_package(package)
    return manifest


def delete_archived_unit(unit_id: str, *, archive_dir: Path) -> dict[str, Any]:
    """Delete a package for good; returns its manifest for the follow-up cleanup."""
    package = find_archive(Path(archive_dir), unit_id)
    if package is None:
        raise LookupError(unit_id)
    try:
        manifest, _contents = read_package(package)
    except ArchiveCorrupt:
        logger.warning("Deleting an unreadable archive package: %s", package.name)
        manifest = {"unit_id": unit_id}
    _remove_package(package)
    return manifest


def _remove_package(package: Path) -> None:
    package.unlink(missing_ok=True)
    _meta_path(package).unlink(missing_ok=True)
    try:
        fsync_directory(package.parent)
        package.parent.rmdir()
    except OSError:
        pass


def list_archives(archive_dir: Path) -> list[dict[str, Any]]:
    """Summaries of every archived unit, most recently archived first."""
    entries: list[dict[str, Any]] = []
    try:
        buckets = sorted(Path(archive_dir).iterdir())
    except FileNotFoundError:
        return entries
    for bucket in buckets:
        if not _BUCKET_PATTERN.fullmatch(bucket.name) or bucket.is_symlink() or not bucket.is_dir():
            continue
        for package in sorted(bucket.glob(f"*{ARCHIVE_SUFFIX}")):
            if package.is_symlink() or not package.is_file():
                continue
            try:
                meta = json.loads(_meta_path(package).read_text(encoding="utf-8"))
                if not isinstance(meta, dict) or not meta.get("unit_id"):
                    raise ValueError("meta is incomplete")
            except (OSError, UnicodeError, ValueError):
                try:
                    meta = _write_meta(package, read_package(package)[0])
                except (ArchiveCorrupt, OSError):
                    logger.warning("Archive package is unreadable and stays unlisted: %s", package.name)
                    continue
            entries.append(meta)
    entries.sort(key=lambda meta: (str(meta.get("archived_at") or ""), str(meta.get("unit_id"))), reverse=True)
    return entries
