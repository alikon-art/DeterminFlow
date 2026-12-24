"""Find the storage units that are inactive and safe to archive or delete.

A unit is what gets archived, restored and deleted as one piece. A Workflow
unit is one Task with every Session it owns: its Workflow Main and the node,
attempt and child sessions. Sessions whose Task file no longer exists are
grouped by ``(workflow_id, task_id)`` into a unit without a Task. A chat unit
is one interactive main conversation with its descendants and the Tasks that
hang off it; such a Task never forms a unit of its own.

Discovery only nominates. The archive step reads every member again under its
source lock before anything is moved.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Iterable

from src.agent.session_catalog import _COLD_CONVERSATION_PROFILES, _TERMINAL_STATUSES, SessionMetadata
from src.workflow.task_files import is_task_sidecar_name

TASK_TERMINAL_STATUSES = frozenset({"completed", "failed", "stopped", "cancelled"})
SAFE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]+$")
# A missing Task file means the Task history is already gone; its terminal
# sessions no longer wait for it.
TASK_ALLOWS_HISTORY_PRUNE = frozenset({"ok", "task_missing", "no_task"})
_LINEAGE_KEYS = ("root_session_id", "source_session_id")


class StorageRetentionError(RuntimeError):
    """The run cannot start safely; nothing has been moved or deleted."""


@dataclass(frozen=True)
class StorageUnit:
    unit_id: str
    kind: str
    title: str
    workflow_id: str
    task_id: str
    task_path: Path | None
    session_ids: tuple[str, ...]
    last_active_at: datetime
    # Chat units only: the conversation and the Task files that follow it.
    root_session_id: str = ""
    attached_tasks: tuple[Path, ...] = ()

    @property
    def task_paths(self) -> tuple[Path, ...]:
        return (self.task_path,) if self.task_path is not None else self.attached_tasks


@dataclass(frozen=True)
class TaskHeader:
    """The few Task fields discovery needs before it decides to read a whole Task."""
    workflow_id: str
    task_id: str
    path: Path
    main_session_id: str
    status: str
    last_active_at: datetime | None
    session_ids: frozenset[str]


def workflow_unit_id(workflow_id: str, task_id: str) -> str:
    # Identifiers never contain a dot, so the pair stays unambiguous.
    return f"wf.{workflow_id}.{task_id}"


def chat_unit_id(root_session_id: str) -> str:
    return f"chat.{root_session_id}"


def parse_timestamp(value: Any) -> datetime | None:
    """Parse the ISO 8601 strings sessions and Tasks persist; unknown stays None."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def inspect_task_ref(workflow_id: str | None, task_id: str | None, *,
                     workflows_dir: Path) -> tuple[str, dict[str, Any] | None]:
    """Read a Task file; the persisted Task status is authoritative.

    Returns ``("ok", task)`` for a terminal Task, ``("task_missing", None)`` or
    ``("no_task", None)`` when no Task can be consulted, and a protection
    reason otherwise.
    """
    if not workflow_id or not task_id:
        return "no_task", None
    if not SAFE_ID_PATTERN.fullmatch(workflow_id) or not SAFE_ID_PATTERN.fullmatch(task_id):
        return "task_ref_invalid", None
    task_file = workflows_dir / workflow_id / "tasks" / f"{task_id}.json"
    try:
        task_data = json.loads(task_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "task_missing", None
    except (OSError, UnicodeError, TypeError, ValueError):
        return "task_unreadable", None
    if not isinstance(task_data, dict):
        return "task_unreadable", None
    if task_data.get("status") not in TASK_TERMINAL_STATUSES:
        return "task_active", task_data
    return "ok", task_data


def inspect_task(metadata: SessionMetadata, *, workflows_dir: Path) -> tuple[str, dict[str, Any] | None]:
    return inspect_task_ref(metadata.workflow_id, metadata.task_id, workflows_dir=workflows_dir)


def task_last_active(task: dict[str, Any]) -> datetime | None:
    times = [parsed for key in ("updated_at", "completed_at")
             if (parsed := parse_timestamp(task.get(key))) is not None]
    return max(times) if times else None


def task_session_ids(task: dict[str, Any]) -> set[str]:
    """Every Session a Task names; a malformed Task raises ValueError."""
    from src.session_index.references import task_reference_sets

    return {reference["session_id"]
            for references in task_reference_sets(task).values() for reference in references}


def cron_session_ids(cron_path: Path) -> frozenset[str]:
    """Sessions held by Cron result receipts; an unreadable file aborts the run."""
    from src.session_index.references import cron_references

    try:
        data = json.loads(cron_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return frozenset()
    except (OSError, UnicodeError, ValueError) as exc:
        raise StorageRetentionError(f"cron jobs file is unreadable: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise StorageRetentionError("cron jobs file is not an object")
    try:
        references = cron_references(data)
    except ValueError as exc:
        raise StorageRetentionError(f"cron jobs file is invalid: {exc}") from exc
    return frozenset(reference["session_id"] for reference in references)


def lineage_pairs(entries: Iterable[SessionMetadata]) -> list[tuple[str, str]]:
    """``(session, checkpoint ancestor)`` for every recorded fork relation."""
    pairs = []
    for metadata in entries:
        for key in _LINEAGE_KEYS:
            value = metadata.checkpoint_origin.get(key)
            if isinstance(value, str) and value and value != metadata.session_id:
                pairs.append((metadata.session_id, value))
    return pairs


def _iter_task_files(workflows_dir: Path):
    try:
        workflow_dirs = sorted(workflows_dir.iterdir())
    except FileNotFoundError:
        return
    for workflow_dir in workflow_dirs:
        tasks_dir = workflow_dir / "tasks"
        if workflow_dir.is_symlink() or tasks_dir.is_symlink() or not tasks_dir.is_dir():
            continue
        for task_file in sorted(tasks_dir.glob("*.json")):
            if task_file.is_symlink() or not task_file.is_file() or is_task_sidecar_name(task_file.name):
                continue
            yield workflow_dir.name, task_file


def discover_workflow_units(
    entries: list[SessionMetadata],
    *,
    workflows_dir: Path,
    sessions_dir: Path,
    cutoff: datetime,
    cron_ids: frozenset[str] = frozenset(),
) -> tuple[list[StorageUnit], Counter]:
    """Return the Workflow units last active at or before ``cutoff``, oldest first.

    The counter records why every other unit stays in place.
    """
    by_id = {metadata.session_id: metadata for metadata in entries}
    by_task: dict[tuple[str, str], set[str]] = defaultdict(set)
    for metadata in entries:
        if metadata.runtime_scope == "workflow" and metadata.workflow_id and metadata.task_id:
            by_task[(metadata.workflow_id, metadata.task_id)].add(metadata.session_id)
    pairs = lineage_pairs(entries)
    cutoff_seconds = cutoff.timestamp()
    units: list[StorageUnit] = []
    skipped: Counter = Counter()

    def protection(members: set[str]) -> str | None:
        if members & cron_ids:
            return "cron_reference"
        if any((child in members) != (ancestor in members) for child, ancestor in pairs):
            return "checkpoint_lineage"
        return None

    def members_last_active(members: set[str]) -> datetime | None:
        times = [parse_timestamp(by_id[session_id].updated_at) for session_id in members]
        if any(value is None for value in times):
            return None
        return max(times) if times else None

    seen: set[tuple[str, str]] = set()
    for workflow_id, task_file in _iter_task_files(workflows_dir):
        task_id = task_file.stem
        key = (workflow_id, task_id)
        seen.add(key)
        if not SAFE_ID_PATTERN.fullmatch(workflow_id) or not SAFE_ID_PATTERN.fullmatch(task_id):
            skipped["task_ref_invalid"] += 1
            continue
        try:
            if task_file.stat().st_mtime > cutoff_seconds:
                skipped["retained"] += 1
                continue
        except OSError:
            skipped["task_unreadable"] += 1
            continue
        reason, task = inspect_task_ref(workflow_id, task_id, workflows_dir=workflows_dir)
        if reason != "ok" or task is None:
            skipped[reason] += 1
            continue
        try:
            referenced = task_session_ids(task)
        except ValueError:
            skipped["task_unreadable"] += 1
            continue
        main = by_id.get(task.get("main_session_id") or "")
        if main is not None and main.runtime_scope != "workflow":
            # The Task hangs off a chat conversation and follows that unit.
            skipped["chat_attached"] += 1
            continue
        members = set(by_task.get(key, ()))
        members.update(
            session_id for session_id in referenced
            if (metadata := by_id.get(session_id)) is not None
            and metadata.runtime_scope == "workflow"
            and (metadata.workflow_id, metadata.task_id) in {key, (workflow_id, None), (None, None)}
        )
        task_time = task_last_active(task)
        session_time = members_last_active(members)
        if task_time is None or (members and session_time is None):
            skipped["timestamp_unknown"] += 1
            continue
        last_active = max(task_time, session_time) if session_time else task_time
        if last_active > cutoff:
            skipped["retained"] += 1
            continue
        if (blocked := protection(members)) is not None:
            skipped[blocked] += 1
            continue
        title = task.get("name") if isinstance(task.get("name"), str) and task.get("name") else task_id
        units.append(StorageUnit(
            unit_id=workflow_unit_id(workflow_id, task_id), kind="workflow", title=title,
            workflow_id=workflow_id, task_id=task_id, task_path=task_file,
            session_ids=tuple(sorted(members)), last_active_at=last_active,
        ))

    for key, members in sorted(by_task.items()):
        if key in seen:
            continue
        workflow_id, task_id = key
        if not SAFE_ID_PATTERN.fullmatch(workflow_id) or not SAFE_ID_PATTERN.fullmatch(task_id):
            skipped["task_ref_invalid"] += 1
            continue
        if any(by_id[session_id].persisted_status not in _TERMINAL_STATUSES for session_id in members):
            skipped["not_terminal"] += 1
            continue
        last_active = members_last_active(members)
        if last_active is None:
            skipped["timestamp_unknown"] += 1
            continue
        if last_active > cutoff or _newest_mtime(sessions_dir, members) > cutoff_seconds:
            skipped["retained"] += 1
            continue
        if (blocked := protection(members)) is not None:
            skipped[blocked] += 1
            continue
        units.append(StorageUnit(
            unit_id=workflow_unit_id(workflow_id, task_id), kind="workflow",
            title=f"{workflow_id}/{task_id}", workflow_id=workflow_id, task_id=task_id,
            task_path=None, session_ids=tuple(sorted(members)), last_active_at=last_active,
        ))

    units.sort(key=lambda unit: (unit.last_active_at, unit.unit_id))
    return units, skipped


def _newest_mtime(sessions_dir: Path, session_ids: Iterable[str]) -> float:
    """A restored unit keeps old timestamps; its fresh files keep it in place."""
    newest = 0.0
    for session_id in session_ids:
        try:
            newest = max(newest, (sessions_dir / f"{session_id}.json").stat().st_mtime)
        except OSError:
            continue
    return newest


class TaskHeaders:
    """Task headers that are read again only when a Task file changes."""

    def __init__(self) -> None:
        self._cache: dict[Path, tuple[tuple[int, int], TaskHeader | None]] = {}

    def scan(self, workflows_dir: Path) -> list[TaskHeader]:
        cache: dict[Path, tuple[tuple[int, int], TaskHeader | None]] = {}
        for workflow_id, task_file in _iter_task_files(workflows_dir):
            try:
                stat = task_file.stat()
            except OSError:
                continue
            stamp = (stat.st_mtime_ns, stat.st_size)
            cached = self._cache.get(task_file)
            cache[task_file] = cached if cached is not None and cached[0] == stamp else (
                stamp, _read_task_header(workflow_id, task_file))
        self._cache = cache
        return [header for _stamp, header in cache.values() if header is not None]


def _read_task_header(workflow_id: str, task_file: Path) -> TaskHeader | None:
    try:
        task = json.loads(task_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return None
    if not isinstance(task, dict):
        return None
    main = task.get("main_session_id")
    try:
        session_ids = frozenset(task_session_ids(task))
    except ValueError:
        session_ids = frozenset({main}) if isinstance(main, str) and main else frozenset()
    return TaskHeader(
        workflow_id=workflow_id, task_id=task_file.stem, path=task_file,
        main_session_id=main if isinstance(main, str) else "",
        status=str(task.get("status") or ""), last_active_at=task_last_active(task),
        session_ids=session_ids,
    )


def is_chat_root(metadata: SessionMetadata) -> bool:
    """An interactive main conversation Core owns; plugin-owned sessions are left alone."""
    return (metadata.session_type == "main" and metadata.runtime_scope == "interactive"
            and metadata.lifecycle_profile not in _COLD_CONVERSATION_PROFILES
            and not metadata.resource_owner)


def discover_chat_units(
    entries: list[SessionMetadata],
    *,
    task_headers: Iterable[TaskHeader],
    cutoff: datetime,
    cron_ids: frozenset[str] = frozenset(),
    pinned: Collection[str] = frozenset(),
    target_root_id: str | None = None,
) -> tuple[list[StorageUnit], Counter]:
    """Return the conversations last active at or before ``cutoff``, oldest first.

    A pinned conversation stays. With ``target_root_id`` only that
    conversation is judged, still against every entry, so its sub-sessions,
    Tasks and fork relations count as in a full pass; the counter then names
    the one reason it stays. Whether a member is busy in memory is not visible
    here; the caller checks that right before it moves a unit.
    """
    by_id = {metadata.session_id: metadata for metadata in entries}
    children: dict[str, list[str]] = defaultdict(list)
    by_task: dict[tuple[str, str], list[str]] = defaultdict(list)
    for metadata in entries:
        if metadata.parent_id:
            children[metadata.parent_id].append(metadata.session_id)
        if metadata.workflow_id and metadata.task_id:
            by_task[(metadata.workflow_id, metadata.task_id)].append(metadata.session_id)
    headers = {(header.workflow_id, header.task_id): header for header in task_headers}
    by_main: dict[str, list[TaskHeader]] = defaultdict(list)
    for header in headers.values():
        if header.main_session_id:
            by_main[header.main_session_id].append(header)
    pairs = lineage_pairs(entries)

    def tree(start: Iterable[str], members: set[str]) -> None:
        pending = [session_id for session_id in start if session_id in by_id]
        while pending:
            current = pending.pop()
            if current not in members:
                members.add(current)
                pending.extend(children.get(current, ()))

    units: list[StorageUnit] = []
    skipped: Counter = Counter()
    roots = sorted((metadata for metadata in entries if is_chat_root(metadata)),
                   key=lambda metadata: metadata.session_id)
    if target_root_id is not None:
        roots = [metadata for metadata in roots if metadata.session_id == target_root_id]
        if not roots:
            skipped["not_chat_root"] += 1
    for root in roots:
        if root.session_id in pinned:
            skipped["pinned"] += 1
            continue
        members: set[str] = set()
        tree([root.session_id], members)
        attached: dict[tuple[str, str], TaskHeader] = {}
        grown = True
        while grown:
            # A Task started by any member follows the conversation, with its own sessions.
            grown = False
            for session_id in list(members):
                for header in by_main.get(session_id, ()):
                    key = (header.workflow_id, header.task_id)
                    if key not in attached:
                        attached[key] = header
                        tree(by_task.get(key, ()), members)
                        grown = True
        if not all(SAFE_ID_PATTERN.fullmatch(value)
                   for value in (root.session_id, *(part for key in attached for part in key))):
            skipped["task_ref_invalid"] += 1
            continue
        if any(header.status not in TASK_TERMINAL_STATUSES for header in attached.values()):
            skipped["task_active"] += 1
            continue
        if any((key := (by_id[session_id].workflow_id, by_id[session_id].task_id)) in headers
               and key not in attached for session_id in members):
            # A member belongs to a Task that is not part of this conversation.
            skipped["foreign_task"] += 1
            continue
        times = [parse_timestamp(by_id[session_id].updated_at) for session_id in members]
        times.extend(header.last_active_at for header in attached.values())
        if any(value is None for value in times):
            skipped["timestamp_unknown"] += 1
            continue
        last_active = max(times)
        if last_active > cutoff:
            skipped["retained"] += 1
            continue
        if members & cron_ids:
            skipped["cron_reference"] += 1
            continue
        if any((child in members) != (ancestor in members) for child, ancestor in pairs):
            skipped["checkpoint_lineage"] += 1
            continue
        units.append(StorageUnit(
            unit_id=chat_unit_id(root.session_id), kind="chat", title=root.task.strip() or "新会话",
            workflow_id="", task_id="", task_path=None, session_ids=tuple(sorted(members)),
            last_active_at=last_active, root_session_id=root.session_id,
            attached_tasks=tuple(sorted(header.path for header in attached.values())),
        ))
    units.sort(key=lambda unit: (unit.last_active_at, unit.unit_id))
    return units, skipped
