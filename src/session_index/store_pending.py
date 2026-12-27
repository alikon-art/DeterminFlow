"""Bounded read-only visibility of minimal journal intents, never source JSON."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Callable


SOURCE_KINDS = frozenset({"session", "task", "cron"})
PENDING_PROBE_LIMIT = 128
PENDING_INTENT_MAX_BYTES = 8192
_PLAIN_SESSION_PATH = re.compile(r"sessions/[^/\0]+\.json")


def pending_directory(data_dir: Path) -> Path:
    directory = data_dir / ".session-index/pending"
    if not directory.resolve().is_relative_to(data_dir):
        raise ValueError("pending directory escapes the durable data root")
    return directory


def source_is_pending(data_dir: Path, relative_path: str) -> bool:
    """The journal's stable path hash permits one metadata-only existence check.

    Unverifiable paths/permissions count as pending. This function never opens
    a Session, Task or Cron source and creates no lock or directory.
    """
    try:
        path = Path(relative_path)
        if path.is_absolute() or not (data_dir / path).resolve().is_relative_to(data_dir):
            return True
        canonical = (data_dir / path).resolve().relative_to(data_dir).as_posix()
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        (pending_directory(data_dir) / f"{digest}.json").lstat()
        return True
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True


def pending_source_checker(data_dir: Path) -> Callable[[str], bool]:
    """``source_is_pending`` for many paths, from one unbounded listing of names.

    Call it after reading the rows to check. A writer creates its intent before
    it replaces the JSON and removes it only after the SQL commit, so a row that
    was already outdated when read has an intent that the listing sees, or that
    was completed before it and is equally absent for a per-path check.

    ``data_dir`` is already resolved. Only ``sessions/<name>.json`` that is not
    itself a symlink is compared by name, since such a path is its own canonical
    form. Every other shape keeps the per-path function.
    """
    def exact(relative_path: str) -> bool:
        return source_is_pending(data_dir, relative_path)

    sessions = data_dir / "sessions"
    try:
        # Windows resolve() also normalizes case and short names.
        if os.name == "nt" or sessions.resolve() != sessions:
            return exact
    except (OSError, RuntimeError, ValueError):
        return exact
    names: frozenset[str] = frozenset()
    try:
        directory = pending_directory(data_dir)
        with os.scandir(directory) as entries:
            names = frozenset(entry.name for entry in entries)
        # A readable directory may still refuse lookups; those are unverifiable.
        (directory / f"{'0' * 64}.json").lstat()
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        return lambda _relative_path: True

    def check(relative_path: str) -> bool:
        if (not _PLAIN_SESSION_PATH.fullmatch(relative_path)
                or os.path.islink(f"{data_dir}/{relative_path}")):
            return exact(relative_path)
        try:
            digest = hashlib.sha256(relative_path.encode()).hexdigest()
        except UnicodeEncodeError:
            return True
        return f"{digest}.json" in names

    return check


def _validate_source_path(kind: str, relative: str) -> None:
    parts = Path(relative).parts
    valid = (
        (kind == "session" and len(parts) == 2 and parts[0] == "sessions")
        or (kind == "task" and len(parts) == 4 and parts[0] == "workflows" and parts[2] == "tasks")
        or (kind == "cron" and relative == "cron/jobs.json")
    )
    if not valid or Path(relative).is_absolute() or ".." in parts or not relative.endswith(".json"):
        raise ValueError("pending source kind/path mismatch")


def probe_pending(data_dir: Path, *, limit: int = PENDING_PROBE_LIMIT) -> dict:
    """Inspect at most limit small intent files/entries; partial stays unknown."""
    result = {"source_kinds": set(), "source_paths": set(), "observed": 0,
              "has_more": False, "unknown": False}
    try:
        directory = pending_directory(data_dir)
        with os.scandir(directory) as entries:
            for position, entry in enumerate(entries):
                if position >= limit:
                    result["has_more"] = True
                    break
                if not entry.name.endswith(".json"):
                    continue
                try:
                    if entry.is_symlink():
                        raise ValueError("pending intent is a symlink")
                    with open(entry.path, "rb") as intent:
                        payload = intent.read(PENDING_INTENT_MAX_BYTES + 1)
                    if len(payload) > PENDING_INTENT_MAX_BYTES:
                        raise ValueError("pending intent exceeds its bounded metadata size")
                    data = json.loads(payload)
                    if not isinstance(data, dict) or data.get("source_kind") not in SOURCE_KINDS:
                        raise ValueError("invalid pending source kind")
                    relative = data.get("source_path")
                    if not isinstance(relative, str):
                        raise ValueError("invalid pending source path")
                    kind = data["source_kind"]
                    _validate_source_path(kind, relative)
                    resolved = (data_dir / relative).resolve()
                    if not resolved.is_relative_to(data_dir) or resolved.relative_to(data_dir).as_posix() != relative:
                        raise ValueError("pending source escapes the durable data root")
                    expected = hashlib.sha256(relative.encode()).hexdigest() + ".json"
                    if entry.name != expected:
                        raise ValueError("pending filename does not match its source")
                    result["observed"] += 1
                    result["source_kinds"].add(kind)
                    result["source_paths"].add(relative)
                except FileNotFoundError:
                    continue  # A completed intent disappeared during this probe.
                except (OSError, UnicodeError, ValueError, TypeError):
                    result["observed"] += 1
                    result["unknown"] = True
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        result["unknown"] = True
    if result["has_more"] or result["unknown"]:
        result["source_kinds"].update(SOURCE_KINDS)
    return result


def merge_pending(before: dict, after: dict) -> dict:
    return {"source_kinds": before["source_kinds"] | after["source_kinds"],
            "source_paths": before["source_paths"] | after["source_paths"],
            "observed": max(before["observed"], after["observed"]),
            "has_more": before["has_more"] or after["has_more"],
            "unknown": before["unknown"] or after["unknown"]}


def pending_summary(snapshot: dict) -> dict:
    return {key: sorted(value) if isinstance(value, set) else value
            for key, value in snapshot.items() if key != "source_paths"}
