"""Pinned conversations, kept in ``session_pins.json`` beside the sessions directory.

The file is ``{"version": 1, "pins": {"<session_id>": "<pinned_at>"}}``. Reading
never cleans it up: a session the catalog cannot find may only be hidden for a
moment, so a record leaves only when its session is deleted or archived. A file
that cannot be read is never written over; the list then shows nothing pinned
and storage retention leaves every conversation alone.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from src.session_index.journal import atomic_write_json

logger = logging.getLogger(__name__)

FILE_NAME = "session_pins.json"
_VERSION = 1


class PinsUnreadable(RuntimeError):
    """The pins file exists but cannot be read; nothing is written over it."""

    code = "pins_unreadable"


class SessionPinStore:
    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / FILE_NAME
        self._lock = threading.Lock()
        # The file identity the cache was read from; listing sessions only stats the file.
        self._stamp: tuple[int, int, int] | None = None
        self._pins: dict[str, str] = {}
        self._failed: tuple[int, int, int] | None = None

    @staticmethod
    def _identity(stat: os.stat_result) -> tuple[int, int, int]:
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    def _load(self) -> dict[str, str]:
        """The current pins; the caller holds the lock."""
        try:
            stamp = self._identity(self.path.stat())
        except FileNotFoundError:
            self._stamp, self._pins, self._failed = None, {}, None
            return self._pins
        except OSError as exc:
            raise PinsUnreadable(f"{FILE_NAME}: {type(exc).__name__}") from exc
        if stamp == self._stamp:
            return self._pins
        if stamp == self._failed:
            raise PinsUnreadable(f"{FILE_NAME} is unreadable")
        try:
            with open(self.path, "rb") as handle:
                stamp = self._identity(os.fstat(handle.fileno()))
                raw = json.loads(handle.read().decode("utf-8"))
            pins = raw.get("pins") if isinstance(raw, dict) and raw.get("version") == _VERSION else None
            if not isinstance(pins, dict) or not all(
                    isinstance(key, str) and isinstance(value, str) for key, value in pins.items()):
                raise ValueError("pins is not a map of session ids to times")
        except (OSError, UnicodeError, ValueError) as exc:
            self._failed = stamp
            logger.warning("置顶记录无法读取，按没有置顶处理且不覆盖: %s (%s)", self.path, exc)
            raise PinsUnreadable(f"{FILE_NAME} is unreadable") from exc
        self._stamp, self._pins, self._failed = stamp, dict(pins), None
        return self._pins

    def _write(self, pins: dict[str, str]) -> None:
        atomic_write_json(self.path, {"version": _VERSION, "pins": pins})
        try:
            self._stamp = self._identity(self.path.stat())
        except OSError:
            self._stamp = None
        self._pins, self._failed = pins, None

    def pins(self) -> dict[str, str]:
        """Every record; raises ``PinsUnreadable`` when the file cannot be read."""
        with self._lock:
            return dict(self._load())

    def visible_pins(self) -> dict[str, str]:
        """What the session list shows: nothing pinned while the file cannot be read."""
        try:
            return self.pins()
        except PinsUnreadable:
            return {}

    def set_pinned(self, session_id: str, pinned: bool) -> str | None:
        """Pin or unpin one session; pinning it again keeps the first time."""
        with self._lock:
            current = self._load()
            if pinned:
                if session_id in current:
                    return current[session_id]
                pinned_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                self._write({**current, session_id: pinned_at})
                return pinned_at
            if session_id in current:
                self._write({key: value for key, value in current.items() if key != session_id})
            return None

    def discard(self, session_ids: Iterable[str]) -> None:
        """Drop the records of sessions that were deleted or archived; never fails the caller."""
        session_ids = set(session_ids)
        with self._lock:
            try:
                current = self._load()
                if session_ids.isdisjoint(current):
                    return
                self._write({key: value for key, value in current.items() if key not in session_ids})
            except (PinsUnreadable, OSError):
                logger.warning("置顶记录未能移除: %s", sorted(session_ids), exc_info=True)


_stores: dict[Path, SessionPinStore] = {}
_stores_lock = threading.Lock()


def session_pin_store(data_dir: Path) -> SessionPinStore:
    """The one store of a data directory, so its lock and cache are shared."""
    given = Path(data_dir)
    store = _stores.get(given)
    if store is None:
        with _stores_lock:
            resolved = given.resolve()
            store = _stores.get(resolved) or SessionPinStore(resolved)
            _stores[resolved] = _stores[given] = store
    return store
