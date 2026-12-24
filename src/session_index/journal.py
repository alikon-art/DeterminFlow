"""Small durable source intents and a shared thread/process source-write lock.

The journal contains identities and revisions, never Session/Task snapshots.
Keeping one intent per source coalesces repeated index failures without losing
the ability to re-read the authoritative JSON after a restart.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import errno
import hashlib
import json
import logging
import os
from pathlib import Path
import stat
import threading
import time
from typing import BinaryIO, Callable, Iterator
import uuid
import weakref


logger = logging.getLogger(__name__)

_WINDOWS_LOCK_RETRY_SECONDS = 0.02
_WINDOWS_LOCK_WARNING_SECONDS = 5.0

_thread_locks: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_thread_locks_guard = threading.Lock()
_held_locks = threading.local()


class StaleSourceRevisionError(OSError):
    """An older in-memory object must be reloaded before it can be saved."""

    def __init__(self, path: Path, expected: int, actual: int):
        super().__init__(errno.ESTALE, f"stale source revision: expected {expected}, found {actual}", str(path))


def storage_revision(data: dict) -> int:
    value = data.get("storage_revision", 0)
    if type(value) is not int or value < 0:
        raise ValueError("storage_revision must be a non-negative integer")
    return value


def fsync_directory(path: Path) -> None:
    # Windows does not expose a directory fsync through the standard library.
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def durable_mkdir(path: Path) -> None:
    missing = []
    current = Path(path)
    while not current.exists():
        missing.append(current)
        current = current.parent
    for directory in reversed(missing):
        directory.mkdir(exist_ok=True, mode=0o700)
        fsync_directory(directory.parent)


def _lock_windows(handle: BinaryIO, path: Path) -> None:
    """Block until this handle owns the first byte of the lock file."""
    import msvcrt

    # LK_LOCK sleeps a full second between attempts and gives up after about
    # nine; flock waits indefinitely, so poll without a deadline.
    started = time.monotonic()
    next_warning = started + _WINDOWS_LOCK_WARNING_SECONDS
    while True:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            return
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EDEADLK}:
                raise
        now = time.monotonic()
        if now >= next_warning:
            logger.warning("Still waiting for lock file %s after %.1f seconds", path, now - started)
            next_warning = now + _WINDOWS_LOCK_WARNING_SECONDS
        time.sleep(_WINDOWS_LOCK_RETRY_SECONDS)


def _unlock_windows(handle: BinaryIO) -> None:
    import msvcrt

    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def maintenance_lock(data_dir: Path, *, exclusive: bool = False) -> Iterator[None]:
    """Shared for writers/replay, exclusive for an explicit offline rebuild.

    Always acquire this before a source lock. Reentrant calls in the owning
    thread permit maintenance to use normal sync helpers without deadlocking.
    """
    root = Path(data_dir).resolve() / ".session-index"
    key = str(root)
    held = getattr(_held_locks, "maintenance", {})
    if key in held:
        if exclusive and not held[key]:
            raise RuntimeError("cannot upgrade a shared maintenance lock")
        yield
        return
    durable_mkdir(root)
    descriptor = os.open(root / "maintenance.lock", os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, "r+b") as handle:
        if os.name == "nt":
            if not os.fstat(handle.fileno()).st_size:
                handle.write(b"0")
                handle.flush()
            _lock_windows(handle, root / "maintenance.lock")
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        held[key] = exclusive
        _held_locks.maintenance = held
        try:
            yield
        finally:
            held.pop(key, None)
            if os.name == "nt":
                _unlock_windows(handle)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_write_json(
    path: Path,
    data: dict,
    *,
    replace: Callable[[Path, Path], None] | None = None,
    sanitize: Callable[[dict], dict] | None = None,
    on_replaced: Callable[[], None] | None = None,
) -> None:
    """Fsync the unique temporary file, replace, then fsync its directory."""
    try:
        serialized = json.dumps(data, ensure_ascii=False, indent=2)
    except (TypeError, ValueError):
        if sanitize is None:
            raise
        serialized = json.dumps(sanitize(data), ensure_ascii=False, indent=2)
    durable_mkdir(path.parent)
    temporary = path.parent / f"{path.stem}.{uuid.uuid4().hex}.tmp"
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        (replace or os.replace)(temporary, path)
        if on_replaced is not None:
            on_replaced()
        fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class PendingIntent:
    intent_id: str
    source_kind: str
    source_path: str
    source_revision: int

    def to_dict(self) -> dict:
        return dict(vars(self))

    @classmethod
    def from_dict(cls, data: dict) -> PendingIntent:
        if data.get("source_kind") not in {"session", "task", "cron"}:
            raise ValueError("unknown pending source kind")
        if not isinstance(data.get("intent_id"), str) or not data["intent_id"]:
            raise ValueError("pending intent identity is missing")
        if not isinstance(data.get("source_path"), str) or not data["source_path"]:
            raise ValueError("pending source path is missing")
        return cls(data["intent_id"], data["source_kind"], data["source_path"],
                   storage_revision({"storage_revision": data.get("source_revision")}))


class PendingJournal:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir).resolve()
        self.root = self.data_dir / ".session-index"

    def _relative(self, source_path: Path) -> str:
        return Path(source_path).resolve().relative_to(self.data_dir).as_posix()

    def _key(self, source_path: Path) -> str:
        return hashlib.sha256(self._relative(source_path).encode("utf-8")).hexdigest()

    def intent_path(self, source_path: Path) -> Path:
        return self.root / "pending" / f"{self._key(source_path)}.json"

    def source_path(self, intent: PendingIntent) -> Path:
        path = self.data_dir / intent.source_path
        if Path(intent.source_path).is_absolute() or path.resolve().is_relative_to(self.data_dir) is False:
            raise ValueError("pending source escapes its data root")
        if self._relative(path) != intent.source_path:
            raise ValueError("pending source path is not canonical")
        return path

    @contextmanager
    def source_lock(self, source_path: Path) -> Iterator[None]:
        key = str(self.data_dir / self._key(source_path))
        held = getattr(_held_locks, "sources", set())
        if key in held:
            yield
            return
        with _thread_locks_guard:
            lock = _thread_locks.get(key)
            if lock is None:
                lock = threading.RLock()
                _thread_locks[key] = lock
        with lock:
            lock_path = self.root / "locks" / f"{self._key(source_path)}.lock"
            durable_mkdir(lock_path.parent)
            descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            with os.fdopen(descriptor, "r+b") as handle:
                if os.name == "nt":
                    if not os.fstat(handle.fileno()).st_size:
                        handle.write(b"0")
                        handle.flush()
                    _lock_windows(handle, lock_path)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    held.add(key)
                    _held_locks.sources = held
                    yield
                finally:
                    held.discard(key)
                    if os.name == "nt":
                        _unlock_windows(handle)
                    else:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def prepare(self, source_kind: str, source_path: Path, revision: int) -> PendingIntent:
        intent = PendingIntent(uuid.uuid4().hex, source_kind, self._relative(source_path), revision)
        atomic_write_json(self.intent_path(source_path), intent.to_dict())
        return intent

    @staticmethod
    def read(path: Path) -> PendingIntent:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError("pending intent is not a regular file")
        with path.open("r", encoding="utf-8") as handle:
            return PendingIntent.from_dict(json.load(handle))

    def complete(self, intent: PendingIntent) -> bool:
        """Caller holds the source lock; never remove a replacement intent."""
        path = self.intent_path(self.source_path(intent))
        try:
            current = self.read(path)
        except FileNotFoundError:
            return False
        if current.intent_id != intent.intent_id:
            return False
        path.unlink()
        try:
            fsync_directory(path.parent)
        except OSError:
            # SQL is already complete, but retain visible replay information
            # when durable removal cannot be confirmed. Replaying is harmless.
            atomic_write_json(path, intent.to_dict())
            raise
        return True

    def discard(self, source_path: Path) -> bool:
        """Caller holds the source lock and has removed the source itself.

        A deleted source can never be replayed, so its intent only keeps the
        pending set non-empty. Removal is best effort; a lingering file still
        resolves as pending rather than as a silent success.
        """
        path = self.intent_path(source_path)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        try:
            fsync_directory(path.parent)
        except OSError:
            pass
        return True

    def pending_paths(self, limit: int) -> list[Path]:
        if limit < 1:
            raise ValueError("pending limit must be positive")
        directory = self.root / "pending"
        try:
            entries = os.scandir(directory)
        except FileNotFoundError:
            return []
        result = []
        with entries:
            for entry in entries:
                if entry.name.endswith(".json"):
                    result.append(Path(entry.path))
                    if len(result) >= limit:
                        break
        return result
