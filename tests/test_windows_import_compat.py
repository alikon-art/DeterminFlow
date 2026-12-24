"""Static and stand-in checks that keep the backend importable on Windows.

CI only runs Linux. These tests catch Unix-only module-level imports and drive
the Windows branches with stand-ins; they do not prove behavior on Windows.
"""
from __future__ import annotations

import ast
import asyncio
from contextlib import contextmanager
import errno
import logging
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from src.extension_api.registrar import OwnedPath
from src.extension_host import lifecycle
from src.resources import layered_json
from src.session_index import journal
from src.workflow import execution_control, executor_lease, executor_pool


ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(
    [ROOT / "run.py", *(ROOT / "src").rglob("*.py"), *(ROOT / "desktop/python").rglob("*.py")]
)
UNIX_ONLY_MODULES = frozenset({
    "crypt", "curses", "fcntl", "grp", "nis", "posix", "pty", "pwd", "readline",
    "resource", "spwd", "syslog", "termios", "tty",
    # Unix-only distributions that a Windows install lacks or cannot import.
    "gunicorn", "uvloop",
})
UNIX_ONLY_MEMBERS = {
    "os": frozenset({
        "O_CLOEXEC", "O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK", "chown", "chroot",
        "fchown", "fork", "forkpty", "getegid", "geteuid", "getgid",
        "getgroups", "getpgid", "getpgrp", "getsid", "getuid", "killpg", "lchown",
        "mkfifo", "mknod", "openpty", "setpgid", "setsid", "statvfs", "tcgetpgrp",
        "tcsetpgrp", "uname",
        # Available on Windows only from Python 3.12 and 3.13; the project supports 3.11.
        "fchmod", "get_blocking", "set_blocking",
    }),
    "signal": frozenset({
        "SIGALRM", "SIGCHLD", "SIGHUP", "SIGKILL", "SIGQUIT", "SIGUSR1", "SIGUSR2",
        "SIGWINCH", "alarm", "pthread_sigmask", "setitimer",
    }),
    "socket": frozenset({"AF_UNIX"}),
    "asyncio": frozenset({"open_unix_connection", "start_unix_server"}),
}
# Files loaded only on Unix, as {relative path: reason}. Empty on purpose: the
# terminal modules already defer their Unix imports into functions.
UNIX_ONLY_FILES: dict[str, str] = {}


def _handles_import_error(node: ast.Try) -> bool:
    names = {"ImportError", "ModuleNotFoundError", "Exception"}
    return any(
        handler.type is None
        or any(isinstance(item, ast.Name) and item.id in names for item in ast.walk(handler.type))
        for handler in node.handlers
    )


def _unconditional_imports(body: list[ast.stmt]):
    """Yield imports that always run on import; `if` branches and functions do not."""
    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, (ast.ClassDef, ast.With)):
            yield from _unconditional_imports(node.body)
        elif isinstance(node, ast.Try):
            if not _handles_import_error(node):
                yield from _unconditional_imports(node.body)
            yield from _unconditional_imports(node.orelse)
            yield from _unconditional_imports(node.finalbody)


def _violations(source: str) -> list[tuple[int, str]]:
    found = []
    for node in _unconditional_imports(ast.parse(source).body):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif node.level:
            continue
        else:
            names = [node.module]
            members = UNIX_ONLY_MEMBERS.get(node.module, frozenset())
            found += [(node.lineno, f"{node.module}.{alias.name}")
                      for alias in node.names if alias.name in members]
        found += [(node.lineno, name) for name in names
                  if name.split(".")[0] in UNIX_ONLY_MODULES]
    return found


def test_backend_has_no_unconditional_unix_only_imports():
    found = {}
    for path in SOURCES:
        violations = _violations(path.read_text(encoding="utf-8"))
        if violations:
            found[path.relative_to(ROOT).as_posix()] = violations
    unexpected = {path: items for path, items in found.items() if path not in UNIX_ONLY_FILES}
    assert not unexpected, f"Windows 上导入会失败，请移入按平台分支的函数: {unexpected}"
    assert set(UNIX_ONLY_FILES) <= set(found), "例外清单里有已经不需要的文件"


@pytest.mark.parametrize("source, expected", [
    ("import fcntl", ["fcntl"]),
    ("import os, pty as p", ["pty"]),
    ("from termios import TIOCSCTTY", ["termios"]),
    ("from os import path, killpg", ["os.killpg"]),
    ("class A:\n    import pwd", ["pwd"]),
    ("try:\n    import grp\nfinally:\n    pass", ["grp"]),
    ("try:\n    import grp\nexcept ImportError:\n    grp = None", []),
    ("if os.name != 'nt':\n    import fcntl", []),
    ("def lock():\n    import fcntl", []),
    ("from .resource import x\nfrom src.terminal import pty_child", []),
])
def test_import_scan_rules(source, expected):
    assert [name for _, name in _violations(source)] == expected


class WindowsOs:
    """`os` as one module under test sees it on Windows; the real one is untouched."""

    name = "nt"

    def __getattr__(self, attribute):
        if attribute in UNIX_ONLY_MEMBERS["os"]:
            raise AttributeError(attribute)
        return getattr(os, attribute)

    @staticmethod
    def open(path, flags, mode=0o777):
        if Path(path).is_dir():
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return os.open(path, flags, mode)


class FakeMsvcrt:
    """Byte locks owned by a descriptor, like Windows' per-handle locks."""

    LK_UNLCK, LK_LOCK, LK_NBLCK = 0, 1, 2
    MAX_REFUSALS = 1000  # A waiter that never gets the lock must fail, not hang.

    def __init__(self):
        self.owners: dict[tuple, int] = {}
        self.modes: list[int] = []
        self.refusal_errno = errno.EACCES
        self.refusals = 0
        self.refused = threading.Event()
        self._guard = threading.Lock()

    def locking(self, fd, mode, size):
        info = os.fstat(fd)
        key = (info.st_dev, info.st_ino, os.lseek(fd, 0, os.SEEK_CUR), size)
        with self._guard:
            self.modes.append(mode)
            if mode == self.LK_UNLCK:
                if self.owners.get(key) != fd:
                    raise PermissionError(errno.EACCES, "Permission denied")
                del self.owners[key]
            elif key in self.owners:
                self.refused.set()
                self.refusals += 1
                assert self.refusals <= self.MAX_REFUSALS, "lock waiter never stopped retrying"
                raise OSError(self.refusal_errno, "lock is held")
            else:
                self.owners[key] = fd


@pytest.fixture
def windows(monkeypatch):
    msvcrt = FakeMsvcrt()
    monkeypatch.setitem(sys.modules, "msvcrt", msvcrt)
    monkeypatch.setitem(sys.modules, "fcntl", None)  # Importing it raises ImportError.
    for module in (layered_json, journal, execution_control, executor_lease, lifecycle):
        monkeypatch.setattr(module, "os", WindowsOs())
    return msvcrt


def _store(root: Path) -> layered_json.LayeredJsonConfig:
    return layered_json.LayeredJsonConfig(root / "agents.json", override_file=root / "override.json")


def test_windows_migration_lock_waits_for_the_holder(tmp_path, windows):
    acquired = threading.Event()

    def contend():
        with _store(tmp_path)._migration_lock():
            acquired.set()

    with _store(tmp_path)._migration_lock():
        contender = threading.Thread(target=contend, daemon=True)
        contender.start()
        assert windows.refused.wait(5)
        assert not acquired.is_set()
    assert acquired.wait(5)
    contender.join(5)
    assert windows.owners == {}


def test_windows_migration_lock_reports_unexpected_errors(tmp_path, windows, monkeypatch):
    def fail(*_args):
        raise OSError(errno.EBADF, "bad descriptor")

    monkeypatch.setattr(windows, "locking", fail)
    with pytest.raises(OSError, match="bad descriptor"):
        with _store(tmp_path)._migration_lock():
            pytest.fail("lock must not be granted")


def test_windows_layered_config_migrates_and_saves(tmp_path, windows):
    base = tmp_path / "agents.json"
    layer = tmp_path / "layer.json"
    base.write_text('{"agents": {}}', encoding="utf-8")
    layer.write_text('{"agents": {"a": {"model": "default", "name": "A"}}}', encoding="utf-8")
    override = tmp_path / "override.json"
    override.write_text(
        '{"schema_version": 1, "extensions": {"p": {"values": {"agents": {"a": {"name": "B"}}}}}}',
        encoding="utf-8",
    )
    store = layered_json.LayeredJsonConfig(
        base, [OwnedPath("p", layer)], dict_sections=("agents",), override_file=override,
    )
    resolved = store.load()
    assert resolved["agents"]["a"]["name"] == "A"
    assert list(tmp_path.glob("override.json.bak-*"))
    resolved["agents"]["mine"] = {"name": "M"}
    store.save(resolved)
    assert "mine" in store.load()["agents"]
    assert windows.owners == {}


class FakeClock:
    """`time` as the journal sees it; sleeping advances it and may free a lock."""

    def __init__(self):
        self.now = 100.0
        self.sleeps: list[float] = []
        self.release_after: int | None = None
        self.release = None

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds
        if len(self.sleeps) == self.release_after:
            self.release()


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(journal, "time", fake, raising=False)
    return fake


INDEX_LOCKS = ("maintenance", "maintenance-exclusive", "source")


def _index_lock(kind: str, data_dir: Path):
    """Return the lock's context factory and its lock file."""
    if kind == "source":
        pending = journal.PendingJournal(data_dir)
        source = data_dir / "sessions" / "a.json"
        path = pending.root / "locks" / f"{pending._key(source)}.lock"
        return lambda: pending.source_lock(source), path
    exclusive = kind == "maintenance-exclusive"
    return (lambda: journal.maintenance_lock(data_dir, exclusive=exclusive),
            data_dir.resolve() / ".session-index" / "maintenance.lock")


@contextmanager
def _held_elsewhere(path: Path, windows: FakeMsvcrt, clock: FakeClock, *, sleeps: int):
    """Hold the lock through another handle until the waiter has slept `sleeps` times."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"0")
    with path.open("r+b") as holder:
        windows.locking(holder.fileno(), windows.LK_NBLCK, 1)
        clock.release_after = sleeps
        clock.release = lambda: windows.locking(holder.fileno(), windows.LK_UNLCK, 1)
        windows.modes.clear()
        yield


@pytest.mark.parametrize("kind", INDEX_LOCKS)
def test_windows_index_locks_only_use_immediate_attempts(tmp_path, windows, clock, kind):
    lock, path = _index_lock(kind, tmp_path)
    for _ in range(2):  # The first pass creates the lock file, the second reuses it.
        with lock():
            assert len(windows.owners) == 1
        assert windows.owners == {}
    assert path.read_bytes() == b"0"
    assert windows.modes == [windows.LK_NBLCK, windows.LK_UNLCK] * 2
    assert clock.sleeps == []


@pytest.mark.parametrize("refusal", [errno.EACCES, errno.EDEADLK])
@pytest.mark.parametrize("kind", INDEX_LOCKS)
def test_windows_index_locks_retry_until_the_holder_releases(tmp_path, windows, clock, kind, refusal):
    lock, path = _index_lock(kind, tmp_path)
    windows.refusal_errno = refusal
    entered = False
    with _held_elsewhere(path, windows, clock, sleeps=3):
        with lock():
            entered = True
            assert len(windows.owners) == 1
    assert entered
    assert clock.sleeps == [0.02] * 3
    # Three refusals, the holder's release, then the granted attempt and our release.
    assert windows.modes == [windows.LK_NBLCK] * 3 + [
        windows.LK_UNLCK, windows.LK_NBLCK, windows.LK_UNLCK,
    ]
    assert windows.owners == {}


@pytest.mark.parametrize("kind", INDEX_LOCKS)
def test_windows_index_locks_report_unexpected_errors(tmp_path, windows, clock, monkeypatch, kind):
    lock, _ = _index_lock(kind, tmp_path)
    modes = []

    def fail(_fd, mode, _size):
        modes.append(mode)
        raise OSError(errno.EBADF, "bad descriptor")

    with monkeypatch.context() as patch:
        patch.setattr(windows, "locking", fail)
        with pytest.raises(OSError, match="bad descriptor"):
            with lock():
                pytest.fail("lock must not be granted")
    assert modes == [windows.LK_NBLCK]
    assert clock.sleeps == []
    with lock():  # The failed attempt must not count as held by this thread.
        assert len(windows.owners) == 1
    assert windows.owners == {}


@pytest.mark.parametrize("kind", INDEX_LOCKS)
def test_windows_index_locks_are_reentrant_without_locking_again(tmp_path, windows, clock, kind):
    lock, _ = _index_lock(kind, tmp_path)
    with lock():
        calls = len(windows.modes)
        with lock():
            assert len(windows.modes) == calls
        assert len(windows.modes) == calls
        assert len(windows.owners) == 1
    assert windows.owners == {}


def test_windows_maintenance_lock_refuses_an_upgrade_without_locking(tmp_path, windows, clock):
    with journal.maintenance_lock(tmp_path):
        calls = len(windows.modes)
        with pytest.raises(RuntimeError, match="upgrade"):
            with journal.maintenance_lock(tmp_path, exclusive=True):
                pytest.fail("a shared lock must not be upgraded")
        assert len(windows.modes) == calls
    assert windows.owners == {}


@pytest.mark.parametrize("kind", INDEX_LOCKS)
def test_windows_index_locks_warn_while_waiting(tmp_path, windows, clock, caplog, kind):
    lock, path = _index_lock(kind, tmp_path)
    caplog.set_level(logging.WARNING, logger=journal.__name__)
    with _held_elsewhere(path, windows, clock, sleeps=600):  # Twelve fake seconds.
        with lock():
            assert len(windows.owners) == 1
    messages = [record.getMessage() for record in caplog.records if record.name == journal.__name__]
    assert len(messages) == 2
    assert all(record.levelno == logging.WARNING for record in caplog.records)
    assert all(str(path) in message for message in messages)
    assert "5.0 seconds" in messages[0] and "10.0 seconds" in messages[1]
    assert windows.owners == {}


def test_windows_execution_control_write(tmp_path, windows):
    control = execution_control.ExecutionControl(tmp_path)
    assert control.write("draining", reason="test")["mode"] == "draining"


def test_windows_executor_lease_is_exclusive(tmp_path, windows):
    path = tmp_path / "executor.lock"
    first = executor_lease.ExecutorProcessLease(path)
    first.acquire(0)
    with pytest.raises(executor_lease.ExecutorLeaseUnavailable):
        executor_lease.ExecutorProcessLease(path).acquire(0)
    first.release()
    with executor_lease.ExecutorProcessLease(path) as second:
        second.acquire(0)
    assert windows.owners == {}


def test_process_mode_without_unix_sockets_fails_with_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.delattr(asyncio, "start_unix_server")
    with pytest.raises(RuntimeError, match="WORKFLOW_EXECUTOR_MODE=process.*inline"):
        asyncio.run(executor_pool.WorkflowExecutorPool(1, data_dir=tmp_path).start())
    assert not list(tmp_path.iterdir())


def test_windows_lifecycle_timeout_ends_the_process_tree(windows, monkeypatch):
    ended = []

    async def terminate(process):
        ended.append(process.pid)

    async def wait():
        return 1

    monkeypatch.setattr(lifecycle, "terminate_process_tree", terminate)
    asyncio.run(lifecycle._terminate_process(SimpleNamespace(pid=7, returncode=None, wait=wait)))
    assert ended == [7]

