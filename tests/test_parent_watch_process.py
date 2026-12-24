"""The backend stops itself once the process that launched it is gone."""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from src import web_server
from src.core import parent_watch
from src.core.process_groups import process_identity


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("environ", [{}, {"DETERMINFLOW_PARENT_PID": ""}])
def test_no_watch_without_the_variable(environ, caplog):
    with caplog.at_level(logging.DEBUG):
        assert parent_watch.start_parent_watch(environ) is None
    assert not caplog.records


@pytest.mark.parametrize("value", ["abc", "-5", "0", "1", "12.5", "4294967296", "²", "9" * 5000])
def test_invalid_pid_is_ignored_with_a_warning(value, caplog):
    assert parent_watch.start_parent_watch({"DETERMINFLOW_PARENT_PID": value}) is None
    assert [record.levelno for record in caplog.records] == [logging.WARNING]


def test_valid_pid_starts_one_daemon_watch_and_is_not_inherited(monkeypatch):
    watched = []
    monkeypatch.setattr(parent_watch, "_watch", lambda pid, **_kwargs: watched.append(pid))
    environ = {"DETERMINFLOW_PARENT_PID": "4321", "OTHER": "kept"}

    thread = parent_watch.start_parent_watch(environ)
    thread.join(5)

    assert thread.daemon
    assert watched == [4321]
    assert environ == {"OTHER": "kept"}


def test_posix_wait_ends_when_the_parent_changes():
    parents = iter([50, 50, 1])
    sleeps = []
    assert parent_watch._wait_posix(50, getppid=lambda: next(parents), sleep=sleeps.append)
    assert sleeps == [parent_watch.POLL_SECONDS] * 2


def _run_watch(*, gone=True, request_stop=None):
    events = []

    def stop():
        events.append("stop")
        if request_stop:
            request_stop()

    parent_watch._watch(
        50,
        wait_for_exit=lambda _pid: gone,
        request_stop=stop,
        sleep=lambda seconds: events.append(seconds),
        force_exit=lambda: events.append("force"),
    )
    return events


def test_stop_is_requested_once_and_forced_after_the_limit():
    assert _run_watch() == ["stop", parent_watch.SHUTDOWN_TIMEOUT_SECONDS, "force"]


def test_failed_stop_request_still_ends_in_a_forced_exit():
    def fail():
        raise OSError("no signal")

    assert _run_watch(request_stop=fail)[-1] == "force"


def test_unwatchable_parent_never_stops_the_backend():
    assert _run_watch(gone=False) == []


def test_stop_request_runs_the_installed_sigterm_handler():
    received = []
    previous = signal.signal(signal.SIGTERM, lambda signum, _frame: received.append(signum))
    try:
        parent_watch._request_stop()
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert received == [signal.SIGTERM]


class _Kernel32:
    def __init__(self, handle, wait_result=0):
        self.handle = handle
        self.wait_result = wait_result
        self.calls = []

    def OpenProcess(self, access, inherit, pid):
        self.calls.append(("open", access, inherit, pid))
        return self.handle

    def WaitForSingleObject(self, handle, timeout):
        self.calls.append(("wait", handle, timeout))
        return self.wait_result

    def CloseHandle(self, handle):
        self.calls.append(("close", handle))


@pytest.mark.parametrize(("wait_result", "gone"), [(0, True), (0xFFFFFFFF, False)])
def test_windows_waits_on_the_parent_handle(wait_result, gone):
    kernel32 = _Kernel32(handle=7, wait_result=wait_result)
    assert parent_watch._wait_windows(50, kernel32=kernel32) is gone
    assert kernel32.calls == [
        ("open", 0x00100000, False, 50), ("wait", 7, 0xFFFFFFFF), ("close", 7),
    ]


@pytest.mark.parametrize(("error", "gone"), [(87, True), (5, False)])
def test_windows_parent_that_cannot_be_opened(error, gone):
    kernel32 = _Kernel32(handle=None)
    assert parent_watch._wait_windows(
        50, kernel32=kernel32, get_last_error=lambda: error,
    ) is gone
    assert len(kernel32.calls) == 1


@pytest.mark.parametrize(("role", "expected"), [("controller", 1), ("workflow-executor", 0)])
def test_only_the_controller_lifespan_starts_the_watch(monkeypatch, role, expected):
    class Stop(RuntimeError):
        pass

    async def refuse():
        raise Stop

    async def stop_extensions():
        pass

    started = []
    monkeypatch.setenv("DETERMINFLOW_RUNTIME_ROLE", role)
    monkeypatch.setattr(web_server, "setup_logging", lambda: None)
    monkeypatch.setattr(web_server, "ensure_dirs", lambda: None)
    monkeypatch.setattr(web_server, "require_checkpoint_available", refuse)
    monkeypatch.setattr(web_server, "start_parent_watch", lambda: started.append(True))
    app = SimpleNamespace(state=SimpleNamespace(extension_manager=SimpleNamespace(
        stop=stop_extensions, stop_executor=stop_extensions,
    )))

    async def enter():
        with pytest.raises(Stop):
            async with web_server.lifespan(app):
                pass

    asyncio.run(enter())
    assert len(started) == expected


CHILD = """
import logging, os, signal, sys, time
from pathlib import Path
from src.core.parent_watch import start_parent_watch
stopped = []
signal.signal(signal.SIGTERM, lambda *_: stopped.append(True))
logging.basicConfig(level=logging.INFO)
start_parent_watch()
Path(sys.argv[1], "pid.tmp").write_text(str(os.getpid()))
os.replace(Path(sys.argv[1], "pid.tmp"), Path(sys.argv[1], "pid"))
deadline = time.monotonic() + 60
while not stopped and time.monotonic() < deadline:
    time.sleep(0.05)
Path(sys.argv[1], "result").write_text("graceful" if stopped else "deadline")
"""

LAUNCHER = """
import os, subprocess, sys
env = {**os.environ, "DETERMINFLOW_PARENT_PID": str(os.getpid())}
subprocess.Popen([sys.executable, "-B", "-c", sys.argv[1], sys.argv[2]], env=env).wait()
"""


def _wait_until(predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def _running(identity):
    current = process_identity(identity.pid)
    return current is not None and current.started == identity.started and not current.zombie


@pytest.mark.skipif(os.name == "nt", reason="POSIX re-parenting")
def test_killed_launcher_takes_its_child_down(tmp_path):
    # Both processes share a new group, so cleanup reaches the child even if
    # the test fails before learning its PID.
    launcher = subprocess.Popen(
        [sys.executable, "-B", "-c", LAUNCHER, CHILD, str(tmp_path)],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, start_new_session=True,
    )
    try:
        assert _wait_until((tmp_path / "pid").exists, 30)
        child = process_identity(int((tmp_path / "pid").read_text()))
        assert child is not None and child.parent_pid == launcher.pid
        time.sleep(parent_watch.POLL_SECONDS * 1.5)
        assert _running(child), "the child must stay up while its launcher lives"

        launcher.kill()
        launcher.wait(5)

        assert _wait_until(lambda: not _running(child), 8)
        assert (tmp_path / "result").read_text() == "graceful"
    finally:
        try:
            os.killpg(launcher.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        launcher.wait(5)
