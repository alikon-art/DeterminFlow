"""Nonblocking PTY transport with one cleanup task per shell generation."""
from __future__ import annotations

import asyncio
import errno
import logging
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from collections import deque
from collections.abc import Callable

from src.config import BASE_DIR
from src.core.process_groups import process_identity, terminate_session
from src.terminal import pty_child
from src.terminal.shell import shell_arguments

logger = logging.getLogger(__name__)
_READ_SIZE = 16 * 1024
_DISCONNECTED = {errno.EIO, errno.EBADF}


def set_size(fd: int, cols: int, rows: int) -> None:
    import fcntl
    import termios

    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


class PtyProcess:
    def __init__(
        self, *, shell: str, env: dict[str, str], cwd: str, cols: int, rows: int,
        output: Callable[[bytes], None], exited: Callable[[int], None],
    ):
        self.loop = asyncio.get_running_loop()
        self.output = output
        self.exited = exited
        self._pending: deque[memoryview] = deque()
        self._cleanup: asyncio.Task[None] | None = None
        self._poll_handle: asyncio.TimerHandle | None = None
        self.owner = None
        self._startup = tempfile.TemporaryDirectory(prefix="df-terminal-")
        self.fd = -1
        try:
            args = shell_arguments(shell, Path(self._startup.name), env)
            master, slave = os.openpty()
            self.fd = master
            try:
                set_size(slave, cols, rows)
                os.set_blocking(master, False)
                self.process = subprocess.Popen(
                    [sys.executable, "-m", pty_child.__name__, str(slave), cwd, shell, *args],
                    cwd=BASE_DIR,
                    env=env,
                    pass_fds=(slave,),
                )
                self.owner = process_identity(self.process.pid)
            finally:
                os.close(slave)
            self.loop.add_reader(master, self._read)
        except BaseException:
            self._close_fd()
            self._startup.cleanup()
            if hasattr(self, "process"):
                self.exited = None
                self._start_cleanup()
            raise
        self._poll_handle = self.loop.call_later(0.05, self._poll)

    @property
    def pid(self) -> int:
        return self.process.pid

    def _read(self) -> bool:
        try:
            data = os.read(self.fd, _READ_SIZE)
        except BlockingIOError:
            return False
        except OSError as exc:
            if exc.errno not in _DISCONNECTED:
                logger.exception("PTY read failed for PID %s", self.pid)
                self._start_cleanup()
                return False
            data = b""
        if data:
            self.output(data)
            return True
        self.loop.remove_reader(self.fd)
        self._start_cleanup()
        return False

    def _write(self) -> None:
        while self._pending:
            chunk = self._pending[0]
            try:
                written = os.write(self.fd, chunk)
            except BlockingIOError:
                return
            except OSError as exc:
                if exc.errno not in _DISCONNECTED:
                    logger.exception("PTY write failed for PID %s", self.pid)
                    self._start_cleanup()
                break
            if written < len(chunk):
                self._pending[0] = chunk[written:]
                return
            self._pending.popleft()
        self._pending.clear()
        self.loop.remove_writer(self.fd)

    def write(self, data: bytes) -> None:
        if self.fd < 0 or self._cleanup is not None:
            raise OSError(errno.EIO, "PTY has closed")
        if data:
            self.loop.add_writer(self.fd, self._write)
            self._pending.append(memoryview(data))

    def resize(self, cols: int, rows: int) -> None:
        set_size(self.fd, cols, rows)

    def foreground_group(self) -> int | None:
        try:
            group = os.tcgetpgrp(self.fd)
        except OSError:
            return None
        return group if group > 0 else None

    def _poll(self) -> None:
        if self.process.poll() is not None:
            self._start_cleanup()
        else:
            self._poll_handle = self.loop.call_later(0.05, self._poll)

    def _close_fd(self) -> None:
        fd, self.fd = self.fd, -1
        self._pending.clear()
        if fd >= 0:
            self.loop.remove_reader(fd)
            self.loop.remove_writer(fd)
            try:
                os.close(fd)
            except OSError as error:
                if error.errno != errno.EBADF:
                    raise

    def _start_cleanup(self) -> asyncio.Task[None]:
        if self._cleanup is None:
            self._cleanup = self.loop.create_task(self._finish())
            self._cleanup.add_done_callback(self._report_cleanup_error)
        return self._cleanup

    def _report_cleanup_error(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("PTY cleanup failed for PID %s", self.pid, exc_info=error)

    @property
    def cleaned(self) -> bool:
        return (
            self._cleanup is not None and self._cleanup.done()
            and not self._cleanup.cancelled() and self._cleanup.exception() is None
        )

    async def close(self) -> None:
        if self._cleanup is not None and self._cleanup.done() and not self.cleaned:
            self._cleanup = None
        await asyncio.shield(self._start_cleanup())

    async def _wait(self) -> int:
        async with asyncio.timeout(5):
            while (code := self.process.poll()) is None:
                await asyncio.sleep(0.05)
            return code

    async def _finish(self) -> None:
        if self._poll_handle is not None:
            self._poll_handle.cancel()
        try:
            if self.fd >= 0:
                self.loop.remove_writer(self.fd)
                self._pending.clear()
                # Drain the kernel's tail before SIGHUP. Bound each turn and
                # the total drain if a running child is still flooding the PTY.
                for _ in range(8):
                    if not self._read():
                        break
                    await asyncio.sleep(0)
        finally:
            try:
                self._close_fd()
            finally:
                await self._reap()

    async def _reap(self) -> None:
        try:
            owner = process_identity(self.pid)
            if owner is not None and owner.session_id != self.pid and self.process.poll() is None:
                # A close can win before the helper has called setsid.
                self.process.kill()
            if self.process.poll() is None:
                # Give the kernel-delivered SIGHUP a turn before escalating.
                await asyncio.sleep(0.05)
            try:
                await terminate_session(self.pid, owner=self.owner)
            finally:
                # Wait for this child even if session-wide cleanup failed.
                code = await self._wait()
                if self.exited is not None:
                    self.exited(code)
        finally:
            self._startup.cleanup()
