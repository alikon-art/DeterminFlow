"""Stop the backend when the process that launched it is gone.

The desktop shell sets ``DETERMINFLOW_PARENT_PID`` to its own process ID and
starts the backend as a direct child. A shell that is killed or crashes cannot
stop the backend, which would then keep holding the data directory lease.
"""
from __future__ import annotations

from collections.abc import Callable, MutableMapping
import ctypes
import logging
import os
import signal
import threading
import time


logger = logging.getLogger(__name__)

PARENT_PID_ENV = "DETERMINFLOW_PARENT_PID"
POLL_SECONDS = 1.0
SHUTDOWN_TIMEOUT_SECONDS = 15.0

_MAX_PID = 0xFFFFFFFF
_SYNCHRONIZE = 0x00100000
_INFINITE = 0xFFFFFFFF
_WAIT_OBJECT_0 = 0
_ERROR_INVALID_PARAMETER = 87


def _take_parent_pid(environ: MutableMapping[str, str]) -> int | None:
    # Removed from the environment so that plugins, terminals and other children
    # do not inherit it: a backend started from one of them has another parent.
    raw = environ.pop(PARENT_PID_ENV, "").strip()
    if not raw:
        return None
    # PID 1 also adopts orphans, so its children could never see it disappear.
    if not (raw.isascii() and raw.isdecimal() and len(raw) <= 10 and 1 < int(raw) <= _MAX_PID):
        logger.warning("%s=%r 不是合法进程号，已忽略", PARENT_PID_ENV, raw)
        return None
    return int(raw)


def _wait_posix(
    parent_pid: int,
    *,
    getppid: Callable[[], int] = os.getppid,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Return once the parent is gone.

    The kernel re-parents a child as soon as its parent dies, so this also
    covers a parent that died earlier and a PID that was reused since.
    """
    while getppid() == parent_pid:
        sleep(POLL_SECONDS)
    return True


def _wait_windows(parent_pid: int, *, kernel32=None, get_last_error=None) -> bool:
    """Wait on the parent's handle; return False if it cannot be watched."""
    if kernel32 is None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        get_last_error = ctypes.get_last_error
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.WaitForSingleObject.restype = ctypes.c_uint32
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel32.OpenProcess(_SYNCHRONIZE, False, parent_pid)
    if not handle:
        error = get_last_error()
        if error == _ERROR_INVALID_PARAMETER:  # No process has this PID.
            return True
        logger.warning("无法监视启动者进程 %s（错误码 %s），已忽略", parent_pid, error)
        return False
    try:
        # The open handle keeps the PID from being reused while we wait.
        result = kernel32.WaitForSingleObject(handle, _INFINITE)
        if result != _WAIT_OBJECT_0:
            logger.warning("等待启动者进程 %s 失败（返回值 %s），停止监视", parent_pid, result)
            return False
        return True
    finally:
        kernel32.CloseHandle(handle)


def _request_stop() -> None:
    # raise_signal, not os.kill: on Windows os.kill(SIGTERM) is TerminateProcess.
    # Python runs the installed handler (uvicorn's) in the main thread.
    signal.raise_signal(signal.SIGTERM)


def _force_exit() -> None:
    os._exit(1)


def _watch(
    parent_pid: int,
    *,
    wait_for_exit: Callable[[int], bool],
    request_stop: Callable[[], None] = _request_stop,
    sleep: Callable[[float], None] = time.sleep,
    force_exit: Callable[[], None] = _force_exit,
) -> None:
    if not wait_for_exit(parent_pid):
        return
    logger.warning("启动者进程 %s 已不在，后端随之停止", parent_pid)
    try:
        request_stop()
    except Exception:
        logger.exception("请求正常停止失败，将强制退出")
    # A finished shutdown ends the process, and this daemon thread with it.
    sleep(SHUTDOWN_TIMEOUT_SECONDS)
    logger.error("正常停止未在 %s 秒内完成，强制退出", SHUTDOWN_TIMEOUT_SECONDS)
    force_exit()


def start_parent_watch(
    environ: MutableMapping[str, str] = os.environ,
) -> threading.Thread | None:
    """Watch the launcher named in the environment; do nothing without one.

    The watch is never cancelled: if the launcher dies while the backend is
    already shutting down, the time limit must still apply.
    """
    parent_pid = _take_parent_pid(environ)
    if parent_pid is None:
        return None
    thread = threading.Thread(
        target=_watch,
        args=(parent_pid,),
        kwargs={"wait_for_exit": _wait_windows if os.name == "nt" else _wait_posix},
        name="parent-watch",
        daemon=True,
    )
    thread.start()
    logger.info("正在监视启动者进程 %s", parent_pid)
    return thread
