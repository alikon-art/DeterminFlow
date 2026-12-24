"""Invocation-owned process groups, preserving the Executor's OS session.

No process registry is needed: a group belongs to its spawning call and an
Executor's session ID remains attached to orphaned descendants after its exit.
"""
from __future__ import annotations

import asyncio
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import signal
import sys
from typing import Callable


@dataclass(frozen=True)
class ProcessIdentity:
    pid: int
    parent_pid: int
    group_id: int
    session_id: int
    started: int
    zombie: bool = False


class ProcessAborted(Exception):
    """Ordinary Session abort; the invocation itself must remain reusable."""


class _BsdInfo(ctypes.Structure):
    # Darwin sys/proc_info.h: struct proc_bsdinfo, PROC_PIDTBSDINFO.
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "flags", "status", "xstatus", "pid", "ppid", "uid", "gid", "ruid",
        "rgid", "svuid", "svgid", "reserved",
    )] + [("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32)] + [
        (name, ctypes.c_uint32) for name in (
            "nfiles", "pgid", "jobc", "tdev", "tpgid", "nice",
        )
    ] + [("start_sec", ctypes.c_uint64), ("start_usec", ctypes.c_uint64)]


@lru_cache(maxsize=1)
def _libproc():
    library = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    library.proc_listallpids.argtypes = [ctypes.c_void_p, ctypes.c_int]
    library.proc_listallpids.restype = ctypes.c_int
    library.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                     ctypes.c_void_p, ctypes.c_int]
    library.proc_pidinfo.restype = ctypes.c_int
    return library


def process_identity(pid: int) -> ProcessIdentity | None:
    """Read identity and liveness without spawning ps or conflating zombies."""
    try:
        if sys.platform == "darwin":
            info = _BsdInfo()
            size = ctypes.sizeof(info)
            if _libproc().proc_pidinfo(pid, 3, 0, ctypes.byref(info), size) != size:
                return None
            return ProcessIdentity(pid, info.ppid, info.pgid, os.getsid(pid),
                                   info.start_sec * 1_000_000 + info.start_usec,
                                   info.status == 5)  # SZOMB
        if sys.platform.startswith("linux"):
            # comm may contain spaces and parentheses; fields after its last ')'
            # start at state (3), ppid (4), pgrp (5), session (6), starttime (22).
            fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
            # Native group/session queries also work in translated containers
            # whose /proc view supplies zero for the querying process's IDs.
            return ProcessIdentity(pid, int(fields[1]), os.getpgid(pid), os.getsid(pid),
                                   int(fields[19]), fields[0] in {"Z", "X"})
    except (OSError, ValueError, IndexError):
        return None
    if os.name != "nt":
        raise RuntimeError("Process cleanup requires Linux /proc or macOS libproc")
    return None


def process_snapshot() -> list[ProcessIdentity]:
    if sys.platform == "darwin":
        library = _libproc()
        count = library.proc_listallpids(None, 0)
        if count <= 0:
            raise OSError("Cannot enumerate macOS processes")
        buffer = (ctypes.c_int * (count + 256))()
        actual = library.proc_listallpids(buffer, ctypes.sizeof(buffer))
        if actual <= 0:
            raise OSError("Cannot enumerate macOS processes")
        pids = buffer[:min(actual, len(buffer))]
    elif sys.platform.startswith("linux"):
        pids = [int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdigit()]
    else:
        return []
    return [info for pid in pids if pid > 0 and (info := process_identity(pid)) is not None]


async def _settle(task: asyncio.Future):
    interrupted = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            interrupted = True
    return task.result(), interrupted


async def finish_cleanup(awaitable):
    """A second cancellation cannot interrupt cleanup; propagate it afterwards."""
    result, interrupted = await _settle(asyncio.ensure_future(awaitable))
    if interrupted:
        raise asyncio.CancelledError
    return result


async def spawn_owned_process(*command, shell: bool = False, **options) -> asyncio.subprocess.Process:
    """Create one group, not a new session; settle a spawn/cancel race first."""
    if os.name != "nt":
        options["process_group"] = 0
    create = asyncio.create_subprocess_shell if shell else asyncio.create_subprocess_exec
    spawn = asyncio.create_task(create(*command, **options))
    try:
        process = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        process, _ = await _settle(spawn)
        process._determinflow_identity = process_identity(process.pid)
        await finish_cleanup(terminate_process_tree(process))
        raise
    process._determinflow_identity = process_identity(process.pid)
    return process


def _group_members(process: asyncio.subprocess.Process) -> list[ProcessIdentity]:
    owner = getattr(process, "_determinflow_identity", None)
    sid = owner.session_id if owner is not None else os.getsid(0)
    # A live replacement leader is not the process this invocation spawned.
    leader = process_identity(process.pid)
    if leader is not None and (owner is None or leader.started != owner.started):
        return []
    if process.pid == os.getpgrp():
        raise RuntimeError("Refusing to terminate the caller's shared process group")
    return [item for item in process_snapshot()
            if item.group_id == process.pid and item.session_id == sid and not item.zombie]


def _signal_group(group_id: int, signum: int) -> None:
    try:
        os.killpg(group_id, signum)
    except ProcessLookupError:
        pass


async def terminate_process_tree(process: asyncio.subprocess.Process, *, grace_seconds: float = 5.0) -> None:
    """TERM then KILL the owned group, even if its leader has already exited."""
    if os.name == "nt":
        if process.returncode is None:
            try:
                killer = await asyncio.create_subprocess_exec(
                    "taskkill", "/PID", str(process.pid), "/T", "/F",
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                )
                await killer.wait()
            except OSError:
                process.kill()
        await asyncio.wait_for(process.wait(), 5.0)
        return
    if not hasattr(process, "_determinflow_identity"):
        # Compatibility for callers already holding their own group leader.
        process._determinflow_identity = process_identity(process.pid)
    if _group_members(process):
        _signal_group(process.pid, signal.SIGTERM)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + grace_seconds
        while _group_members(process) and loop.time() < deadline:
            await asyncio.sleep(0.05)
        deadline = loop.time() + 5.0
        while _group_members(process):
            _signal_group(process.pid, signal.SIGKILL)
            if loop.time() >= deadline:
                raise TimeoutError("Owned process group did not stop after SIGKILL")
            await asyncio.sleep(0.05)
    # wait() may also depend on pipe EOF; communicate is drained concurrently.
    if process.returncode is None:
        await asyncio.wait_for(process.wait(), 2.0)


async def terminate_session(session_id: int, owner: ProcessIdentity | None = None) -> None:
    """Reap an exited Executor's whole SID, including separate child groups."""
    if os.name == "nt":
        return
    if session_id == os.getsid(0):
        raise RuntimeError("Refusing to terminate the caller's OS session")
    deadline = asyncio.get_running_loop().time() + 5.0
    while True:
        leader = process_identity(session_id)
        if leader is not None and (owner is None or leader.started != owner.started):
            return
        members = [item for item in process_snapshot() if item.session_id == session_id and not item.zombie]
        if not members:
            return
        for group_id in {item.group_id for item in members}:
            group_leader = process_identity(group_id)
            if group_leader is not None and group_leader.session_id != session_id:
                continue
            _signal_group(group_id, signal.SIGKILL)
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError("Exited Executor session still has running descendants")
        await asyncio.sleep(0.05)


async def communicate_owned_process(process: asyncio.subprocess.Process, *, timeout: float,
                                    abort_requested: Callable[[], bool] | None = None) -> tuple[bytes, bytes]:
    """Drain pipes while observing timeout, ordinary abort and task cancellation."""
    communication = asyncio.create_task(process.communicate())
    deadline = asyncio.get_running_loop().time() + timeout
    try:
        while True:
            if abort_requested is not None and abort_requested():
                raise ProcessAborted
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError
            done, _ = await asyncio.wait({communication}, timeout=min(remaining, 0.1))
            if done:
                return communication.result()
    except BaseException as error:
        try:
            await finish_cleanup(terminate_process_tree(process))
        finally:
            try:
                output, stderr = await finish_cleanup(asyncio.wait_for(asyncio.shield(communication), 2.0))
                if isinstance(error, TimeoutError):
                    error.output, error.stderr = output, stderr
            finally:
                if not communication.done():
                    communication.cancel()
                    # Only an escaped descendant could still own these pipes.
                    process._transport.close()
                await finish_cleanup(asyncio.gather(communication, return_exceptions=True))
        raise
