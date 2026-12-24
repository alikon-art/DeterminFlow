"""run_shell and resolve_directory on the local and subprocess environments."""
from __future__ import annotations

import asyncio
import shlex
import sys
import time
from pathlib import Path

import pytest

from src.core.execution.contracts import CommandResult, DirectoryResolution, LocalExecutionSettings
from src.core.execution.local import LocalExecutionEnvironment
from tests.execution_subprocess_executor import (
    SubprocessExecutionEnvironment,
    server_pid,
    shutdown_server,
)

pytestmark = pytest.mark.anyio

_SLEEP_SECONDS = 30
_FAST_SECONDS = 12


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module", autouse=True)
def _shutdown_execution_subprocess():
    yield
    shutdown_server()


async def _run_io(func, *args, **kwargs):
    return await asyncio.to_thread(func, *args, **kwargs)


def _settings(workspace: Path) -> LocalExecutionSettings:
    return LocalExecutionSettings(
        workspace_path=str(workspace),
        path_sandbox_enabled=True,
        max_file_size=1024 * 1024,
    )


def _environment(backend, settings):
    if backend == "local":
        return LocalExecutionEnvironment(settings, run_io=_run_io)
    return SubprocessExecutionEnvironment(settings, run_io=_run_io)


def _python_command(source: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(source)}"


@pytest.mark.parametrize("backend", ["local", "subprocess"])
async def test_run_shell_returns_exact_streams_and_exit_code(tmp_path, backend):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    environment = _environment(backend, _settings(workspace))
    await environment.resolve_directory("")
    command = _python_command(
        "import sys; "
        "sys.stdout.buffer.write(b'out-bytes'); "
        "sys.stderr.buffer.write(b'err-bytes'); "
        "raise SystemExit(3)"
    )
    result = await environment.run_shell(
        command,
        directory=str(workspace.resolve()),
        timeout=10,
        abort_requested=None,
    )
    assert result == CommandResult(
        exit_code=3,
        stdout=b"out-bytes",
        stderr=b"err-bytes",
        timed_out=False,
        aborted=False,
        error=None,
    )


@pytest.mark.parametrize("backend", ["local", "subprocess"])
async def test_run_shell_timeout_keeps_output_written_before_sleep(tmp_path, backend):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    environment = _environment(backend, _settings(workspace))
    await environment.resolve_directory("")
    command = _python_command(
        "import sys, time; "
        "sys.stdout.buffer.write(b'before-timeout'); "
        "sys.stdout.buffer.flush(); "
        "time.sleep(30)"
    )
    started = time.monotonic()
    result = await environment.run_shell(
        command,
        directory=str(workspace.resolve()),
        timeout=3,
        abort_requested=None,
    )
    elapsed = time.monotonic() - started
    assert result.timed_out is True
    assert result.aborted is False
    assert result.error is None
    assert b"before-timeout" in result.stdout
    assert elapsed < _FAST_SECONDS
    assert elapsed < _SLEEP_SECONDS


@pytest.mark.parametrize("backend", ["local", "subprocess"])
async def test_run_shell_abort_after_ready_marker(tmp_path, backend):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ready = tmp_path / "ready"
    environment = _environment(backend, _settings(workspace))
    await environment.resolve_directory("")
    command = _python_command(
        "import pathlib, sys, time; "
        f"pathlib.Path({str(ready)!r}).write_bytes(b'ready'); "
        "sys.stdout.buffer.write(b'ready'); "
        "sys.stdout.buffer.flush(); "
        "time.sleep(30)"
    )

    def abort_requested():
        return ready.is_file()

    started = time.monotonic()
    result = await environment.run_shell(
        command,
        directory=str(workspace.resolve()),
        timeout=25,
        abort_requested=abort_requested,
    )
    elapsed = time.monotonic() - started
    assert result.aborted is True
    assert result.timed_out is False
    assert result.error is None
    assert elapsed < _FAST_SECONDS


async def test_run_shell_cancellation_keeps_the_same_server(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ready = tmp_path / "ready"
    environment = SubprocessExecutionEnvironment(_settings(workspace), _run_io)
    await environment.resolve_directory("")
    pid = server_pid()
    assert pid is not None
    command = _python_command(
        "import pathlib, sys, time; "
        f"pathlib.Path({str(ready)!r}).write_bytes(b'ready'); "
        "sys.stdout.buffer.write(b'ready'); "
        "sys.stdout.buffer.flush(); "
        "time.sleep(30)"
    )
    task = asyncio.create_task(environment.run_shell(
        command,
        directory=str(workspace.resolve()),
        timeout=25,
        abort_requested=None,
    ))
    try:
        deadline = time.monotonic() + 10
        while not ready.is_file():
            if task.done() or time.monotonic() >= deadline:
                raise AssertionError("command did not write the ready marker")
            await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    started = time.monotonic()
    resolved = await environment.resolve_directory("")
    assert time.monotonic() - started < _FAST_SECONDS
    assert resolved == DirectoryResolution(
        ok=True, error="", directory=str(workspace.resolve()),
    )
    assert server_pid() == pid


@pytest.mark.parametrize("backend", ["local", "subprocess"])
async def test_resolve_directory_empty_workspace(backend):
    settings = LocalExecutionSettings(
        workspace_path="", path_sandbox_enabled=True, max_file_size=1024,
    )
    result = await _environment(backend, settings).resolve_directory("")
    assert result == DirectoryResolution(ok=False, error="未配置 workspace 路径")


@pytest.mark.parametrize("backend", ["local", "subprocess"])
async def test_resolve_directory_empty_cwd_returns_workspace(tmp_path, backend):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    result = await _environment(backend, _settings(workspace)).resolve_directory("")
    assert result == DirectoryResolution(
        ok=True, error="", directory=str(workspace.resolve()),
    )


@pytest.mark.parametrize("backend", ["local", "subprocess"])
async def test_resolve_directory_outside_workspace(tmp_path, backend):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    result = await _environment(backend, _settings(workspace)).resolve_directory("../outside")
    assert result == DirectoryResolution(ok=False, error="路径穿越检测失败: ../outside")
