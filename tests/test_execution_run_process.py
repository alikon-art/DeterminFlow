"""Tests for ExecutionEnvironment.run_process (dual backend), resolver, stubs, and Rule 1."""
from __future__ import annotations

import asyncio
import sys
import time
from types import SimpleNamespace

import pytest

import src.core.execution.resolver as resolver
from src.core.execution.contracts import (
    CommandResult,
    LocalExecutionSettings,
    TerminalSpec,
)
from src.core.execution.local import LocalExecutionEnvironment
from src.core.execution.resolver import (
    execution_environment_for,
    execution_environment_for_session,
    execution_environment_for_target,
)
from tests.execution_subprocess_executor import (
    shutdown_server,
    subprocess_environment_factory,
)
from tests.seam_scan import (
    PROCESS_SEAM_GUIDANCE,
    compare_allowlist,
    scan_source,
    select_process_findings,
)

pytestmark = pytest.mark.anyio

_FAST_SECONDS = 12


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(params=["local", "subprocess"])
def execution_backend(request, monkeypatch):
    if request.param == "subprocess":
        monkeypatch.setattr(
            resolver,
            "local_environment_factory",
            subprocess_environment_factory,
        )
    return request.param


@pytest.fixture(scope="module", autouse=True)
def _shutdown_execution_subprocess():
    yield
    shutdown_server()


async def test_run_process_success_streams_cwd_and_env(tmp_path, execution_backend):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    workdir = workspace / "subdir"
    workdir.mkdir()
    environment = execution_environment_for_target(
        "local", workspace_path=str(workspace),
    )
    script = (
        "import os, sys; "
        "sys.stdout.buffer.write((os.getcwd() + '|' + os.environ.get('S1_TEST_VAR', '')).encode('utf-8')); "
        "sys.stderr.buffer.write(b'err-stream'); "
        "raise SystemExit(7)"
    )
    result = await environment.run_process(
        [sys.executable, "-c", script],
        cwd=str(workdir),
        env={"S1_TEST_VAR": "hello-s1", "PATH": ""},
        timeout=10.0,
    )
    assert result == CommandResult(
        exit_code=7,
        stdout=f"{workdir.resolve()}|hello-s1".encode("utf-8"),
        stderr=b"err-stream",
        timed_out=False,
        aborted=False,
        error=None,
    )


async def test_run_process_timeout_keeps_partial_output(tmp_path, execution_backend):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    environment = execution_environment_for_target(
        "local", workspace_path=str(workspace),
    )
    script = (
        "import sys, time; "
        "sys.stdout.buffer.write(b'before-timeout-out'); "
        "sys.stdout.buffer.flush(); "
        "sys.stderr.buffer.write(b'before-timeout-err'); "
        "sys.stderr.buffer.flush(); "
        "time.sleep(30)"
    )
    started = time.monotonic()
    result = await environment.run_process(
        [sys.executable, "-c", script],
        cwd=str(workspace),
        env=None,
        timeout=1.5,
    )
    elapsed = time.monotonic() - started
    assert result.timed_out is True
    assert result.exit_code is None
    assert result.aborted is False
    assert result.error is None
    assert b"before-timeout-out" in result.stdout
    assert b"before-timeout-err" in result.stderr
    assert elapsed < _FAST_SECONDS


async def test_run_process_missing_executable_propagates_os_error(tmp_path, execution_backend):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    missing = str(tmp_path / "definitely-missing-binary")
    environment = execution_environment_for_target(
        "local", workspace_path=str(workspace),
    )
    with pytest.raises(FileNotFoundError):
        await environment.run_process(
            [missing],
            cwd=str(workspace),
            env=None,
            timeout=5.0,
        )


async def test_resolver_target_and_session_defaults(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    target_file = workspace / "hello.txt"
    target_file.write_text("hi", encoding="utf-8")

    env = execution_environment_for_target("local", workspace_path=str(workspace))
    assert isinstance(env, LocalExecutionEnvironment)
    assert env._run_io is not None
    content = await env.read_file("hello.txt")
    assert "hi" in content

    with pytest.raises(ValueError, match="Unsupported execution target: 'remote'"):
        execution_environment_for_target("remote", workspace_path=str(workspace))

    session_without_target = SimpleNamespace(workspace_path=str(workspace))
    session_env = execution_environment_for_session(session_without_target)
    assert isinstance(session_env, LocalExecutionEnvironment)
    assert session_env._run_io is not None

    session_remote = SimpleNamespace(workspace_path=str(workspace), execution_target="remote")
    with pytest.raises(ValueError, match="Unsupported execution target: 'remote'"):
        execution_environment_for_session(session_remote)

    called_run_io = False

    async def custom_run_io(fn, *args, **kwargs):
        nonlocal called_run_io
        called_run_io = True
        return await asyncio.to_thread(fn, *args, **kwargs)

    ctx_env = execution_environment_for(
        {"workspace_path": str(workspace)}, run_io=custom_run_io,
    )
    await ctx_env.read_file("hello.txt")
    assert called_run_io is True


async def test_local_environment_opens_terminal_and_saves_upload(tmp_path):
    settings = LocalExecutionSettings(
        workspace_path=str(tmp_path),
        path_sandbox_enabled=True,
        max_file_size=1024,
    )
    env = LocalExecutionEnvironment(settings, run_io=asyncio.to_thread)

    async def _empty_chunks():
        if False:
            yield b""

    spec = TerminalSpec(
        shell="/bin/sh",
        env={},
        cwd=str(tmp_path),
        cols=80,
        rows=24,
        output=lambda _data: None,
        exited=lambda _code: None,
    )

    process = env.open_terminal(spec)
    try:
        assert isinstance(process.pid, int) and process.pid > 0
    finally:
        await process.close()
    saved = await env.save_upload(
        str(tmp_path), "a.txt", _empty_chunks(), max_bytes=1024, declared_size=0,
    )
    assert saved.status == "saved"
    assert saved.size == 0
    assert (tmp_path / "attachments" / "a.txt").is_file()


def test_scanner_flags_run_process_and_open_terminal_outside_allowlist():
    source = """
async def rogue(x, spec):
    await x.run_process(["echo", "hi"], cwd=".", env=None, timeout=5)
    return x.open_terminal(spec)
"""
    findings = select_process_findings(scan_source(source, "src/rogue.py"))
    assert findings == [
        ("src/rogue.py", "rogue", "open_terminal", 1),
        ("src/rogue.py", "rogue", "run_process", 1),
    ]
    errors = compare_allowlist(findings, {}, {}, {}, seam_guidance=PROCESS_SEAM_GUIDANCE)
    assert len(errors) == 2
    assert any("src/rogue.py rogue run_process" in err for err in errors)
    assert any("src/rogue.py rogue open_terminal" in err for err in errors)

    defs_only = """
class Impl:
    async def run_process(self, argv, *, cwd, env, timeout):
        return None

    def open_terminal(self, spec):
        return None
"""
    assert select_process_findings(scan_source(defs_only, "src/impl.py")) == []


def test_compare_allowlist_supports_platform_table_and_detects_overlaps():
    key = ("src/platform_tool.py", "run_it", "subprocess.run")
    actual = [(*key, 1)]
    assert compare_allowlist(actual, {}, {}, {key: 1}, seam_guidance=PROCESS_SEAM_GUIDANCE) == []

    overlap_errors = compare_allowlist(
        actual, {key: 1}, {}, {key: 1}, seam_guidance=PROCESS_SEAM_GUIDANCE,
    )
    assert len(overlap_errors) == 1
    assert "both FROZEN and PLATFORM" in overlap_errors[0]
