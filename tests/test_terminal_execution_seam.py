"""Terminal execution-environment seam: PTY construction, root target, and re-resolve."""
from __future__ import annotations

import ast
import asyncio
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

from src import config
from src.core.execution.contracts import TerminalSpec
from src.core.execution.local import LocalExecutionEnvironment
from src.core.execution.resolver import execution_environment_for_target
from src.terminal.manager import RootSession, TerminalManager
from src.terminal.shell import select_shell, shell_environment

ROOT = Path(__file__).resolve().parents[1]
_ALLOWED = {
    "src/terminal/pty_process.py",
    "src/core/execution/local_terminal.py",
}
_PTY_NAME = re.compile(r"\bPtyProcess\b")
_MISSING = object()


def pty_process_references(source: str, path: str) -> list[str]:
    """Return name, attribute, import, and quoted-annotation uses of PtyProcess."""
    tree = ast.parse(source)
    hits: list[str] = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Name) and node.id == "PtyProcess":
            hits.append(f"{path}:{line}: name")
        elif isinstance(node, ast.Attribute) and node.attr == "PtyProcess":
            hits.append(f"{path}:{line}: attribute")
        elif isinstance(node, ast.alias) and (
            node.name == "PtyProcess" or node.asname == "PtyProcess"
        ):
            hits.append(f"{path}:{line}: import")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _PTY_NAME.search(node.value)
        ):
            hits.append(f"{path}:{line}: string")
    return hits


def scan_src_pty_process_names(root: Path) -> list[str]:
    hits: list[str] = []
    for file in sorted((root / "src").rglob("*.py")):
        relative = file.relative_to(root).as_posix()
        if relative in _ALLOWED:
            continue
        hits.extend(pty_process_references(file.read_text(encoding="utf-8"), relative))
    return hits


def test_src_does_not_name_pty_process_outside_implementation():
    hits = scan_src_pty_process_names(ROOT)
    assert hits == [], "\n".join(hits)


def test_string_annotation_naming_pty_process_is_rejected():
    assert pty_process_references("class T:\n    pass\n", "src/clean.py") == []
    hits = pty_process_references(
        "class T:\n    slot: \"PtyProcess | None\"\n",
        "src/quoted.py",
    )
    assert hits
    assert any(hit.endswith(": string") for hit in hits)


def _shell_home(monkeypatch, home: Path) -> None:
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ZDOTDIR", str(home))
    monkeypatch.setenv("SHELL", "/bin/bash")
    monkeypatch.setenv("BASH_SILENCE_DEPRECATION_MESSAGE", "1")
    monkeypatch.setattr(config, "CODING_PATH_SANDBOX_ENABLED", False)


def test_open_terminal_writes_command_receives_output_and_closes(tmp_path, monkeypatch):
    _shell_home(monkeypatch, tmp_path)

    async def scenario():
        chunks: list[bytes] = []
        shell_env = shell_environment()
        spec = TerminalSpec(
            shell=select_shell(shell_env),
            env=shell_env,
            cwd=str(tmp_path),
            cols=80,
            rows=24,
            output=chunks.append,
            exited=lambda _code: None,
        )
        environment = execution_environment_for_target("local", workspace_path=str(tmp_path))
        process = environment.open_terminal(spec)
        try:
            assert isinstance(process.pid, int) and process.pid > 0
            assert process.cleaned is False
            assert callable(process.write)
            assert callable(process.resize)
            assert callable(process.foreground_group)
            assert inspect.iscoroutinefunction(process.close)
            async with asyncio.timeout(8):
                while b"DF;ready" not in b"".join(chunks):
                    await asyncio.sleep(0.02)
            process.resize(80, 24)
            group = process.foreground_group()
            assert group is None or isinstance(group, int)
            process.write(b"printf 'SEAM_%s\\n' OK\r")
            async with asyncio.timeout(5):
                while b"SEAM_OK" not in b"".join(chunks):
                    await asyncio.sleep(0.02)
        finally:
            await process.close()
        assert process.cleaned is True

    asyncio.run(scenario())


def test_root_session_execution_target_defaults_to_local():
    root = RootSession("root", "/work")
    assert root.id == "root"
    assert root.workspace_path == "/work"
    assert root.execution_target == "local"


def _sessions(root_target):
    root = SimpleNamespace(
        runtime_scope="interactive",
        lifecycle_profile="task",
        _checkpoint_kind=None,
        workspace_path="/work",
        parent_id=None,
    )
    if root_target is not _MISSING:
        root.execution_target = root_target
    child = SimpleNamespace(parent_id="root", execution_target="child-only")
    sessions = SimpleNamespace(
        _storage_hold=set(),
        sessions={"root": root, "child": child},
    )

    def delegation_root(session_id):
        current = session_id
        seen: set[str] = set()
        while current and current not in seen:
            item = sessions.sessions.get(current)
            if item is None:
                return None
            if not getattr(item, "parent_id", None):
                return current
            seen.add(current)
            current = item.parent_id
        return None

    sessions._get_delegation_root = delegation_root
    sessions.get_session = sessions.sessions.get
    return sessions


def test_resolve_root_reads_execution_target_from_root_session(monkeypatch):
    monkeypatch.setattr(config, "TERMINAL_ENABLED", True)
    monkeypatch.delenv("DETERMINFLOW_RUNTIME_ROLE", raising=False)
    found = TerminalManager.resolve_root(_sessions("box-a"), "child")
    assert found.id == "root"
    assert found.workspace_path == "/work"
    assert found.execution_target == "box-a"
    missing = TerminalManager.resolve_root(_sessions(_MISSING), "root")
    assert missing.execution_target == "local"


def test_terminal_restart_resolves_execution_environment_again(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TERMINAL_ENABLED", True)
    monkeypatch.delenv("DETERMINFLOW_RUNTIME_ROLE", raising=False)
    _shell_home(monkeypatch, tmp_path)
    calls: list[tuple[str, str]] = []

    def counting(target, *, workspace_path, run_io=None):
        calls.append((target, workspace_path))
        return execution_environment_for_target(
            "local", workspace_path=workspace_path, run_io=run_io,
        )

    monkeypatch.setattr("src.terminal.session.execution_environment_for_target", counting)

    async def scenario():
        manager = TerminalManager()
        try:
            terminal = await manager.create(RootSession("root", str(tmp_path), "saved-target"))
            assert terminal.execution_target == "saved-target"
            assert calls == [("saved-target", terminal.cwd)]
            assert all(
                not isinstance(value, LocalExecutionEnvironment)
                for value in vars(terminal).values()
            )
            terminal.write("exit\r", controller="user")
            async with asyncio.timeout(8):
                while terminal.running or terminal.cleanup_pending:
                    await asyncio.sleep(0.02)
            await manager.restart("root", terminal.id)
            assert calls == [
                ("saved-target", terminal.cwd),
                ("saved-target", terminal.cwd),
            ]
            assert terminal.generation == 2
        finally:
            await manager.shutdown()

    asyncio.run(scenario())
