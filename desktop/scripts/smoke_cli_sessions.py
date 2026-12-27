"""Run one CLI session in the packaged Full backend with a stand-in for Claude Code.

It covers what only the packaged program can show: the bundled plugins are installed, their CLI
runtimes are listed, and a CLI process reaches a DeterminFlow tool through the tool bridge.
No real CLI and no login is used, and the user's home directory is not touched.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import sys
import tempfile
import time
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from desktop.scripts.fake_claude_cli import ANSWER, TOOL
from desktop.scripts.smoke_backend import (
    _request_json,
    _seed_smoke_model,
    running_backend,
)

LOGGER = logging.getLogger("desktop.smoke_cli_sessions")
FAKE_CLI = Path(__file__).with_name("fake_claude_cli.py")
OFFICIAL_PLUGINS = {"bishu-novel", "browser", "cli-agents", "public-api"}
CLI_RUNTIMES = {"cli_antigravity", "cli_claude", "cli_codex", "cli_cursor", "cli_grok"}
PROVIDER_ID = "cli-smoke"
# Variables that would point the stand-in or the plugin at the user's own accounts.
_ACCOUNT_PREFIXES = ("ANTHROPIC_", "CLAUDE", "DF_", "DETERMINFLOW_", "AI_COMPANY_")


def install_fake_cli(directory: Path) -> Path:
    """Make the stand-in startable by path, like an installed CLI."""
    directory.mkdir(parents=True)
    if sys.platform != "win32":
        program = directory / "claude"
        command = shlex.join([sys.executable, str(FAKE_CLI)])
        program.write_text(f'#!/bin/sh\nexec {command} "$@"\n', encoding="utf-8")
        program.chmod(0o755)
        return program

    # The Claude SDK refuses batch files, so wrap the script in the .exe launcher pip ships.
    from pip._vendor.distlib.scripts import ScriptMaker

    source = directory / "source"
    source.mkdir()
    # Without this first line the maker copies the script and makes no .exe.
    (source / "claude.py").write_bytes(b"#!python\n" + FAKE_CLI.read_bytes())
    maker = ScriptMaker(str(source), str(directory))
    maker.executable = sys.executable
    maker.make("claude.py")
    return directory / "claude.exe"


def shell_environment(executable: Path, home: Path) -> dict[str, str]:
    """The settings the desktop shell passes, with a private home directory."""
    environment = {
        name: value for name, value in os.environ.items() if not name.upper().startswith(_ACCOUNT_PREFIXES)
    }
    environment.update({
        "CLI_AGENT_SESSIONS_ENABLED": "true",
        "CORS_ALLOW_ALL": "false",
        "HOME": str(home),
        "PATH": os.pathsep.join(filter(None, (str(executable.parent), environment.get("PATH")))),
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
        "USERPROFILE": str(home),
    })
    return environment


def check_plugins(base_url: str) -> None:
    plugins = {item["id"]: item for item in _request_json(f"{base_url}/api/plugins")["plugins"]}
    states = {
        plugin_id: plugins.get(plugin_id, {}).get("runtime_status", "missing") for plugin_id in sorted(OFFICIAL_PLUGINS)
    }
    if set(states.values()) != {"running"}:
        raise RuntimeError(f"官方插件没有全部运行: {states}")


def check_runtimes(base_url: str) -> None:
    runtimes = {item["kind"]: item for item in _request_json(f"{base_url}/api/runtimes")["runtimes"]}
    unavailable = {
        kind: runtimes.get(kind, {}).get("unavailable_reason", "missing")
        for kind in sorted(CLI_RUNTIMES)
        if not runtimes.get(kind, {}).get("available")
    }
    if unavailable:
        raise RuntimeError(f"CLI 运行时不可用: {unavailable}")


def run_session(base_url: str, cli_path: Path, timeout: float) -> None:
    _request_json(f"{base_url}/api/model-providers", method="POST", payload={
        "provider_id": PROVIDER_ID,
        "name": "CLI Smoke",
        "provider_type": "cli_agent",
        "cli": "claude",
        "cli_path": str(cli_path),
        "models": ["smoke"],
    })
    status = _request_json(
        f"{base_url}/api/model-providers/{PROVIDER_ID}/cli-status", method="POST", payload={}, timeout=60,
    )
    if status.get("status") != "ready":
        raise RuntimeError(f"CLI 供应商没有就绪: {status}")
    created = _request_json(
        f"{base_url}/api/sessions/main/new", method="POST", payload={"model_id": f"{PROVIDER_ID}:smoke"}, timeout=60,
    )
    session_id = created.get("session_id")
    if not session_id:
        raise RuntimeError(f"CLI 会话没有创建: {created}")
    _request_json(
        f"{base_url}/api/sessions/{session_id}/message", method="POST", payload={"message": "smoke"}, timeout=timeout,
    )

    deadline = time.monotonic() + timeout
    while True:
        session = _request_json(f"{base_url}/api/sessions/{session_id}", timeout=30)
        messages = session["messages"]
        if any(item.get("type") == "assistant" and ANSWER in str(item.get("content")) for item in messages):
            break
        if session.get("failed_turn") or time.monotonic() > deadline:
            shown = {name: session.get(name) for name in ("status", "failed_turn", "messages")}
            raise RuntimeError(f"CLI 会话没有完成: {json.dumps(shown, ensure_ascii=False)[-3000:]}")
        time.sleep(0.25)
    if not any(item.get("type") == "tool" and item.get("name") == TOOL for item in messages):
        raise RuntimeError(f"会话记录里没有工具桥调用 {TOOL}: {json.dumps(messages, ensure_ascii=False)[-3000:]}")


def smoke_cli_sessions(executable: Path, timeout: float = 60.0) -> None:
    with tempfile.TemporaryDirectory(
        prefix="determinflow-cli-smoke-", ignore_cleanup_errors=sys.platform == "win32",
    ) as root:
        user_root = Path(root) / "user data"
        home = Path(root) / "home"
        user_root.mkdir()
        home.mkdir()
        _seed_smoke_model(user_root)
        cli_path = install_fake_cli(Path(root) / "fake cli")
        environment = shell_environment(executable, home)
        with running_backend(executable, user_root, timeout=timeout, environment=environment) as base_url:
            check_plugins(base_url)
            check_runtimes(base_url)
            run_session(base_url, cli_path, timeout)
    LOGGER.info("冻结后端的官方插件、CLI 运行时和经工具桥的 CLI 会话验证通过")


def main() -> int:
    default_name = "determinflow-backend.exe" if sys.platform == "win32" else "determinflow-backend"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "executable",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "runtime" / "backend" / default_name,
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    options = parser.parse_args()
    smoke_cli_sessions(options.executable.resolve(), timeout=options.timeout)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
