"""准备和回收委托会话的启动目录及工具桥参数。"""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from src import config
from src.cli_agent import FROZEN_BRIDGE_ARGUMENT
from src.cli_agent.session_tokens import session_tokens
from src.cli_agent.tool_bridge_policy import MCP_SERVER_NAME

BRIDGE_ROUTE_PREFIX = "/api/cli-bridge"
BRIDGE_SERVER_SCRIPT = Path(__file__).resolve().parents[1] / "cli_agent" / "bridge_server.py"
TOKEN_FILENAME = "session_token"
_brief_locks: WeakValueDictionary[Path, asyncio.Lock] = WeakValueDictionary()
logger = logging.getLogger(__name__)


def _child_path(directory: Path, name: str) -> Path:
    if not name or name in {".", ".."} or Path(name).name != name:
        raise ValueError("启动目录只接受单级文件名")
    return directory / name


def launch_directory(session_id: str) -> Path:
    root = Path(getattr(config, "CLI_SESSIONS_DIR", config.DATA_DIR / "cli-sessions"))
    return _child_path(root, session_id)


def prepare_launch_directory(session_id: str) -> Path:
    path = launch_directory(session_id)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("会话启动目录不能使用符号链接")
    path.chmod(0o700)
    return path


def remove_launch_directory(session_id: str) -> None:
    try:
        shutil.rmtree(launch_directory(session_id))
    except FileNotFoundError:
        pass


def write_private_file(directory: Path, name: str, content: str) -> Path:
    path = _child_path(directory, name)
    if path.is_symlink():
        raise ValueError("会话启动文件不能使用符号链接")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        path.chmod(0o600)
        handle.write(content)
    return path


def _bridge_command() -> tuple[str, list[str]]:
    if getattr(sys, "frozen", False):
        # sys.executable 是后端程序本身，桥脚本也不以文件形式存在。冻结程序不读
        # 用户站点目录和 PYTHON* 环境变量，不需要 -I。
        return sys.executable, [FROZEN_BRIDGE_ARGUMENT]
    return sys.executable, ["-I", str(BRIDGE_SERVER_SCRIPT)]


def issue_bridge_launch(session_id: str, directory: Path) -> dict[str, Any]:
    origin = str(getattr(config, "CLI_BRIDGE_BASE_URL", "") or "").strip().rstrip("/")
    origin = origin or f"http://127.0.0.1:{config.WEB_PORT}"
    url = origin if origin.endswith(BRIDGE_ROUTE_PREFIX) else origin + BRIDGE_ROUTE_PREFIX
    try:
        token_path = write_private_file(directory, TOKEN_FILENAME, session_tokens.issue(session_id))
    except (OSError, ValueError):
        revoke_bridge_launch(session_id, directory)
        raise
    command, args = _bridge_command()
    return {
        "name": MCP_SERVER_NAME,
        "command": command,
        "args": args,
        "env": {
            "DETERMINFLOW_BRIDGE_URL": url,
            "DETERMINFLOW_SESSION_TOKEN_FILE": str(token_path),
        },
    }


def revoke_bridge_launch(session_id: str, directory: Path) -> None:
    session_tokens.revoke(session_id)
    (directory / TOKEN_FILENAME).unlink(missing_ok=True)


@asynccontextmanager
async def publish_task_brief(session: Any, worktree: Path, agent_description: str) -> AsyncIterator[None]:
    path = worktree / ".determinflow" / "TASK.md"
    # 多个会话可能共用工作区，保存和回滚必须按简报路径串行。
    async with _brief_locks.setdefault(path, asyncio.Lock()):
        try:
            previous = path.read_bytes()
        except FileNotFoundError:
            previous = None
        try:
            write_task_brief(session, worktree, agent_description)
            yield
        except (Exception, asyncio.CancelledError):
            try:
                if previous is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(previous)
            except OSError:
                logger.exception("恢复委托会话的任务简报失败: %s", session.session_id)
            raise


def write_task_brief(session: Any, worktree: Path, agent_description: str = "") -> None:
    role = "Main" if session.session_type == "main" else f"Sub（父会话 {session.parent_id or '-'}）"
    lines = [
        "# DeterminFlow 任务简报",
        "",
        f"- 会话：{session.session_id}",
        f"- 身份：{role}",
        f"- Agent：{session.agent_type}" + (f"（{agent_description}）" if agent_description else ""),
        f"- 工作目录：{session.workspace_path or '-'}",
        "",
        "## 任务",
        "",
        (session.task_description or "（由对话消息给出）").strip(),
        "",
        "与 DeterminFlow 的交互只通过 `determinflow` MCP 下的工具；委派统一调用 create_sub_session。"
        if session.session_type == "main"
        else "与 DeterminFlow 的交互只通过 `determinflow` MCP 下的工具。",
        "",
    ]
    path = worktree / ".determinflow" / "TASK.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
