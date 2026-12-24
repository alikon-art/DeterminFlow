"""Agent access to the controller's persistent, root-owned terminals."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING, Annotated, Literal
from weakref import WeakKeyDictionary

from langchain_core.tools import StructuredTool
from pydantic import Field

from src.session.context import get_session_context
from src.session_runtime.features import terminal_root_eligible
from src.terminal import manager as terminal_service
from src.terminal.manager import RootSession
from src.terminal.session import Terminal, TerminalError, WritePosition
from src.tools.coding_tools import authorize_command

if TYPE_CHECKING:
    from src.agent.session import AgentSession

logger = logging.getLogger(__name__)
TERMINAL_TOOL_NAMES = frozenset({
    "terminal_list", "terminal_run", "terminal_write", "terminal_read", "terminal_stop",
})
_POLL_SECONDS = 0.1
_IDLE_SECONDS = 2
_READ_BYTES = 64 * 1024
_RUN_BYTES = 16 * 1024
_CURSORS: WeakKeyDictionary[Terminal, dict[str, tuple[int, int]]] = WeakKeyDictionary()
_KEYS = {
    "enter": "\r", "tab": "\t", "esc": "\x1b", "backspace": "\x7f",
    "up": "\x1b[A", "down": "\x1b[B", "right": "\x1b[C", "left": "\x1b[D",
    "home": "\x1b[H", "end": "\x1b[F", "delete": "\x1b[3~",
    "pageup": "\x1b[5~", "pagedown": "\x1b[6~",
    **{f"ctrl+{chr(97 + index)}": chr(index + 1) for index in range(26)},
}


def terminal_caller_eligible(session: AgentSession | None) -> bool:
    return (
        session is not None and session.runtime_kind == "native" and bool(session.workspace_path)
        and terminal_root_eligible(
            runtime_scope=session.runtime_scope, lifecycle_profile=session.lifecycle_profile,
            checkpoint_kind=session._checkpoint_kind,
        )
    )


def _failure(message: str, **details) -> dict:
    return {"ok": False, "error": message, **details}


def _busy(term: Terminal) -> dict:
    return _failure("终端忙碌或输入行已被占用，请切换终端或先中断", foreground=term.as_dict(check_foreground=True)["foreground"])


def _tail(text: str, byte_limit: int) -> str:
    return text.encode("utf-8")[-byte_limit:].decode("utf-8", errors="ignore")


def _output(text: str, *, lines: int, byte_limit: int) -> dict:
    all_lines = text.splitlines(keepends=True)
    tail = _tail("".join(all_lines[-lines:]), byte_limit)
    return {"output": tail, "total_lines": len(all_lines), "truncated": len(tail) < len(text)}


def _pattern(expression: str | None) -> re.Pattern | None:
    try:
        return re.compile(expression) if expression is not None else None
    except re.error as error:
        raise TerminalError(400, f"无效的正则表达式: {error}") from error


def _key_text(key: str) -> str:
    if (value := _KEYS.get(key.lower())) is None:
        raise TerminalError(400, f"不支持的终端按键: {key}")
    return value


def _validation_error(_error) -> str:
    return json.dumps(_failure("终端工具参数无效"), ensure_ascii=False)


def _tool_result(method):
    @wraps(method)
    async def invoke(*args, **kwargs):
        try:
            return await method(*args, **kwargs)
        except TerminalError as error:
            return _failure(str(error))
        except Exception:
            logger.exception("Terminal tool failed: %s", method.__name__)
            return _failure("终端操作失败")

    return invoke


def _command_text(term: Terminal, command: str, position: WritePosition) -> str | None:
    boundary = term.boundary(position)
    if term.boundaries:
        if boundary is None or boundary.start_text_offset is None:
            return None
        window = term.read_text(offset=boundary.start_text_offset, generation=position.generation)
        if boundary.end_text_offset is not None:
            return window.text[:max(0, boundary.end_text_offset - window.start_offset)]
        return window.text

    window = term.read_text(offset=position.text_offset, generation=position.generation)
    if not window.cursor_reset:
        first, newline, rest = window.text.partition("\n")
        if newline and first == command:
            return rest
        if not newline and command.startswith(first):
            return None
    return window.text


class TerminalTools:
    def __init__(self, sessions, approval_manager):
        self.sessions = sessions
        self.approval_manager = approval_manager

    def _caller(self) -> tuple[AgentSession, RootSession]:
        context = get_session_context()
        session_id = context.get("session_id", "")
        root = terminal_service.terminal_manager.resolve_root(self.sessions, session_id)
        caller = context.get("session")
        if (
            context.get("runtime_scope") != "interactive" or not terminal_caller_eligible(caller)
            or caller.session_id != session_id
        ):
            raise TerminalError(404, "当前会话不能使用终端工具")
        return caller, root

    async def terminal_list(self) -> dict:
        """列出当前委派树共享的终端，包含工作目录、运行状态和前台程序。"""
        _, root = self._caller()
        return {"ok": True, "terminals": [
            term.as_dict(check_foreground=True) for term in terminal_service.terminal_manager.list(root.id)
        ]}

    async def terminal_run(
        self,
        command: Annotated[str, Field(description="一行 shell 命令")],
        terminal_id: str | None = None,
        cwd: Annotated[str | None, Field(description="仅在新建终端时使用")] = None,
        wait: Literal["exit", "pattern", "none"] = "exit",
        pattern: Annotated[str | None, Field(description="wait=pattern 时匹配命令输出的正则表达式")] = None,
        timeout_seconds: Annotated[float, Field(ge=0, le=600)] = 30,
    ) -> dict:
        """在共享终端运行长驻、交互或需要用户看到过程的命令。短暂的一次性命令用 execute_command。
        wait=pattern 可等待就绪文本，wait=none 写入后立即返回。超时保留运行中的进程。
        ended="idle" 表示无命令边界的终端输出静默，不代表命令已结束。
        """
        caller, root = self._caller()

        def aborted() -> bool:
            return caller._abort_requested

        if aborted():
            return _failure("命令执行已取消")
        # One submitted line corresponds to one shell command sequence. Send
        # literal control keys separately instead of letting line editing act
        # on characters inside an approved command.
        if re.search(r"[\x00-\x1f\x7f]", command):
            return _failure("请输入一行 shell 命令，控制键请用 terminal_write")
        expression = _pattern(pattern)
        if wait == "pattern" and expression is None:
            return _failure("wait=pattern 时必须提供 pattern")

        manager = terminal_service.terminal_manager
        if terminal_id is not None:
            term = manager.get(root.id, terminal_id)
        else:
            term = max(
                (item for item in manager.list(root.id) if item.last_agent_use and item.is_idle()),
                key=lambda item: item.last_agent_use, default=None,
            )
            if term is None:
                words = command.split(maxsplit=1)
                term = await manager.create(root, name=words[0] if words else None, cwd=cwd)

        if aborted():
            return _failure("命令执行已取消")
        if not term.is_idle():
            return _busy(term)

        generation = term.generation
        directory = term.current_cwd or term.cwd
        rejection = await authorize_command(
            command, workspace_path=directory, display_directory=directory,
            session_id=caller.session_id, tool_name="terminal_run",
            approval_manager=self.approval_manager, abort_requested=aborted,
        )
        if rejection is not None:
            return _failure(rejection["error"])
        if aborted():
            return _failure("命令执行已取消")

        _, current_root = self._caller()
        if current_root.id != root.id:
            return _failure("终端所属会话已变化")
        term = manager.get(root.id, term.id)
        if term.generation != generation or (term.current_cwd or term.cwd) != directory:
            return _failure("终端已重启或工作目录已变化，请重新运行")
        try:
            position = manager.begin_command(root.id, term.id, command)
        except TerminalError as error:
            if error.status == 409:
                return _busy(term)
            raise

        try:
            if wait == "none":
                ended, exit_code, running = "none", None, True
            else:
                ended, exit_code, running = await self._wait_for_command(
                    term, command, position, wait, expression, timeout_seconds, aborted,
                )
            return {
                "ok": True, "terminal_id": term.id, "command_seq": position.command_seq,
                "ended": ended, "exit_code": exit_code, "still_running": running,
                **_output("\n".join(term.screen_lines()), lines=200, byte_limit=_RUN_BYTES),
            }
        except asyncio.CancelledError:
            self._interrupt(term, position)
            raise
        finally:
            manager.release_command(root.id, term.id, position)

    @staticmethod
    def _interrupt(term: Terminal, position: WritePosition) -> bool:
        try:
            return not term.closing and term.interrupt(position=position)
        except TerminalError:
            logger.warning("Terminal command interrupted during PTY shutdown: %s", term.id, exc_info=True)
            return False

    async def _wait_for_command(
        self, term: Terminal, command: str, position: WritePosition, wait: str,
        expression: re.Pattern | None, timeout: float, aborted: Callable[[], bool],
    ) -> tuple[str, int | None, bool | None]:
        loop = asyncio.get_running_loop()
        started = loop.time()
        deadline = started + timeout
        last_pattern_offset = None
        while True:
            if term.generation != position.generation:
                raise TerminalError(409, "等待期间终端已重启")
            boundary = term.boundary(position) if term.boundaries else None
            exit_code = boundary.exit_code if boundary is not None else None
            completed = exit_code is not None or not term.running
            if aborted():
                interrupted = self._interrupt(term, position)
                running = False if completed else True if interrupted or term.boundaries else None
                return "stopped", exit_code, running
            if expression is not None and wait == "pattern":
                progress = (term.text.end, boundary)
                if progress != last_pattern_offset:
                    last_pattern_offset = progress
                    text = _command_text(term, command, position)
                    if text is not None and expression.search(_tail(text, _READ_BYTES)):
                        return "pattern", exit_code, not completed
            if completed:
                if not term.running and term.boundaries and exit_code is None:
                    exit_code = term.exit_code
                return "exit", exit_code, False

            now = loop.time()
            next_check = min(deadline, now + _POLL_SECONDS)
            if wait == "exit" and not term.boundaries:
                idle_deadline = max(term.last_output, started) + _IDLE_SECONDS
                if idle_deadline <= min(now, deadline):
                    return "idle", None, None
                next_check = min(next_check, idle_deadline)
            if now >= deadline:
                return "timeout", None, True
            await term.wait_progress(next_check - now)

    async def terminal_write(
        self, terminal_id: str, text: str | None = None, keys: list[str] | None = None,
    ) -> dict:
        """向共享终端输入文本或按键，用于回答正在运行的程序。文本先发送，再按顺序发送 keys。"""
        _, root = self._caller()
        data = (text or "") + "".join(_key_text(key) for key in (keys or []))
        if not data:
            return _failure("必须提供非空 text 或 keys")
        terminal_service.terminal_manager.write(root.id, terminal_id, data, controller="agent")
        return {"ok": True}

    async def terminal_read(
        self, terminal_id: str, lines: Annotated[int, Field(ge=1, le=1000)] = 100,
        since_last_read: bool = False, wait_ms: Annotated[int, Field(ge=0, le=60000)] = 0,
        pattern: str | None = None,
    ) -> dict:
        """读取终端纯文本。since_last_read 按调用会话返回增量，可等待新输出或匹配正则。"""
        caller, root = self._caller()
        term = terminal_service.terminal_manager.get(root.id, terminal_id)
        expression = _pattern(pattern)
        cursors = _CURSORS.setdefault(term, {})
        generation, offset = cursors.get(caller.session_id, (None, None)) if since_last_read else (None, None)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_ms / 1000
        started_at = (term.generation, term.text.end)
        rendered_at = None
        while True:
            if caller._abort_requested:
                return _failure("终端读取已取消")
            if term.closing:
                return _failure("终端正在关闭")
            if expression is not None:
                progress = (term.generation, term.raw.end, term.text.end, term.cols, term.rows)
                if rendered_at != progress:
                    rendered_at = progress
                    text = (
                        term.read_text(offset=offset, generation=generation).text
                        if since_last_read else "\n".join(term.screen_lines())
                    )
                    if expression.search(_tail(text, _READ_BYTES)):
                        ended = "pattern"
                        break
            if not wait_ms or not term.running or (
                expression is None and (term.generation, term.text.end) != started_at
            ):
                ended = "none"
                break
            remaining = deadline - loop.time()
            if remaining <= 0:
                ended = "timeout"
                break
            await term.wait_progress(min(remaining, _POLL_SECONDS))

        window = term.read_text(offset=offset, generation=generation)
        text = window.text if since_last_read else "\n".join(term.screen_lines())
        cursors[caller.session_id] = (term.generation, window.end_offset)
        status = term.as_dict(check_foreground=True)
        return {
            "ok": True, **_output(text, lines=lines, byte_limit=_READ_BYTES),
            "busy": status["busy"], "foreground": status["foreground"],
            "ended": ended, "cursor_reset": window.cursor_reset,
        }

    async def terminal_stop(self, terminal_id: str, mode: Literal["interrupt", "close"]) -> dict:
        """interrupt 发送 Ctrl+C 并保留终端，close 关闭终端并回收进程。"""
        _, root = self._caller()
        manager = terminal_service.terminal_manager
        if mode == "interrupt":
            manager.interrupt(root.id, terminal_id)
        else:
            await manager.close(root.id, terminal_id)
        return {"ok": True}


def is_terminal_tool(tool: StructuredTool) -> bool:
    return tool.name in TERMINAL_TOOL_NAMES and bool((getattr(tool, "metadata", None) or {}).get("session_terminal"))


def create_terminal_tool(name: str, session_manager, approval_manager=None) -> StructuredTool:
    handler = getattr(TerminalTools(session_manager, approval_manager), name)
    return StructuredTool.from_function(
        coroutine=_tool_result(handler), handle_validation_error=_validation_error,
        metadata={"provider_schema_strict": False, "session_terminal": True},
    )
