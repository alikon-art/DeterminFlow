"""Controller-local registry and root-scoped API shared by Web and agent tools."""
from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from src import config
from src.agent.session_access import access_session
from src.core.principal import OPERATOR, Principal
from src.core.process_groups import finish_cleanup
from src.projects.scope import is_project_scope, resolve_project_scope
from src.projects.store import ProjectError
from src.session_runtime.features import terminal_root_eligible
from src.terminal.session import (
    DEFAULT_COLS, DEFAULT_ROWS, MAX_SIZE, CommandBoundary, Controller, Terminal, TerminalError, TextWindow, WritePosition,
)

logger = logging.getLogger(__name__)
MAX_PER_ROOT = 8
MAX_TERMINALS = 32


@dataclass(frozen=True)
class RootSession:
    id: str
    workspace_path: str | None
    execution_target: str = "local"


def validate_size(cols: int, rows: int) -> None:
    if any(type(value) is not int or not 1 <= value <= MAX_SIZE for value in (cols, rows)):
        raise TerminalError(400, f"终端的列数和行数必须是 1 到 {MAX_SIZE} 的整数")


class TerminalManager:
    def __init__(self):
        self._terminals: dict[str, Terminal] = {}
        self._blocked: Counter[str] = Counter()
        self._stopping = False
        self._background: set[asyncio.Task] = set()
        self._events: set[str] = set()

    @staticmethod
    def resolve_root(sessions, session_id: str, *, principal: Principal = OPERATOR) -> RootSession:
        if not config.terminal_enabled() or sessions is None or not session_id:
            raise TerminalError(404, "终端功能不可用")
        if is_project_scope(session_id):
            try:
                scope = resolve_project_scope(session_id, principal=principal)
            except ProjectError as error:
                raise TerminalError(400, f"项目文件夹不可用：{error}") from error
            if scope is None:
                raise TerminalError(404, "项目不存在")
            return RootSession(scope.id, scope.workspace_path, scope.execution_target)
        if session_id in sessions._storage_hold:
            raise TerminalError(404, "终端所属会话不可用")
        root_id = sessions._get_delegation_root(session_id)
        root = access_session(sessions, root_id, principal=principal, check_entry=False) if root_id is not None else None
        if root is None or not terminal_root_eligible(
            runtime_scope=root.runtime_scope,
            lifecycle_profile=root.lifecycle_profile,
            checkpoint_kind=root._checkpoint_kind,
        ):
            raise TerminalError(404, "终端所属会话不可用")
        # 根会话对象没有 execution_target，或者这个值为空时，按本机执行位置填入。
        target = getattr(root, "execution_target", None) or "local"
        return RootSession(root_id, root.workspace_path, target)

    def start(self) -> None:
        self._stopping = False

    def _background_task(self, coroutine) -> None:
        task = asyncio.create_task(coroutine)
        self._background.add(task)
        task.add_done_callback(self._background_done)

    def _background_done(self, task: asyncio.Task) -> None:
        self._background.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("Terminal background operation failed", exc_info=error)

    def _changed(self, root_id: str) -> None:
        if root_id not in self._events:
            self._events.add(root_id)
            self._background_task(self._emit_changed(root_id))

    async def _emit_changed(self, root_id: str) -> None:
        from src.web.event_bus import event_bus

        self._events.discard(root_id)
        await event_bus.emit_event({"type": "terminal_changed", "root_session_id": root_id})

    def _by_root(self, root_id: str) -> list[Terminal]:
        return [term for term in self._terminals.values() if term.root_session_id == root_id]

    def owns_terminals(self, root_id: str) -> bool:
        return any(term.root_session_id == root_id for term in self._terminals.values())

    def running_roots(self) -> set[str]:
        return {term.root_session_id for term in self._terminals.values() if term.cleanup_pending}

    @contextmanager
    def block_root(self, root_id: str):
        self._blocked[root_id] += 1
        try:
            yield
        finally:
            self._blocked[root_id] -= 1
            if not self._blocked[root_id]:
                del self._blocked[root_id]

    def _check_start(self, root_id: str) -> None:
        if not config.terminal_enabled():
            raise TerminalError(404, "终端功能不可用")
        if self._stopping or self._blocked[root_id]:
            raise TerminalError(409, "终端所属会话正在删除或服务正在关闭")

    def list(self, root_id: str) -> list[Terminal]:
        return [term for term in self._by_root(root_id) if not term.closing]

    def get(self, root_id: str, terminal_id: str) -> Terminal:
        terminal = self._terminals.get(terminal_id)
        if terminal is None or terminal.root_session_id != root_id or terminal.closing:
            raise TerminalError(404, "终端不存在")
        return terminal

    @staticmethod
    def _cwd(workspace: str | None, cwd: str | None) -> str:
        from src.tools.coding_tools import _validate_and_resolve_path

        try:
            if cwd is None:
                if not workspace:
                    raise TerminalError(400, "根会话未配置工作目录")
                path = Path(workspace).resolve()
            else:
                valid, message, path = _validate_and_resolve_path(workspace or "", cwd)
                if not valid:
                    raise TerminalError(400, message)
            if path is None or not path.is_dir():
                raise TerminalError(400, "终端工作目录不存在")
        except (OSError, RuntimeError, ValueError) as error:
            raise TerminalError(400, f"终端工作目录无效: {error}") from error
        return str(path)

    async def create(
        self, root: RootSession, *, name: str | None = None, cwd: str | None = None,
        cols: int = DEFAULT_COLS, rows: int = DEFAULT_ROWS,
    ) -> Terminal:
        self._check_start(root.id)
        validate_size(cols, rows)
        if len(self._terminals) >= MAX_TERMINALS or len(self._by_root(root.id)) >= MAX_PER_ROOT:
            raise TerminalError(409, "终端数量已达上限")
        directory = self._cwd(root.workspace_path, cwd)
        terminal_id = "t_" + uuid4().hex
        try:
            terminal = Terminal(
                terminal_id, root.id, directory, name, cols, rows, self._changed,
                root.execution_target,
            )
            terminal.start()
        except OSError as error:
            raise TerminalError(409, f"终端无法启动: {error}") from error
        self._terminals[terminal_id] = terminal
        await terminal.wait_ready()
        if terminal.closing:
            raise TerminalError(404, "终端已关闭")
        return terminal

    def rename(self, root_id: str, terminal_id: str, name: str) -> Terminal:
        terminal = self.get(root_id, terminal_id)
        terminal.name = name
        terminal.publish_status()
        return terminal

    async def restart(self, root_id: str, terminal_id: str) -> Terminal:
        self._check_start(root_id)
        terminal = self.get(root_id, terminal_id)
        if terminal.running:
            raise TerminalError(409, "终端仍在运行")
        self._cwd(terminal.cwd, None)
        try:
            terminal.start()
        except OSError as error:
            raise TerminalError(409, f"终端无法重启: {error}") from error
        await terminal.wait_ready()
        if terminal.closing:
            raise TerminalError(404, "终端已关闭")
        return terminal

    def write(self, root_id: str, terminal_id: str, text: str, *, controller: Controller) -> WritePosition:
        return self.get(root_id, terminal_id).write(text, controller=controller)

    def begin_command(self, root_id: str, terminal_id: str, command: str) -> WritePosition:
        return self.get(root_id, terminal_id).begin_command(command)

    def release_command(self, root_id: str, terminal_id: str, position: WritePosition) -> None:
        terminal = self._terminals.get(terminal_id)
        if terminal is not None and terminal.root_session_id == root_id:
            terminal.release_command(position)

    def read_text(self, root_id: str, terminal_id: str, *, offset: int | None = None,
                  generation: int | None = None) -> TextWindow:
        return self.get(root_id, terminal_id).read_text(offset=offset, generation=generation)

    def screen_lines(self, root_id: str, terminal_id: str) -> list[str]:
        return self.get(root_id, terminal_id).screen_lines()

    async def wait_boundary(
        self, root_id: str, terminal_id: str, position: WritePosition, *, timeout: float,
        phase: Literal["start", "end"] = "end",
    ) -> CommandBoundary | None:
        return await self.get(root_id, terminal_id).wait_boundary(position, timeout=timeout, phase=phase)

    def interrupt(self, root_id: str, terminal_id: str, *, position: WritePosition | None = None) -> bool:
        return self.get(root_id, terminal_id).interrupt(position=position)

    async def _close(self, terminal: Terminal) -> None:
        await terminal.close()
        if self._terminals.pop(terminal.id, None) is not None:
            self._changed(terminal.root_session_id)

    async def close(self, root_id: str, terminal_id: str) -> None:
        terminal = self._terminals.get(terminal_id)
        if terminal is None or terminal.root_session_id != root_id:
            raise TerminalError(404, "终端不存在")
        try:
            await finish_cleanup(self._close(terminal))
        except (OSError, TimeoutError) as error:
            raise TerminalError(409, f"终端关闭失败: {error}") from error

    async def _close_many(self, terminals: Iterable[Terminal]) -> None:
        selected = tuple(terminals)
        for terminal in selected:
            terminal.closing = True
        results = await asyncio.gather(*(self._close(terminal) for terminal in selected), return_exceptions=True)
        errors = [result for result in results if isinstance(result, Exception)]
        if errors:
            raise ExceptionGroup("终端关闭失败", errors)

    async def close_root(self, root_id: str) -> None:
        try:
            await finish_cleanup(self._close_many(self._by_root(root_id)))
        except ExceptionGroup as errors:
            expected, unexpected = errors.split((OSError, TimeoutError))
            if unexpected is not None:
                raise unexpected
            raise TerminalError(409, "根会话的终端进程未能全部关闭") from expected

    def hand_over(self, from_root: str, to_root: str) -> None:
        """Move a project's terminals to the session its draft became; the shells keep running."""
        moved = self.list(from_root)
        for terminal in moved:
            terminal.handed_over_from = from_root
            terminal.root_session_id = to_root
        if moved:
            self._changed(from_root)
            self._changed(to_root)

    def forget_root(self, root_id: str) -> None:
        terminals = self._by_root(root_id)
        if terminals:
            for terminal in terminals:
                terminal.closing = True
            self._background_task(self._close_many(terminals))

    async def shutdown(self) -> None:
        self._stopping = True
        try:
            await finish_cleanup(self._close_many(tuple(self._terminals.values())))
        finally:
            if self._background:
                await finish_cleanup(asyncio.gather(*self._background))


terminal_manager = TerminalManager()
