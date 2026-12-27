"""One persistent terminal, across shell generations."""
from __future__ import annotations

import asyncio
import codecs
import errno
import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Literal

from src.core.execution.contracts import TerminalProcess, TerminalSpec
from src.core.execution.resolver import execution_environment_for_target
from src.terminal.protocol import Control, OutputParser, OutputRing
from src.terminal.screen import TerminalScreen
from src.terminal.shell import select_shell, shell_environment
from src.terminal.watch import Watcher

logger = logging.getLogger(__name__)
DEFAULT_COLS = 120
DEFAULT_ROWS = 30
MAX_SIZE = 1000
RAW_LIMIT = 2 * 1024 * 1024
TEXT_LIMIT = 1024 * 1024
Controller = Literal["user", "agent"]


class TerminalError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class WritePosition:
    generation: int
    command_seq: int
    offset: int
    text_offset: int
    user_input_revision: int


@dataclass(frozen=True)
class CommandBoundary:
    generation: int
    command_seq: int
    start_text_offset: int | None = None
    end_text_offset: int | None = None
    exit_code: int | None = None


@dataclass(frozen=True)
class TextWindow:
    text: str
    start_offset: int
    end_offset: int
    cursor_reset: bool


class Terminal:
    def __init__(
        self, terminal_id: str, root_id: str, cwd: str, name: str | None,
        cols: int, rows: int, changed: Callable[[str], None],
        execution_target: str = "local",
    ):
        self.id = terminal_id
        self.root_session_id = root_id
        # The project this terminal came from; its open viewers stay connected until they switch to the session.
        self.handed_over_from: str | None = None
        self.execution_target = execution_target
        self.cwd = cwd
        self.shell = select_shell(shell_environment())
        self.name = name if name is not None else self.shell.rsplit("/", 1)[-1]
        self.cols, self.rows = cols, rows
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.raw = OutputRing(RAW_LIMIT, b"")
        self.text = OutputRing(TEXT_LIMIT, "")
        self.generation = 0
        self.watchers: set[Watcher] = set()
        self.exit_code: int | None = None
        self._changed = changed
        self._progress = asyncio.Event()
        self._pty: TerminalProcess | None = None
        self.closing = False
        self._exit_sent = False
        self._render_failure_logged = False
        self._run_owner: WritePosition | None = None
        self.user_input_revision = 0
        self.last_agent_use: datetime | None = None

    @property
    def running(self) -> bool:
        return self._pty is not None and self.exit_code is None

    @property
    def cleanup_pending(self) -> bool:
        return self._pty is not None and not self._pty.cleaned

    @property
    def pid(self) -> int | None:
        return self._pty.pid if self.running else None

    @property
    def alternate_screen(self) -> bool:
        return self._screen.alternate

    @property
    def busy(self) -> bool | None:
        return self.active_command is not None if self.boundaries else None

    def _foreground(self, *, check: bool) -> str | None:
        if not self.running:
            return None
        if check:
            group = self.foreground_group()
            if group is None or (group == self.pid and not self.busy):
                return None
        return self._title or self._command_name

    def foreground_group(self) -> int | None:
        return self._pty.foreground_group() if self._pty is not None else None

    def as_dict(self, *, check_foreground: bool = False) -> dict:
        return {
            "id": self.id, "root_session_id": self.root_session_id, "name": self.name,
            "cwd": self.cwd, "current_cwd": self.current_cwd,
            "status": "running" if self.running else "exited", "exit_code": self.exit_code,
            "generation": self.generation, "boundaries": self.boundaries, "busy": self.busy,
            "foreground": self._foreground(check=check_foreground), "controller": self.controller,
            "cols": self.cols, "rows": self.rows, "created_at": self.created_at,
        }

    def status_frame(self) -> dict:
        return {"type": "status", "terminal": self.as_dict()}

    def _emit(self, frame: dict) -> None:
        for watcher in self.watchers:
            watcher.notify(frame)

    def _signal_progress(self) -> None:
        self._progress.set()
        self._progress = asyncio.Event()

    def publish_status(self) -> None:
        self._signal_progress()
        self._emit(self.status_frame())
        self._changed(self.root_session_id)

    def start(self) -> None:
        if self.cleanup_pending or self.closing:
            raise TerminalError(409, "上一次终端进程尚未清理完成")
        if not self.generation:
            screen = TerminalScreen(self.cols, self.rows)
        else:
            # A new shell starts in the main screen, preserving prior history.
            screen = self._screen
            screen.reset_parser(reset_alternate=True)
        # 每次启动，包括重启，都重新解析执行环境，方法返回后不再保留这个环境对象。
        environment = execution_environment_for_target(
            self.execution_target, workspace_path=self.cwd,
        )
        process = environment.open_terminal(TerminalSpec(
            shell=self.shell, env=shell_environment(), cwd=self.cwd, cols=self.cols, rows=self.rows,
            output=self._consume, exited=self._exited,
        ))
        self._pty = process
        self.generation += 1
        self.exit_code = None
        self._exit_sent = False
        self.boundaries = False
        self.ready = False
        self._first_input = False
        self._at_prompt = False
        self.current_cwd: str | None = None
        self.controller: Controller | None = None
        self.command_seq = 0
        self.active_command: int | None = None
        self._after_prompt = False
        self._commands: dict[int, CommandBoundary] = {}
        self._title: str | None = None
        self._command_name: str | None = None
        self._user_input_pending = False
        self._run_owner = None
        self._parser = OutputParser()
        self._screen = screen
        self._text_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._reset_screen_parser = False
        self.last_output = asyncio.get_running_loop().time()
        self._startup_deadline = self.last_output + 3.0
        self.publish_status()

    async def wait_progress(self, timeout: float) -> bool:
        try:
            await asyncio.wait_for(self._progress.wait(), timeout)
        except TimeoutError:
            return False
        return True

    async def wait_ready(self) -> None:
        loop = asyncio.get_running_loop()
        generation = self.generation
        while self.running and generation == self.generation and not self.ready:
            deadline = self._startup_deadline
            if not self.boundaries:
                deadline = min(deadline, self.last_output + 0.5)
            remaining = deadline - loop.time()
            if remaining <= 0:
                self.ready = not self.boundaries
                break
            await self.wait_progress(remaining)

    def _consume(self, data: bytes) -> None:
        self.last_output = asyncio.get_running_loop().time()
        before = self.as_dict()
        raw = []
        for kind, chunk, marker in self._parser.feed(data):
            if marker is not None:
                self._control(marker)
            if marker is not None and marker.kind != "title":
                continue
            self.raw.append(chunk, plain=kind == "text")
            raw.append(chunk)
            if kind == "text":
                self._decode_text(chunk)
            elif kind in {"csi", "escape", "c0"}:
                self._render(self._screen.feed_control, kind, chunk)
        if raw:
            self._publish_output(b"".join(raw))
        if before != self.as_dict():
            self.publish_status()
        else:
            self._signal_progress()

    def _decode_text(self, data: bytes, *, final: bool = False) -> None:
        text = self._text_decoder.decode(data, final=final)
        self.text.append(text.replace("\r", ""))
        if text:
            self._render(self._screen.feed_text, text)

    def _render(self, feed: Callable[..., None], *args) -> None:
        try:
            if self._reset_screen_parser:
                self._screen.reset_parser()
                self._reset_screen_parser = False
            feed(*args)
        except Exception:
            # Retry with a fresh parser on the next fragment, retaining the
            # screen buffers and keeping PTY output and OSC handling live.
            self._reset_screen_parser = True
            if not self._render_failure_logged:
                self._render_failure_logged = True
                logger.exception("Terminal %s screen renderer failed", self.id)

    def _publish_output(self, data: bytes) -> None:
        for watcher in self.watchers:
            watcher.output(data, self.raw.end)

    def _control(self, marker: Control) -> None:
        match marker.kind:
            case "ready":
                self.boundaries = True
            case "A":
                self._user_input_pending = False
                self._at_prompt = False
                self._after_prompt = True
            case "B":
                self._first_input = self._at_prompt = self._after_prompt = True
                self._user_input_pending = False
            case "C":
                self._at_prompt = False
                self.command_seq += 1
                self.active_command = self.command_seq
                self._record_boundary(CommandBoundary(self.generation, self.command_seq, self.text.end))
                self._title = None
            case "D":
                if self.active_command is not None:
                    boundary = self._commands[self.active_command]
                elif self._after_prompt:
                    self.command_seq += 1
                    boundary = CommandBoundary(self.generation, self.command_seq)
                else:
                    return
                self._record_boundary(replace(
                    boundary, end_text_offset=self.text.end, exit_code=int(marker.value),
                ))
                self.active_command = None
                self._at_prompt = False
                self._after_prompt = False
                self._command_name = None
            case "cwd":
                self.current_cwd = marker.value
            case "title":
                self._title = marker.value or None
            case "command":
                name = marker.value.strip().split(maxsplit=1)
                self._command_name = name[0] if name else None
        if self.boundaries and self._first_input:
            self.ready = True

    def _record_boundary(self, boundary: CommandBoundary) -> None:
        self._commands[boundary.command_seq] = boundary
        if len(self._commands) > 256:
            del self._commands[next(iter(self._commands))]

    def boundary(self, position: WritePosition) -> CommandBoundary | None:
        return self._commands.get(position.command_seq) if position.generation == self.generation else None

    async def wait_boundary(
        self, position: WritePosition, *, timeout: float, phase: Literal["start", "end"] = "end",
    ) -> CommandBoundary | None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while position.generation == self.generation:
            boundary = self.boundary(position)
            if boundary is not None and (phase == "start" or boundary.end_text_offset is not None):
                return boundary
            if not self.running or not await self.wait_progress(max(0, deadline - loop.time())):
                break
        return None

    def read_text(self, *, offset: int | None = None, generation: int | None = None) -> TextWindow:
        reset = (
            (generation is not None and generation != self.generation)
            or (offset is not None and not self.text.start <= offset <= self.text.end)
        )
        start = self.text.start if offset is None or reset else offset
        return TextWindow(self.text.read(start), start, self.text.end, reset)

    def screen_lines(self) -> list[str]:
        return self._screen.lines()

    def write(self, text: str, *, controller: Controller) -> WritePosition:
        if not self.running or self.closing:
            raise TerminalError(409, "终端已停止")
        position = WritePosition(
            self.generation, self.command_seq + 1, self.raw.end, self.text.end, self.user_input_revision,
        )
        try:
            self._pty.write(text.encode("utf-8"))
        except UnicodeError as error:
            raise TerminalError(400, "终端输入不是有效的 UTF-8 文本") from error
        except OSError as error:
            raise TerminalError(409, "终端已停止") from error
        if text and controller == "user":
            self.user_input_revision += 1
            self._user_input_pending = True
        if text and controller == "agent":
            self.last_agent_use = datetime.now(timezone.utc)
            if not self.boundaries:
                self._user_input_pending = False
        if text and self.controller != controller:
            self.controller = controller
            self.publish_status()
        return position

    def is_idle(self) -> bool:
        return (
            self.running and self.ready and not self.closing and self._run_owner is None
            and not self._user_input_pending and not self.busy
            and (not self.boundaries or self._at_prompt)
            and self.foreground_group() == self.pid
        )

    def begin_command(self, command: str) -> WritePosition:
        if not self.is_idle():
            raise TerminalError(409, "终端忙碌或输入行已被占用")
        position = self.write(command + "\r", controller="agent")
        self._run_owner = position
        return position

    def release_command(self, position: WritePosition) -> None:
        if self._run_owner is position:
            self._run_owner = None
            self._signal_progress()

    def interrupt(self, *, position: WritePosition | None = None) -> bool:
        if position is not None:
            if position.generation != self.generation or not self.running:
                return False
            if self.boundaries:
                if position.command_seq != self.active_command:
                    return False
            else:
                group = self.foreground_group()
                if group is None or group == self.pid or position.user_input_revision != self.user_input_revision:
                    return False
        self.write("\x03", controller="agent")
        return True

    def resize(self, cols: int, rows: int) -> None:
        if self.closing:
            raise TerminalError(409, "终端正在关闭")
        if (cols, rows) == (self.cols, self.rows):
            return
        if self.running:
            try:
                self._pty.resize(cols, rows)
            except OSError as error:
                raise TerminalError(409, "终端尺寸无法调整") from error
        self._screen.resize(cols, rows)
        self.cols, self.rows = cols, rows
        self.publish_status()

    def _redraw(self) -> None:
        if not self.running or self.closing or not self.alternate_screen:
            return
        try:
            self._pty.resize(self.cols + 1, self.rows)
            self._pty.resize(self.cols, self.rows)
        except OSError as error:
            if error.errno not in (errno.EIO, errno.EBADF):
                raise
            logger.debug("PTY %s exited before redraw", self.id)

    def watch(self, since: int | None) -> Watcher:
        if self.closing:
            raise TerminalError(404, "终端不存在")
        watcher = Watcher(self.raw, since, self.status_frame, self._redraw)
        self.watchers.add(watcher)
        if self.exit_code is not None:
            watcher.notify(self._exit_frame())
        return watcher

    def _exit_frame(self) -> dict:
        return {"type": "exit", "exit_code": self.exit_code, "generation": self.generation}

    def _exited(self, code: int) -> None:
        if self.exit_code is not None:
            return
        tail = self._parser.flush()
        if tail:
            self.raw.append(tail, plain=False)
            self._publish_output(tail)
        self._decode_text(b"", final=True)
        self.exit_code = code
        self.active_command = None
        self.publish_status()
        self._emit(self._exit_frame())

    async def close(self) -> None:
        self.closing = True
        try:
            if self._pty is not None:
                await self._pty.close()
        except Exception:
            self.closing = False
            raise
        if not self._exit_sent:
            self._exit_sent = True
            self._emit({"type": "close"})
