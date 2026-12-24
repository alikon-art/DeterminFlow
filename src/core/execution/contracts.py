"""Contracts for the execution environment seam."""
from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from src.projects.worktree import WorktreeInfo

UploadStatus = Literal[
    "saved",
    "too_large",
    "name_exhausted",
    "workspace_unavailable",
    "outside_workspace",
]


@dataclass(frozen=True)
class DirectoryResolution:
    ok: bool
    error: str = ""          # the exact text shown to the model when ok is False
    directory: str = ""      # absolute directory when ok is True


@dataclass(frozen=True)
class CommandResult:
    exit_code: int | None = None
    stdout: bytes = b""
    stderr: bytes = b""
    timed_out: bool = False
    aborted: bool = False
    error: str | None = None  # str(exception) for any other failure; None when there was none


@dataclass(frozen=True)
class LocalExecutionSettings:
    workspace_path: str
    path_sandbox_enabled: bool
    max_file_size: int


@dataclass(frozen=True)
class TerminalSpec:
    shell: str
    env: dict[str, str]
    cwd: str
    cols: int
    rows: int
    output: Callable[[bytes], None]
    exited: Callable[[int], None]


class TerminalProcess(Protocol):
    @property
    def pid(self) -> int: ...

    @property
    def cleaned(self) -> bool: ...

    def write(self, data: bytes) -> None: ...
    def resize(self, cols: int, rows: int) -> None: ...
    def foreground_group(self) -> int | None: ...
    async def close(self) -> None: ...


@dataclass(frozen=True)
class UploadResult:
    status: UploadStatus
    name: str = ""
    relative_path: str = ""
    absolute_path: str = ""
    size: int = 0


class UploadWriteError(Exception):
    """上传内容写入过程失败；半成品已删除；原始异常在 ``__cause__``。"""


class ExecutionEnvironment(Protocol):
    async def read_file(self, path: str, offset: int = 0, limit: int = 0) -> str: ...
    async def write_to_file(self, path: str, content: str) -> str: ...
    async def replace_in_file(self, path: str, old_str: str, new_str: str) -> str: ...
    async def apply_diff(self, path: str, diff: str) -> str: ...
    async def search_files(self, path: str, regex: str, file_pattern: str = "") -> str: ...
    async def search_file(self, path: str, pattern: str, recursive: bool = True, caseSensitive: bool = False) -> str: ...
    async def list_files(self, path: str, recursive: bool = True) -> str: ...
    async def list_code_definitions(self, path: str) -> str: ...
    async def resolve_directory(self, cwd: str) -> DirectoryResolution: ...
    async def run_shell(
        self,
        command: str,
        *,
        directory: str,
        timeout: float,
        abort_requested: Callable[[], bool] | None,
    ) -> CommandResult: ...
    async def run_process(
        self,
        argv: Sequence[str],
        *,
        cwd: str | None,
        env: Mapping[str, str] | None,
        timeout: float | None,
    ) -> CommandResult: ...
    async def git_is_repository(self, workspace: str) -> bool: ...
    async def git_changes(self, workspace: str) -> dict: ...
    async def git_file_diff(self, workspace: str, relative: str) -> dict: ...
    async def git_main_repository(self, path: str) -> str | None: ...
    async def git_head_commit(self, folder: str) -> str: ...
    async def create_worktree(
        self,
        repo_path: str,
        root: Path,
        session_id: str,
        base_ref: str,
        branch_hint: str | None,
    ) -> WorktreeInfo: ...
    async def remove_worktree(self, root: Path, session_id: str) -> bool | None: ...
    def open_terminal(self, spec: TerminalSpec) -> TerminalProcess: ...
    async def save_upload(
        self,
        workspace: str,
        filename: str,
        chunks: AsyncIterator[bytes],
        *,
        max_bytes: int,
        declared_size: int | None,
    ) -> UploadResult: ...
