"""Execution environment seam for file, command, process, git, terminal, and upload operations."""
from __future__ import annotations

from src.core.execution.contracts import (
    CommandResult,
    DirectoryResolution,
    ExecutionEnvironment,
    LocalExecutionSettings,
    TerminalProcess,
    TerminalSpec,
    UploadResult,
    UploadStatus,
    UploadWriteError,
)
from src.core.execution.local import (
    LocalExecutionEnvironment,
    RunIO,
    validate_and_resolve_path,
)
from src.core.execution.resolver import (
    execution_environment_for,
    execution_environment_for_session,
    execution_environment_for_target,
    local_environment_factory,
)

__all__ = [
    "CommandResult",
    "DirectoryResolution",
    "ExecutionEnvironment",
    "LocalExecutionEnvironment",
    "LocalExecutionSettings",
    "RunIO",
    "TerminalProcess",
    "TerminalSpec",
    "UploadResult",
    "UploadStatus",
    "UploadWriteError",
    "execution_environment_for",
    "execution_environment_for_session",
    "execution_environment_for_target",
    "local_environment_factory",
    "validate_and_resolve_path",
]
