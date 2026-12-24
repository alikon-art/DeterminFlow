"""Resolve the execution environment for a target, session, or session context."""
from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import Any

import src.config as config
from src.core.execution.contracts import ExecutionEnvironment, LocalExecutionSettings
from src.core.execution.local import LocalExecutionEnvironment, RunIO


def _build_local_environment(
    settings: LocalExecutionSettings, run_io: RunIO
) -> ExecutionEnvironment:
    return LocalExecutionEnvironment(settings, run_io=run_io)


local_environment_factory: Callable[
    [LocalExecutionSettings, RunIO], ExecutionEnvironment
] = _build_local_environment


def execution_environment_for_target(
    target: str, *, workspace_path: str, run_io: RunIO | None = None
) -> ExecutionEnvironment:
    resolved_target = target or "local"
    if resolved_target != "local":
        raise ValueError(f"Unsupported execution target: {resolved_target!r}")
    settings = LocalExecutionSettings(
        workspace_path=workspace_path,
        path_sandbox_enabled=config.CODING_PATH_SANDBOX_ENABLED,
        max_file_size=config.CODING_MAX_FILE_SIZE,
    )
    effective_run_io: RunIO = asyncio.to_thread if run_io is None else run_io
    return local_environment_factory(settings, effective_run_io)


def execution_environment_for_session(
    session: Any, *, run_io: RunIO | None = None
) -> ExecutionEnvironment:
    target = getattr(session, "execution_target", None) or "local"
    raw_workspace = getattr(session, "workspace_path", "")
    workspace_path = "" if raw_workspace is None else str(raw_workspace)
    return execution_environment_for_target(
        target, workspace_path=workspace_path, run_io=run_io,
    )


def execution_environment_for(
    session_context: Mapping[str, Any], *, run_io: RunIO
) -> ExecutionEnvironment:
    return execution_environment_for_target(
        session_context.get("execution_target") or "local",
        workspace_path=session_context.get("workspace_path", ""),
        run_io=run_io,
    )
