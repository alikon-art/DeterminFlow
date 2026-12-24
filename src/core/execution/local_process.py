"""Host-local direct process execution mixin for LocalExecutionEnvironment."""
from __future__ import annotations

import asyncio
import subprocess
import sys
from collections.abc import Mapping, Sequence

from src.core.execution.contracts import CommandResult
from src.core.process_groups import communicate_owned_process, spawn_owned_process


class LocalProcessMixin:
    """Host-local implementation of ``ExecutionEnvironment.run_process`` (S1)."""

    async def run_process(
        self,
        argv: Sequence[str],
        *,
        cwd: str | None,
        env: Mapping[str, str] | None,
        timeout: float | None,
    ) -> CommandResult:
        subprocess_options: dict[str, object] = {}
        if sys.platform == "win32":
            subprocess_options["creationflags"] = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            )
        try:
            process = await spawn_owned_process(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=dict(env) if env is not None else None,
                **subprocess_options,
            )
            effective_timeout = float("inf") if timeout is None else timeout
            stdout_bytes, stderr_bytes = await communicate_owned_process(
                process, timeout=effective_timeout,
            )
        except asyncio.TimeoutError as error:
            partial_stdout = getattr(error, "output", None)
            partial_stderr = getattr(error, "stderr", None)
            return CommandResult(
                timed_out=True,
                stdout=partial_stdout if partial_stdout is not None else b"",
                stderr=partial_stderr if partial_stderr is not None else b"",
            )
        return CommandResult(
            exit_code=process.returncode,
            stdout=stdout_bytes if stdout_bytes is not None else b"",
            stderr=stderr_bytes if stderr_bytes is not None else b"",
        )
