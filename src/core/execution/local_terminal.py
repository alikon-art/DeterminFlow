"""Host-local terminal PTY mixin for LocalExecutionEnvironment."""
from __future__ import annotations

from src.core.execution.contracts import TerminalProcess, TerminalSpec


class LocalTerminalMixin:
    """Host-local PTY terminal creation for LocalExecutionEnvironment.

    Ownership: S3. This method is the only place under src/ that constructs PtyProcess.
    """

    def open_terminal(self, spec: TerminalSpec) -> TerminalProcess:
        from src.terminal.pty_process import PtyProcess

        return PtyProcess(
            shell=spec.shell,
            env=spec.env,
            cwd=spec.cwd,
            cols=spec.cols,
            rows=spec.rows,
            output=spec.output,
            exited=spec.exited,
        )
