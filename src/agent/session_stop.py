"""Invocation-local stop state; durable execution remains native LangGraph state."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time

from src.agent import turn_activity
from src.agent.session_checkpoint import CheckpointNotResumable, checkpoint_enabled


class CheckpointStopping(CheckpointNotResumable):
    code = "checkpoint_stopping"


@dataclass
class CheckpointRun:
    control_state: str = "running"
    reason: str | None = None
    stopping_at: float | None = None
    cancel_sent: bool = False
    sync_work: dict = field(default_factory=dict)
    async_work: dict = field(default_factory=dict)

    @property
    def pending(self) -> bool:
        return bool(self.sync_work or self.async_work)

    def stopping(self, reason: str) -> None:
        if self.control_state != "stopping":
            self.control_state = "stopping"
            self.reason = reason
            self.stopping_at = time.monotonic()

    async def drain(self) -> None:
        while self.pending:
            work = [*self.sync_work, *self.async_work]
            await asyncio.gather(*(asyncio.shield(future) for future in work), return_exceptions=True)
            # Completed Futures can make gather return without suspending on
            # Python 3.12+. Their queued done callbacks still own removal from
            # the work registries, so let those callbacks run before rechecking.
            await asyncio.sleep(0)
        self.control_state = "stopped" if self.control_state == "stopping" else "idle"


async def settle_checkpoint_cleanup(awaitable) -> None:
    """Keep cleanup owned until completion despite a disconnected caller."""
    task = asyncio.create_task(awaitable)
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    task.result()


class SessionStopMixin:
    def assert_checkpoint_idle(self) -> None:
        """Shared control precondition; callers still serialize mutations."""
        self._raise_if_checkpoint_stopping()
        if self.invocation_active:
            raise CheckpointNotResumable("会话正在执行")

    def _raise_if_checkpoint_stopping(self) -> None:
        if self.checkpoint_stopping:
            raise CheckpointStopping("会话正在停止，等待实际工具退出后才能继续")

    @property
    def checkpoint_stopping(self) -> bool:
        run = getattr(self, "_checkpoint_run", None)
        return run is not None and run.control_state == "stopping"

    def _begin_checkpoint_run(self) -> None:
        self._checkpoint_run = CheckpointRun() if checkpoint_enabled(self) else None

    def _checkpoint_control_snapshot(self) -> dict:
        run = getattr(self, "_checkpoint_run", None)
        now = time.monotonic()
        # The native tool await and its executor Future describe one call.
        # Prefer the synchronous descriptor because it carries the deadline.
        active = {}
        if run is not None:
            for work in [*run.async_work.values(), *run.sync_work.values()]:
                if not getattr(work, "is_model", False):
                    active[(work.name, work.tool_call_id)] = work
        return {
            "success": True, "session_id": self.session_id,
            "checkpoint_enabled": run is not None or checkpoint_enabled(self),
            "control_state": run.control_state if run else "idle",
            "reason": run.reason if run else None,
            "input_receipts": self.input_receipt_info(),
            "active_tools": [
                {"name": work.name, "tool_call_id": work.tool_call_id,
                 "elapsed_seconds": max(0, now - work.started_at),
                 "waiting_seconds": max(0, now - run.stopping_at) if run.stopping_at is not None else 0,
                 "timeout_seconds": work.timeout_seconds, "timed_out": work.timed_out}
                for work in active.values()
            ],
        }

    async def stop_checkpoint(self, *, reason: str = "user_stop") -> dict:
        """Request one cancellation without waiting for the invocation lock."""
        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(self)
        run = getattr(self, "_checkpoint_run", None)
        if run is not None and self.invocation_active:
            run.stopping(reason)
            if not run.cancel_sent and run.reason in {"user_stop", "workflow_timeout", "cron_timeout"}:
                run.cancel_sent = True
                task = self._invocation_task
                if task is not None and task is not asyncio.current_task() and not task.done():
                    task.cancel()
            self._close_follow_up_receipt()
            await self._publish_follow_up_change()
            return self._checkpoint_control_snapshot()
        if not checkpoint_enabled(self):
            await self.abort()
        return await self.checkpoint_status()

    async def checkpoint_status(self) -> dict:
        """Read active control memory even when checkpoint storage is unavailable."""
        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(self)
        if not self.invocation_active:
            await self.refresh_input_receipts()
        result = self._checkpoint_control_snapshot()
        if result["control_state"] in {"running", "stopping", "stopped"}:
            return result
        if checkpoint_enabled(self):
            snapshot = await self._checkpoint_snapshot()
            if snapshot is not None and snapshot.next:
                result["control_state"] = "resumable"
        return result

    async def wait_invocation_complete(self) -> None:
        await self._invocation_done.wait()

    async def _finish_checkpoint_invocation(self, events) -> None:
        self._close_follow_up_receipt()
        run = getattr(self, "_checkpoint_run", None)
        if run is not None and run.pending and run.control_state == "running":
            run.stopping("execution_failed")
        receipt_error = None
        try:
            try:
                await self._settle_starting_follow_up()
                await self._settle_input_receipt(events)
                from src.agent.checkpoint_native_turns import turn_recipient
                if turn_recipient(self)["kind"] == "session":
                    from src.agent.checkpoint_turns import acknowledge_turn_result
                    await acknowledge_turn_result(self)
            except Exception as error:
                receipt_error = error
                if events:
                    from src.agent.invocation_events import public_stream_error
                    if events.outcome != "cancelled":
                        events.outcome = "failed"
                    events.error = public_stream_error(getattr(error, "code", None))
            if events:
                if run is not None and run.reason == "tool_timeout":
                    from src.agent.invocation_events import public_stream_error
                    events.outcome = "failed"
                    events.error = public_stream_error("tool_timeout")
                elif run is not None and run.reason in {"workflow_timeout", "cron_timeout"}:
                    from src.agent.invocation_events import public_stream_error
                    events.outcome = "failed"
                    events.error = public_stream_error("execution_limit")
            try:
                await self._finish_follow_up_turn(events, failed=receipt_error is not None or bool(run and run.reason))
            finally:
                if events:
                    await events.finish(self)
        finally:
            try:
                if run is not None:
                    await run.drain()
            finally:
                self._current_event_callback = None
                self._invocation_active = False
                turn_activity.invocation_finished(self)
                self._invocation_task = None
                self._invocation_checkpoint = None
                try:
                    await self._publish_follow_up_change()
                finally:
                    self._invocation_done.set()
        if receipt_error:
            raise receipt_error
