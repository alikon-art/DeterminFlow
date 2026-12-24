"""Observe Core-managed synchronous work without pretending cancellation kills it."""
from __future__ import annotations

import asyncio
from contextvars import copy_context
from dataclasses import dataclass
from functools import partial
import logging
import time

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import PrivateAttr

logger = logging.getLogger(__name__)


class ToolExecutionTimeout(TimeoutError):
    code = "tool_timeout"

    def __init__(self):
        super().__init__("同步工具等待超时；仍需等待实际执行退出")


@dataclass
class SyncWork:
    name: str
    tool_call_id: str
    started_at: float
    timeout_seconds: float
    timed_out: bool = False


@dataclass
class AsyncWork:
    name: str
    tool_call_id: str
    started_at: float
    is_model: bool = False
    cancel_sent: bool = False
    timeout_seconds: float | None = None
    timed_out: bool = False


def _current_run():
    from src.session.context import get_session_context
    context = get_session_context()
    session = context.get("session")
    run = getattr(session, "_checkpoint_run", None) if getattr(session, "invocation_active", False) else None
    return context, session, run


def managed_sync_enabled() -> bool:
    return _current_run()[2] is not None


async def run_managed_async(function, *args, operation: str, is_model: bool = False, **kwargs):
    """Retain one native await and forward cancel once; its cleanup stays owned.

    This does not schedule graph work or persist results. ToolNode/LLM still
    execute and commit through LangGraph; a cancelled await has no new result.
    """
    context, session, run = _current_run()
    if is_model and getattr(session, "_starting_follow_up", None) is not None:
        # Native durability has already committed any input checkpoint at this
        # boundary. Settle the queued input before invoking the first model.
        await session._follow_up_first_model_started()
    if run is None:
        return await function(*args, **kwargs)
    session._raise_if_checkpoint_stopping()
    task = asyncio.create_task(function(*args, **kwargs))
    work = AsyncWork(operation, context.get("tool_call_id", ""),
                     context.get("tool_started_at") or time.monotonic(), is_model=is_model)
    run.async_work[task] = work

    def finished(done):
        run.async_work.pop(done, None)
        if not done.cancelled():
            done.exception()

    task.add_done_callback(finished)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        if not work.cancel_sent and not task.done():
            work.cancel_sent = True
            task.cancel()
        raise


async def wait_managed_model_exit() -> None:
    """Wait until this run's cancelled model call has left the async registry.

    run_managed_async forwards a cancel without waiting for the call to exit. A
    turn that ends while the call is still registered is reported as failed.
    """
    run = _current_run()[2]
    if run is None:
        return
    while calls := [task for task, work in run.async_work.items() if work.is_model]:
        await asyncio.wait(calls)
        # The done callback that unregisters the call may still be queued.
        await asyncio.sleep(0)


def _execute(function):
    try:
        return function()
    except StopIteration as error:
        # asyncio Futures cannot carry StopIteration (same as LangChain's
        # native executor fallback).
        raise RuntimeError("同步工具意外结束迭代") from error


async def run_managed_sync(function, *args, executor=None, operation: str | None = None, **kwargs):
    """Retain the real executor Future; shield it from async cancel/timeout."""
    context, session, run = _current_run()
    loop = asyncio.get_running_loop()
    call = partial(function, *args, **kwargs)
    if run is None:
        return await loop.run_in_executor(executor, copy_context().run, partial(_execute, call))
    session._raise_if_checkpoint_stopping()
    import src.config as config
    name = context.get("tool_name") or operation or getattr(function, "__name__", "sync_work")
    timeout = context.get("tool_timeout_seconds") or config.SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES.get(
        name, config.SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS,
    )
    started_at = context.get("tool_started_at") or time.monotonic()
    wait_seconds = started_at + timeout - time.monotonic()
    if wait_seconds <= 0:
        run.stopping("tool_timeout")
        logger.error("同步工具等待阈值已到，未派发下一同步阶段 | session_id=%s | tool=%s", session.session_id, name)
        raise ToolExecutionTimeout()
    work = SyncWork(name, context.get("tool_call_id", ""), started_at, timeout)
    future = loop.run_in_executor(executor, copy_context().run, partial(_execute, call))
    run.sync_work[future] = work

    def deadline_reached():
        if future.done() or work.timed_out:
            return
        work.timed_out = True
        run.stopping("tool_timeout")
        logger.error(
            "同步工具超时仍未退出 | session_id=%s | tool=%s | timeout_seconds=%s",
            session.session_id, name, timeout,
        )

    # A user stop cancels wait_for, but the physical executor work and its
    # deadline observation must stay alive until that Future actually exits.
    timeout_handle = loop.call_later(wait_seconds, deadline_reached)

    def finished(done):
        timeout_handle.cancel()
        run.sync_work.pop(done, None)
        if not done.cancelled():
            done.exception()  # A cancelled native task no longer awaits this result.

    future.add_done_callback(finished)
    try:
        result = await asyncio.wait_for(asyncio.shield(future), timeout=wait_seconds)
    except asyncio.TimeoutError as error:
        # A TimeoutError raised by the function itself is already a real result.
        if future.done() and not work.timed_out:
            return future.result()
        deadline_reached()
        raise ToolExecutionTimeout() from error
    if work.timed_out:
        raise ToolExecutionTimeout()
    return result


class ManagedSyncTool(StructuredTool):
    """Keep native BaseTool callbacks, injection and ToolNode task persistence."""
    _source: StructuredTool = PrivateAttr()

    async def ainvoke(self, input, config: RunnableConfig | None = None, **kwargs):
        if _current_run()[2] is None:
            return await self._source.ainvoke(input, config, **kwargs)
        return await BaseTool.ainvoke(self, input, config, **kwargs)

    async def _arun(self, *args, config: RunnableConfig, run_manager=None, **kwargs):
        manager = run_manager.get_sync() if run_manager is not None else None
        return await run_managed_sync(
            self._source._run, *args, config=config, run_manager=manager, operation=self.name, **kwargs,
        )


def track_sync_tools(tools):
    result = []
    for tool in tools:
        if isinstance(tool, StructuredTool) and tool.func is not None and tool.coroutine is None:
            # callbacks is intentionally excluded from Pydantic serialization;
            # adapting execution must still preserve the tool's native hooks.
            tracked = ManagedSyncTool(**tool.model_dump(), callbacks=tool.callbacks)
            tracked._source = tool
            result.append(tracked)
        else:
            result.append(tool)
    return result
