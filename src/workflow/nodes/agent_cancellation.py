"""Cancel one expired Agent node using its existing session lifecycle."""
from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)
# Match the existing Session cancellation cleanup wait.
_AGENT_TIMEOUT_CLEANUP_SECONDS = 5.0


async def abandon_timed_out_agent(
    sm,
    session_id: str,
    *,
    resolve_session,
    closed: dict,
    approval_task_box: dict,
    approval_wait: dict,
) -> None:
    """超时后取消本节点调用，并等现有清理结束。不停止同 Task 的其他节点。"""
    closed["value"] = True
    session = resolve_session(sm, session_id) if sm is not None and session_id else None
    from src.agent.session_checkpoint import checkpoint_enabled
    if session is not None and checkpoint_enabled(session):
        from src.agent.session_stop import settle_checkpoint_cleanup

        async def stop_and_drain():
            await _release_timed_out_approval(approval_task_box, approval_wait)
            owner = getattr(sm, "_sub_tasks", {}).get(session_id)
            if getattr(session, "invocation_active", False):
                await session.stop_checkpoint(reason="workflow_timeout")
                await session.wait_invocation_complete()
            elif owner is not None and owner is not asyncio.current_task() and not owner.done():
                owner.cancel()
            if owner is not None and owner is not asyncio.current_task():
                await asyncio.gather(owner, return_exceptions=True)
            await _release_timed_out_approval(approval_task_box, approval_wait)

        await settle_checkpoint_cleanup(stop_and_drain())
        return
    await _release_timed_out_approval(approval_task_box, approval_wait)
    await _cancel_timed_out_agent_call(sm, session_id, resolve_session)
    await _release_timed_out_approval(approval_task_box, approval_wait)

async def _release_timed_out_approval(task_box: dict, wait_slot: dict) -> None:
    """释放 request_approval 已经启动的局部审批等待。"""
    event = wait_slot.get("event")
    if isinstance(event, asyncio.Event) and not event.is_set():
        event.set()
    task = task_box.get("task")
    if task is None or task.done() or task is asyncio.current_task():
        return
    task.cancel()
    try:
        await asyncio.wait_for(asyncio.shield(task), _AGENT_TIMEOUT_CLEANUP_SECONDS)
    except asyncio.CancelledError:
        _reraise_if_this_task_is_cancelling()
    except (asyncio.TimeoutError, Exception):
        return

async def _cancel_timed_out_agent_call(sm, session_id: str, resolve_session) -> None:
    """取消这个子会话的 invocation。尚未进入调用时，取消它自己的 owner task。"""
    if not session_id or sm is None:
        return
    session = resolve_session(sm, session_id)
    sub_tasks = getattr(sm, "_sub_tasks", None)
    owner = sub_tasks.get(session_id) if isinstance(sub_tasks, dict) else None
    invocation = getattr(session, "_invocation_task", None) if session is not None else None
    invocation_running = bool(
        invocation is not None
        and invocation is not asyncio.current_task()
        and not invocation.done()
    )
    cancel_invocation = (
        getattr(session, "cancel_active_invocation", None) if session is not None else None
    )
    if callable(cancel_invocation):
        for _attempt in range(2):
            try:
                await cancel_invocation(timeout=_AGENT_TIMEOUT_CLEANUP_SECONDS)
            except Exception:
                logger.warning(
                    "Agent 节点超时取消子会话 %s 失败", session_id, exc_info=True,
                )
                break
            if not getattr(session, "invocation_active", False):
                break
            invocation_running = True
    if owner is None or owner.done() or owner is asyncio.current_task():
        return
    if not invocation_running:
        owner.cancel()
    try:
        await asyncio.wait_for(asyncio.shield(owner), _AGENT_TIMEOUT_CLEANUP_SECONDS)
    except asyncio.TimeoutError:
        if not owner.done():
            owner.cancel()
            try:
                await asyncio.wait_for(owner, _AGENT_TIMEOUT_CLEANUP_SECONDS)
            except asyncio.CancelledError:
                _reraise_if_this_task_is_cancelling()
            except (asyncio.TimeoutError, Exception):
                return
    except asyncio.CancelledError:
        _reraise_if_this_task_is_cancelling()
    except Exception:
        return

def _reraise_if_this_task_is_cancelling() -> None:
    """清理等待被外层取消时继续向外抛出，子会话自己的取消不算。"""
    current = asyncio.current_task()
    if current is not None and current.cancelling():
        raise asyncio.CancelledError

