"""收回 Plugin 运行时后，结清已接收的调用并关闭实例。"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from src.session_runtime.availability import check_delegate_delivery
from src.session_runtime.errors import RuntimeUnavailableError

logger = logging.getLogger(__name__)


async def persist_delegate_termination(session: Any) -> bool:
    """确认终止标记已落盘，再让调用方广播终止成功。"""
    from src.agent.session_final_save import final_runtime_save

    session.updated_at = datetime.now(timezone.utc).isoformat()
    try:
        await final_runtime_save(session)
    except Exception:
        logger.exception("保存委托会话的终止标记失败: %s", session.session_id)
        return False
    return True


async def deactivate_runtime_owner(registry: Any, owner: str, session_manager: Any) -> None:
    affected = []
    for session in tuple(getattr(session_manager, "sessions", {}).values()):
        entry = registry.get(getattr(session, "runtime_kind", "native"))
        if entry is None or entry.plugin_id != owner:
            continue
        reason = registry.unavailable_reason(session.runtime_kind)
        session.runtime_deactivated_reason = reason
        host = session._delegate_host
        if host is not None:
            host.deactivate()
        pending = reject_pending_turns(session, reason)
        affected.append((session, host, pending))
    if affected:
        await asyncio.gather(*(_finish_deactivation(*item) for item in affected))


async def _finish_deactivation(session: Any, host: Any, pending: list) -> None:
    from src.web.event_bus import event_bus

    if host is not None:
        try:
            await host.close()
        except Exception:
            logger.exception("关闭已停用的会话运行时失败: %s", session.session_id)
        finally:
            session._delegate_host = None
            session._delegate_runtime = None
            session.compiled_graph = None
            session.delegate_bridge_tools = ()
            session.tools = []
    await settle_pending_turns(session, pending, session.runtime_deactivated_reason)
    # 空闲会话没有轮次结束事件，也要通知客户端重新读取运行时状态。
    await event_bus.emit_event({
        "type": "session_update", "action": "runtime_unavailable",
        "session_id": session.session_id,
    })


async def require_open_turn(session: Any, callback: Any) -> None:
    """拿到调用锁后复查关停状态，未开始的轮次只发结束事件。"""
    try:
        host = session._delegate_host
        if host is not None:
            host.check_provider()
        check_delegate_delivery(session)
        if host is None:
            raise RuntimeUnavailableError("会话运行时尚未挂接")
    except RuntimeUnavailableError as error:
        if callback is not None:
            await _emit_rejected_turn(session, callback, str(error))
        raise


def reject_pending_turns(session: Any, reason: str) -> list:
    """先拒绝排队中的等待方，再异步发送结束事件。"""
    pending = []
    while not session.inbox.empty():
        message = session.inbox.get_nowait()
        if message.result_future is not None and not message.result_future.done():
            message.result_future.set_exception(RuntimeUnavailableError(reason))
        session.inbox.task_done()
        if message.event_callback:
            pending.append(message)
    return pending


async def settle_pending_turns(session: Any, pending: list, reason: str) -> None:
    for message in pending:
        await _emit_rejected_turn(session, message.event_callback, reason)


async def _emit_rejected_turn(session: Any, callback: Any, reason: str) -> None:
    try:
        await callback({
            "type": "stream_end", "outcome": "failed", "session_id": session.session_id,
            "session_status": session.status, "error": {
                "code": RuntimeUnavailableError.code, "message": reason,
            },
        })
    except Exception:
        logger.exception("委托会话的拒绝回调失败: %s", session.session_id)
