"""启动时找出上次退出时还在跑的子代理和被发起会话，改状态并通知派发方。

只改会话文件，不唤醒任何会话，也不产生模型调用。
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from src.agent.session import AgentSession
from src.agent.session_held import (
    INTERRUPTED_CODE,
    REASON_RESTART,
    held_entry,
    first_task_input,
    interrupted_error,
    is_restart_tracked_sub,
)
from src.core.turn_inputs import is_turn_start_entry

logger = logging.getLogger(__name__)

_ACTIVE = frozenset({"running", "streaming"})
_NOTICE = "在上次运行中被重启打断，任务未完成；可用 send_message 续接"
_CLI_SUB_NOTICE = "在上次运行中被重启打断，任务未完成；该会话不能续接，可另派"


def scan_interrupted_sessions(manager: Any) -> list[str]:
    """在目录装载之后、热会话装载之前调用。返回本次处理的会话 ID。"""
    candidates = [
        metadata.session_id
        for metadata in list(manager._session_catalog.values())
        if metadata.runtime_scope == "interactive"
        and metadata.lifecycle_profile == "task"
        and not metadata.workflow_id
        and not metadata.checkpoint_restricted
        and (
            (metadata.session_type == "sub" and metadata.parent_id and metadata.persisted_status in _ACTIVE)
            or (metadata.session_type == "main" and metadata.persisted_status == "streaming")
        )
    ]
    handled: list[str] = []
    for session_id in candidates:
        try:
            if _settle_interrupted(manager, session_id):
                handled.append(session_id)
        except Exception:
            logger.exception("处理被重启打断的会话失败: %s", session_id)
    if handled:
        logger.info("重启扫描: %s 个会话在上次运行中被打断", len(handled))
    return handled


def _settle_interrupted(manager: Any, session_id: str) -> bool:
    session = manager.sessions.get(session_id)
    if session is None:
        session = AgentSession.load(session_id)
    if session is None or session.invocation_active or session.status not in _ACTIVE:
        return False
    if session.session_type == "sub":
        if not is_restart_tracked_sub(session):
            return False
        target_id, relation = session.parent_id, "子代理"
        _hold_lost_task(manager, session)
    else:
        if session.status != "streaming" or not _was_handling_origin(session):
            return False
        target_id, relation = session.origin_session_id, "你发起的会话"
    session.status = "error"
    session.last_error = interrupted_error()
    session.updated_at = datetime.now(timezone.utc).isoformat()
    # 先落盘自己的状态，再写对方。下次启动不会再选中它，通知只写一次。
    session.save()
    manager._session_catalog.upsert_session(session)
    try:
        _notify_owner(manager, session, target_id, relation)
    except Exception:
        logger.exception("被重启打断的会话 %s 未能通知 %s", session_id, target_id)
    return True


def _was_handling_origin(session: Any) -> bool:
    origin_id = session.origin_session_id
    if not origin_id:
        return False
    # 每轮开始时清空 last_error，所以 streaming 状态下的这个错误码只来自上次关停。
    if (session.last_error or {}).get("code") == INTERRUPTED_CODE:
        return True
    last_input = next(
        (entry for entry in reversed(session.record) if isinstance(entry, dict) and is_turn_start_entry(entry)),
        None,
    )
    return last_input is not None and last_input.get("source") == f"agent:{origin_id}"


def _hold_lost_task(manager: Any, session: Any) -> None:
    """首轮还没写进记录就退出时，把原始任务留下来，续接时不会丢。"""
    if not session.task_description or any(
        isinstance(entry, dict) and is_turn_start_entry(entry) for entry in session.record
    ):
        return
    if any(item["kind"] == "task" for item in session.held_messages):
        return
    parent = manager._route_node(session.parent_id)
    task = first_task_input(session, session.task_description, parent, _title(manager, parent))
    session.held_messages.append(held_entry(
        task["content"], agent_source=task["agent_source"], kind="task",
        reason=REASON_RESTART, created_at=session.created_at,
    ))


def _title(manager: Any, node: Any) -> str:
    if node is None:
        return ""
    return manager._route_title(node) or str(getattr(node, "task", "") or "")


def _notify_owner(manager: Any, session: Any, target_id: str, relation: str) -> None:
    owner = manager.sessions.get(target_id)
    if owner is None:
        owner = AgentSession.load(target_id)
    if owner is None or owner.runtime_scope != "interactive":
        logger.info("被重启打断的会话 %s 没有可通知的派发方", session.session_id)
        return
    cli_sub = session.session_type == "sub" and session.runtime_kind != "native"
    owner.held_messages.append(held_entry(
        _CLI_SUB_NOTICE if cli_sub else _NOTICE,
        agent_source={
            "session_id": session.session_id,
            "relation": relation,
            "title": _title(manager, session),
            "kind": "failure",
        },
        kind="failure",
        reason=REASON_RESTART,
    ))
    owner.save()
