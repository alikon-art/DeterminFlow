"""重启后把原生交互子代理重新装载成可续接的热会话。

用保存的模型、参数和提示词重建，工具装配与首次创建一致，不重发原任务。
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from src.agent.session_held import (
    REASON_RESTART,
    first_task_input,
    held_entry,
    is_restart_tracked_sub,
    strip_agent_header,
)

logger = logging.getLogger(__name__)


def _failure(code: str, message: str) -> dict:
    return {"success": False, "code": code, "message": message}


def _model_unavailable(session: Any) -> dict:
    return _failure(
        "model_unavailable",
        f"该子代理保存的模型 {session.model_id or '（默认模型）'} 已不可用；"
        "可以新派一个，并用 get_session 读它已有的结果",
    )


def _unavailable(session_id: str) -> dict:
    return _failure(
        "runtime_unavailable",
        f"子代理 {session_id} 暂时无法恢复；可以稍后重试，或新派一个并用 get_session 读它已有的结果",
    )


def is_cold_native_sub(manager: Any, session_id: str) -> bool:
    """目录里有、但没有热运行时的原生交互子代理。正在搬走的会话不算。"""
    if session_id in manager._storage_hold:
        return False
    session = manager.sessions.get(session_id)
    if session is not None:
        return bool(
            session_id in manager._cold_session_lru
            and session.compiled_graph is None
            and session.runtime_kind == "native"
            and not session.termination_requested
            and is_restart_tracked_sub(session)
        )
    metadata = manager._get_session_metadata(session_id)
    return bool(
        metadata is not None
        and metadata.session_type == "sub"
        and metadata.runtime_kind == "native"
        and metadata.runtime_scope == "interactive"
        and metadata.lifecycle_profile == "task"
        and metadata.parent_id
        and not metadata.workflow_id
    )


async def activate_cold_sub(manager: Any, session_id: str) -> dict | None:
    """装载成功返回 None，失败返回可直接交给调用方的错误。"""
    lock = manager._runtime_attach_locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        if manager._runtime_shutting_down:
            return _failure("runtime_unavailable", "会话管理器正在关闭")
        session = manager.get_session(session_id)
        if session is None:
            return _failure("session_not_found", f"未找到目标会话 {session_id}")
        if session.compiled_graph is not None:
            return None  # 等锁期间已被另一条消息装载。
        if not is_restart_tracked_sub(session):
            return _unavailable(session_id)
        limit_error = _limit_error(manager)
        if limit_error is not None:
            return limit_error
        if not _saved_model_available(session):
            return _model_unavailable(session)
        return await _rebuild(manager, session)


def _limit_error(manager: Any) -> dict | None:
    from src.agent import session_manager

    limit = session_manager.MAX_SUB_SESSIONS
    if manager.get_active_sub_count() < limit:
        return None
    return {"success": False, "message": f"已达到最大并发 sub session 数量 ({limit})"}


def _saved_model_available(session: Any) -> bool:
    from src.core.model_manager import get_model_manager
    from src.session_runtime.availability import check_saved_native_model
    from src.session_runtime.errors import RuntimeUnavailableError

    models = get_model_manager()
    try:
        check_saved_native_model(session, model_manager=models)
    except RuntimeUnavailableError:
        return False
    # 没有保存模型的会话跟随默认模型，与首次创建相同。
    model = session.model_id or models.get_default_model()
    if not model:
        return False
    native = models.get_native_models()
    # 旧文件可能只存模型名。create_llm 找不到时会悄悄换成默认模型，所以在这里先核对。
    return model in native if ":" in model else any(item.split(":", 1)[-1] == model for item in native)


def _build_tools(manager: Any, session: Any, agent_def: Any) -> list:
    assembler = getattr(manager, "_tool_assembler", None)
    if assembler is None or (agent_def is not None and agent_def.prompt_template == "compressor"):
        return []
    return assembler.build(
        session.agent_type,
        session_type="sub",
        interactive_sub=True,
        is_workflow_node=False,
        agent_definition=agent_def,
        workspace_path=session.workspace_path or "",
        enable_complete_node_task=True,
        enable_reject_upstream=False,
        session=session,
    )


async def _rebuild(manager: Any, session: Any) -> dict | None:
    from src.agent.definition import get_agent_definition, get_default_agent_definition
    from src.core.llm_client import ModelConfigurationNotAvailableError, create_llm

    session_id = session.session_id
    previous_status = session.status
    try:
        agent_def = get_agent_definition(session.agent_type) or get_default_agent_definition()
        tools = _build_tools(manager, session, agent_def)
        try:
            llm = create_llm(
                model_override=session.model_id, streaming=True, model_params=dict(session.model_params or {}),
            )
        except ModelConfigurationNotAvailableError:
            return _model_unavailable(session)
        session.setup_graph(llm=llm, tools=tools)
        if session.status != "awaiting_tool_resolution":
            session.status = "running"
            await _settle_unfinished_turn(session)
            _hold_unreceived_input(manager, session)
        # 上面有等待点，这期间可能又起了别的子代理。本会话此时已计为 running，先还原再数。
        active_status, session.status = session.status, previous_status
        limit_error = _limit_error(manager)
        if limit_error is not None or manager._runtime_shutting_down or session.termination_requested:
            _drop_runtime(manager, session, previous_status)
            return limit_error or _unavailable(session_id)
        session.status = active_status
        manager.register_runtime_session(session)
        session.start_consumer(clean_context=True)
        await session.async_save()
    except Exception:
        logger.exception("冷子代理 %s 装载失败", session_id)
        await session.stop_consumer()
        _drop_runtime(manager, session, previous_status)
        return _unavailable(session_id)
    logger.info("子代理 %s 已从磁盘恢复，可以续接", session_id)
    return None


def _drop_runtime(manager: Any, session: Any, status: str) -> None:
    session.compiled_graph = None
    session._checkpoint_graph_builder = None
    session._checkpoint_saver = None
    session.tools = []
    session.status = status
    if manager.sessions.get(session.session_id) is session:
        manager._cold_session_lru[session.session_id] = None
        manager._session_catalog.upsert_session(session)


async def _settle_unfinished_turn(session: Any) -> None:
    """重启前没跑完的一轮：保留已落盘的步骤，但不再续跑，否则收件箱会一直等它。"""
    from src.agent.checkpoint_turns import acknowledge_turn_result, native_turn_complete, result_saved
    from src.agent.session_checkpoint import checkpoint_enabled
    from src.core.utils import _sanitize_tool_pairs

    if checkpoint_enabled(session):
        await session.refresh_input_receipts()
    ref = session.session_checkpoint or {}
    if ref.get("thread_id") and not ref.get("abandoned") and not result_saved(session):
        snapshot = await session.refresh_checkpoint_projection() if checkpoint_enabled(session) else None
        if session.pending_tool_resolutions:
            session.status = "awaiting_tool_resolution"
            return
        if not (native_turn_complete(session, snapshot) and await acknowledge_turn_result(session)):
            await session.abandon_checkpoint()
        # 投影可能改写状态，本次装载后的一轮要计入并发。
        session.status = "running"
    session.lc_messages = _sanitize_tool_pairs(session.lc_messages)
    session._sync_context_snapshot(force=True)


def _hold_unreceived_input(manager: Any, session: Any) -> None:
    """重启前没交给模型的代理输入不会出现在历史里，留存下来。"""
    error = session.latest_input_not_received_error()
    if error is None:
        return
    entry = next(item for item in reversed(session.record) if item.get("id") == error.message_id)
    content = strip_agent_header(str(entry.get("content") or ""))
    source = entry.get("source")
    if isinstance(source, str) and source.startswith("agent:"):
        agent_source = entry.get("agent_source")
        kind = (agent_source or {}).get("kind") or "message"
    elif content == session.task_description:
        parent = manager._route_node(session.parent_id)
        agent_source = first_task_input(
            session, content, parent, manager._route_title(parent) if parent else "",
        )["agent_source"]
        kind = "task"
    else:
        return
    if any(item["content"] == content and item["kind"] == kind for item in session.held_messages):
        return
    session.held_messages.append(held_entry(
        content, agent_source=agent_source, kind=kind, reason=REASON_RESTART,
        created_at=entry.get("created_at"), record_id=error.message_id,
    ))
