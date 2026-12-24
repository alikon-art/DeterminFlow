"""恢复指定会话的委托运行时。"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from src.session_runtime.availability import (
    check_attachment,
    check_delegate_delivery,
    check_saved_native_model,
    registry_for_manager,
)
from src.session_runtime.errors import RuntimeUnavailableError
from src.session_runtime.model_resolution import RUNTIME_NATIVE

logger = logging.getLogger(__name__)


async def ensure_session_consumer(manager: Any, session: Any) -> Any:
    """冷主会话挂接后才允许投递。冷 Sub 的资格检查会拒绝投递。"""
    if session.runtime_kind == RUNTIME_NATIVE:
        return session
    # 同一 ID 的多个冷对象共用锁，持锁期间冷缓存保留当前对象。
    session_id = session.session_id
    lock = manager._runtime_attach_locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        if manager._runtime_shutting_down:
            raise RuntimeUnavailableError("会话管理器正在关闭")
        session = manager.get_session(session_id)
        if session is None or session.runtime_kind == RUNTIME_NATIVE:
            raise RuntimeUnavailableError("会话已卸载，无法挂接运行时")
        assert_attachment_owner(manager, session)
        check_attachment(session, registry_for_manager(manager))
        if session.delegate_runtime is None:
            await _attach_saved_runtime(manager, session)
            session.status = "running"
            manager.register_runtime_session(session)
        session.start_consumer()
        return session


async def _attach_saved_runtime(manager: Any, session: Any) -> None:
    from src.agent.definition import get_agent_definition
    from src.cli_agent.session_factory import attach_session_runtime

    try:
        agent = get_agent_definition(session.agent_type)
        assembler = getattr(manager, "_tool_assembler", None)
        builder = getattr(manager, "_prompt_builder", None)
        tools = []
        session_type = "sub" if session.session_type == "sub" else "main"
        main_template = agent is not None and agent.prompt_template == "main"
        if assembler:
            from src.agent.session_scope import is_interactive_delegated_sub
            interactive_sub = is_interactive_delegated_sub(session)
            tools = (
                assembler.build(
                    session.agent_type,
                    session_type=session_type,
                    interactive_sub=interactive_sub,
                )
                if main_template
                else assembler.build(
                    session.agent_type,
                    session_type=session_type,
                    interactive_sub=interactive_sub,
                    agent_definition=agent,
                    workspace_path=session.workspace_path or "",
                )
            )
        if builder:
            context = (
                await manager._build_extension_prompt_context(session.agent_type, agent)
                if main_template and session_type == "main"
                else ""
            )
            session.refresh_system_prompt(builder.build(
                session.agent_type,
                session=session,
                session_type=session_type,
                tools=tools,
                extension_context=context,
            ))
        assert_attachment_owner(manager, session)
        await attach_session_runtime(
            manager, session, agent_def=agent, runtime_kind=session.runtime_kind,
            model_id=session.model_id, model_params=session.model_params, tools=tools,
        )
    except RuntimeUnavailableError:
        raise
    except Exception as error:
        raise RuntimeUnavailableError("会话运行时实例无法创建") from error


def assert_attachment_owner(manager: Any, session: Any) -> None:
    if getattr(manager, "_runtime_shutting_down", False):
        raise RuntimeUnavailableError("会话管理器正在关闭")
    if session.termination_requested:
        raise RuntimeUnavailableError("会话已终止，无法挂接运行时")
    if manager.sessions.get(session.session_id) is not session:
        raise RuntimeUnavailableError("会话已卸载，无法挂接运行时")


async def recover_delegate_main(manager: Any, session: Any) -> bool:
    if (session.session_type == "main" and session.runtime_scope == "interactive"
            and session.status == "error" and not session.termination_requested):
        # 旧版关停会把可恢复的 Main 写成 error。即使 CLI 暂不可用也恢复会话状态。
        session.status = "running"
        manager._session_catalog.upsert_session(session)
        await session.async_save(force=True)
    try:
        await ensure_session_consumer(manager, session)
    except RuntimeUnavailableError as error:
        logger.info("主会话 %s 以只读方式恢复: %s", session.session_id, error)
        return False
    return True


def load_delegate_route_target(manager: Any, session_id: str) -> Any:
    """路由可按需读取委托会话，保留原生冷会话的现有路由规则。"""
    from src.agent.session_lifecycle import SESSIONS_DIR

    catalog = manager._session_catalog
    metadata = catalog.get(session_id)
    if metadata is None or not metadata.model_fields_loaded:
        catalog.refresh(SESSIONS_DIR, session_id)
        metadata = catalog.get(session_id)
    if metadata is None or metadata.runtime_kind == RUNTIME_NATIVE:
        return None
    return manager.get_session(session_id)


async def prepare_turn_entry(session: Any, *, queued: bool = False) -> Any:
    if session.runtime_kind == RUNTIME_NATIVE:
        check_saved_native_model(session)
        return session
    manager = getattr(session, "_checkpoint_manager", None)
    check_delegate_delivery(session)
    if manager is not None and getattr(manager, "_runtime_shutting_down", False):
        raise RuntimeUnavailableError("会话管理器正在关闭")
    if manager is not None and (session.delegate_runtime is None or queued):
        session = await ensure_session_consumer(manager, session)
    elif session.delegate_runtime is None:
        raise RuntimeUnavailableError("会话运行时尚未挂接")
    if queued and (session._consumer_task is None or session._consumer_task.done()):
        raise RuntimeUnavailableError("会话没有可用的消息消费循环")
    if session._delegate_host is not None:
        session._delegate_host.check_available()
    return session
