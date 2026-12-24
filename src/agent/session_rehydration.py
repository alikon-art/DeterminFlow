"""终态 Workflow Agent Session 的有界按需恢复。"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from src.agent.session import AgentSession
from src.config import terminal_enabled
from src.storage_retention.units import SAFE_ID_PATTERN, TASK_TERMINAL_STATUSES

logger = logging.getLogger(__name__)

_TASK_TERMINAL_STATUSES = TASK_TERMINAL_STATUSES
_SAFE_ID_PATTERN = SAFE_ID_PATTERN
_HISTORICAL_CONVERSATION_PROFILE = "historical_conversation"


class SessionRehydrationMixin:
    """重新激活独立历史 SID；原 Workflow 会话始终保留执行归属。"""

    sessions: dict[str, AgentSession]
    _session_catalog: Any
    _cold_session_lru: Any
    _historical_runtime_locks: dict[str, asyncio.Lock]

    def can_rehydrate_session(self, session: AgentSession) -> bool:
        """Only an independent history SID may activate an interactive graph."""
        profile = getattr(session, "lifecycle_profile", "task")
        if getattr(session, "runtime_kind", "native") != "native" or session.session_type != "sub" or session.status != "completed":
            return False
        from src.agent.checkpoint_branch_runtime import workflow_history_source
        return profile == _HISTORICAL_CONVERSATION_PROFILE and not workflow_history_source(session)

    async def _rehydrate_historical_session(
        self,
        session: AgentSession,
    ) -> AgentSession:
        """恢复通用 Agent Graph，但不恢复已终态 Task 的调度工具。"""
        if session.compiled_graph is not None:
            return session
        if not self.can_rehydrate_session(session):
            raise RuntimeError(f"会话 {session.session_id} 不支持按需恢复")

        from src.agent.definition import get_agent_definition
        from src.core.llm_client import create_llm

        agent_def = get_agent_definition(session.agent_type)
        if agent_def is None:
            raise RuntimeError(f"Agent 定义不存在: {session.agent_type}")
        assembler = getattr(self, "_tool_assembler", None)
        if assembler is None:
            raise RuntimeError("SessionManager 缺少 ToolAssembler")
        if not session.model_id:
            raise RuntimeError(
                f"历史会话 {session.session_id} 缺少已冻结模型，无法按需恢复"
            )

        from src.agent.session_scope import is_interactive_delegated_sub
        tools = assembler.build(
            session.agent_type,
            session_type="sub" if session.session_type == "sub" else "main",
            interactive_sub=is_interactive_delegated_sub(session),
            is_workflow_node=False,
            agent_definition=agent_def,
            workspace_path=session.workspace_path or "",
            enable_complete_node_task=False,
            enable_reject_upstream=False,
            **({"session": session} if terminal_enabled() else {}),
        )
        llm = create_llm(
            model_override=session.model_id,
            streaming=True,
            model_params=session.model_params or {},
        )

        previous_scope = session.runtime_scope
        previous_profile = session.lifecycle_profile
        try:
            session.runtime_scope = "interactive"
            session.lifecycle_profile = _HISTORICAL_CONVERSATION_PROFILE
            session._on_node_complete = None
            session._on_auto_complete = None
            session._on_reject_upstream = None
            session._auto_flow = False
            session.setup_graph(llm=llm, tools=tools)
            session.start_consumer()
            self.register_runtime_session(session)
            await session.async_save(force=True, strict=True)
        except Exception:
            session.runtime_scope = previous_scope
            session.lifecycle_profile = previous_profile
            await session.stop_consumer()
            session.compiled_graph = None
            session._checkpoint_graph_builder = None
            session._checkpoint_saver = None
            session.tools = []
            self._cold_session_lru[session.session_id] = None
            self._session_catalog.upsert_session(session)
            raise
        return session

    async def _deactivate_historical_session(self, session: AgentSession) -> None:
        """严格保存后卸载历史续聊 Graph，保持冷驻留上限。"""
        if session.lifecycle_profile != _HISTORICAL_CONVERSATION_PROFILE:
            return
        if session.invocation_active:
            return
        await session.stop_consumer()
        try:
            from src.agent.session_final_save import final_runtime_save
            await final_runtime_save(session, detach=lambda: self.detach_saved_runtime_session(
                session.session_id, expected_session=session, clear_events=False,
            ))
        except Exception:
            session.start_consumer()
            logger.exception("历史续聊保存失败，保留热驻留: %s", session.session_id)
            return

        session.compiled_graph = None
        session._checkpoint_graph_builder = None
        session._checkpoint_saver = None
        session.tools = []

    @asynccontextmanager
    async def session_runtime(self, session_id: str):
        """为一次会话操作确保 Graph 可用，并在历史续聊后卸载。"""
        session = self.get_session(session_id)
        if session is None:
            yield None
            return
        from src.agent.checkpoint_branch_access import assert_branch_entry
        from src.session_runtime.activation import prepare_turn_entry
        assert_branch_entry(session)
        if getattr(session, "runtime_kind", "native") != "native":
            yield await prepare_turn_entry(session)
            return
        from src.session_runtime.availability import check_saved_native_model
        check_saved_native_model(session)
        from src.agent.checkpoint_branch_runtime import workflow_history_source
        if workflow_history_source(session):
            from src.agent.checkpoint_branches import branch_error
            raise branch_error("工作流原会话只能通过历史分叉继续", code="workflow_history_fork_required")
        await session.refresh_checkpoint_projection(persist=False)
        managed = (
            session.lifecycle_profile == _HISTORICAL_CONVERSATION_PROFILE
            or (
                session.compiled_graph is None
                and self.can_rehydrate_session(session)
            )
        )
        if not managed:
            yield session
            return

        lock = self._historical_runtime_locks.setdefault(
            session_id, asyncio.Lock(),
        )
        async with lock:
            session = self.get_session(session_id)
            if session is None:
                yield None
                return
            if session.compiled_graph is None:
                session = await self._rehydrate_historical_session(session)
            try:
                yield session
            finally:
                await self._deactivate_historical_session(session)
