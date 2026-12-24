"""SessionManager hooks for sessions whose files storage retention moves away or puts back."""
from __future__ import annotations

import logging
from collections import Counter
from contextlib import contextmanager
from typing import Any, Iterable

from src.agent.session import AgentSession
from src.config import terminal_enabled

logger = logging.getLogger(__name__)

_ACTIVE_SUB_STATUSES = {"running", "streaming", "waiting"}
_chat_viewers: Counter[str] = Counter()


@contextmanager
def watch_chat_session(session_id: str | None):
    """Protect the viewed session through snapshot loading and disconnect."""
    if not session_id:
        yield
        return
    _chat_viewers[session_id] += 1
    try:
        yield
    finally:
        _chat_viewers[session_id] -= 1
        if not _chat_viewers[session_id]:
            del _chat_viewers[session_id]


class SessionStorageMixin:
    sessions: dict[str, AgentSession]
    _storage_hold: set[str]
    _session_catalog: Any
    _cold_session_lru: Any
    _sub_tasks: dict[str, Any]
    _runtime_attach_locks: Any

    def storage_blocker(self, session_ids: Iterable[str], *, viewers: bool = True,
                        unsaved: bool = True) -> str | None:
        """Why these sessions cannot be moved away right now; None when all are idle.

        Without ``viewers`` or ``unsaved``, an open window or unsaved changes
        do not count; the caller waits for the one or saves the other.
        """
        from src.terminal.manager import terminal_manager

        running_roots = terminal_manager.running_roots()
        for session_id in session_ids:
            if running_roots and (
                session_id in running_roots or self._get_delegation_root(session_id) in running_roots
            ):
                return "terminal_running"
            if viewers and _chat_viewers[session_id]:
                return "session_viewed"
            session = self.sessions.get(session_id)
            if session is None:
                continue
            sub_task = self._sub_tasks.get(session_id)
            attach_lock = self._runtime_attach_locks.get(session_id)
            if (
                session.status == "streaming"
                or session.invocation_active
                or session._invoke_lock.locked()
                or (unsaved and (session._save_dirty or session._save_lock.locked()))
                or not session.inbox.empty()
                or (attach_lock is not None and attach_lock.locked())
                or getattr(session, "checkpoint_stopping", False)
                or (sub_task is not None and not sub_task.done())
                or (session.session_type == "sub" and session.status in _ACTIVE_SUB_STATUSES)
            ):
                return "session_busy"
        return None

    async def save_idle_tree(self, root_session_id: str) -> str | None:
        """Save what an idle conversation tree holds only in memory; returns why it is not idle.

        A busy tree is left exactly as it is. Sub-sessions created since the
        last save are written too, so the tree on disk is complete.
        """
        from src.agent.session_lifecycle import SESSIONS_DIR

        session_ids = self._session_tree_ids(root_session_id)
        blocker = self.storage_blocker(session_ids, viewers=False, unsaved=False)
        if blocker is not None:
            return blocker
        for session_id in session_ids:
            session = self.sessions.get(session_id)
            if session is not None and (session._save_dirty
                                        or not (SESSIONS_DIR / f"{session_id}.json").exists()):
                await session.async_save(force=True, strict=True)
        return None

    def hold_for_storage(self, session_ids: Iterable[str]) -> None:
        """Answer lookups with "not found" while the files are being moved."""
        self._storage_hold.update(session_ids)

    def release_storage_hold(self, session_ids: Iterable[str]) -> None:
        self._storage_hold.difference_update(session_ids)

    async def unload_idle_sessions(self, session_ids: Iterable[str]) -> bool:
        """Seal and unload idle sessions; False means one of them could not be unloaded."""
        session_ids = tuple(session_ids)
        if self.storage_blocker(session_ids):
            return False
        for session_id in session_ids:
            session = self.sessions.get(session_id)
            if session is None:
                continue
            # A sealed object refuses a turn that raced past the idle check.
            session.request_termination()
            await session.stop_consumer()
            if session.invocation_active or session._save_dirty or not self._detach_runtime_registries(
                    session_id, expected_session=session):
                # It stays loaded, so it has to keep working: undo the seal.
                session._termination_requested = False
                session._abort_requested = False
                if session.compiled_graph is not None:
                    session.start_consumer()
                return False
        return True

    def forget_removed_sessions(self, session_ids: Iterable[str]) -> None:
        """Drop every in-memory trace of sessions whose files were moved away, and their pins."""
        from src.agent.session import _persistence_manager
        from src.web.event_bus import event_bus

        from src.terminal.manager import terminal_manager

        session_ids = tuple(session_ids)
        for session_id in session_ids:
            terminal_manager.forget_root(session_id)
            _persistence_manager.unregister(session_id)
            self.sessions.pop(session_id, None)
            self._cold_session_lru.pop(session_id, None)
            self._sub_tasks.pop(session_id, None)
            self._session_catalog.remove(session_id)
            event_bus.clear_session(session_id)
            self._signal_session_update(session_id)
        self.session_pins().discard(session_ids)

    def adopt_restored_sessions(self, session_ids: Iterable[str]) -> None:
        """List sessions whose files were put back while this process runs."""
        from src.agent.session_lifecycle import SESSIONS_DIR

        for session_id in session_ids:
            self._session_catalog.refresh(SESSIONS_DIR, session_id)
            self._signal_session_update(session_id)

    async def activate_main_session(self, session_id: str) -> bool:
        """Load an interactive main conversation from disk and make it ready for a turn.

        A restart does this for every conversation on disk; this is the same
        step for one that appears while the process runs.
        """
        from src.agent.definition import get_agent_definition, get_default_agent_definition
        from src.core.llm_client import create_startup_llm
        from src.core.model_manager import get_model_manager
        from src.session_runtime.availability import check_saved_native_model
        from src.session_runtime.errors import RuntimeUnavailableError

        current = self.sessions.get(session_id)
        if current is not None:
            if current.runtime_kind != "native":
                from src.session_runtime.activation import recover_delegate_main
                return current.session_type == "main" and await recover_delegate_main(self, current)
            if current.compiled_graph is not None and not current.termination_requested:
                try:
                    check_saved_native_model(current)
                except RuntimeUnavailableError:
                    return False
                return True
            if not self._detach_runtime_registries(session_id, expected_session=current):
                return False
        session = AgentSession.load(session_id)
        if session is None or session.session_type != "main" or session.runtime_scope != "interactive":
            return False
        self._normalize_loaded_status(session)
        if session.runtime_kind != "native":
            from src.session_runtime.activation import recover_delegate_main
            # 先发布只读历史，恢复失败时仍可以查看和删除。
            self.register_runtime_session(session)
            return await recover_delegate_main(self, session)
        agent_type = session.agent_type or "main"
        agent_def = get_agent_definition(agent_type) or get_default_agent_definition()
        models = get_model_manager()
        try:
            check_saved_native_model(session, model_manager=models)
        except RuntimeUnavailableError:
            self.register_runtime_session(session)
            return False
        configured = set(models.get_native_models())
        # Keep the conversation's own choice; a model that is gone falls back to the current one.
        model = next((candidate for candidate in (session.model_id, agent_def.model if agent_def else None)
                      if candidate in configured), None) or models.get_default_model()
        if not session.model_params and agent_def:
            session.model_params = dict(agent_def.model_params or {})
        llm = create_startup_llm(model_override=model, streaming=True, model_params=session.model_params)
        assembler = getattr(self, "_tool_assembler", None)
        terminal_context = {"session": session} if terminal_enabled() else {}
        if assembler is None:
            tools = []
        elif (agent_def.prompt_template if agent_def else "subagent") == "main":
            tools = assembler.build(agent_type, session_type="main", llm_client=llm, **terminal_context)
        else:
            tools = assembler.build(
                agent_type,
                session_type="main",
                agent_definition=agent_def,
                workspace_path=session.workspace_path or "",
                **terminal_context,
            )
        session.model_id = model
        builder = getattr(self, "_prompt_builder", None)
        if builder is not None:
            extension_context = ""
            if agent_def and agent_def.prompt_template == "main":
                extension_context = await self._build_extension_prompt_context(agent_type, agent_def)
            session.refresh_system_prompt(builder.build(
                agent_type,
                session=session,
                session_type="main",
                tools=tools,
                extension_context=extension_context,
                custom_append=getattr(agent_def, "system_prompt_template", "") or "",
            ))
        session.status = "running"
        session.setup_graph(llm=llm, tools=tools)
        session.start_consumer()
        self.register_runtime_session(session)
        logger.info("主会话 %s 已重新就绪", session_id)
        return True
