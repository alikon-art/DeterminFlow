"""Audit final persistence using only disposable local session files."""
from __future__ import annotations

import asyncio

import pytest

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
from src.agent.session import AgentSession, _persistence_manager
from src.agent.session_manager import SessionManager


@pytest.mark.parametrize("residency", ["cold", "hot"])
def test_shutdown_preserves_unsaved_history_after_one_transient_save_failure(monkeypatch, tmp_path, residency):
    """A cold or hot session gains output, then its shutdown save fails once.

    SessionLifecycleMixin.shutdown keeps the session registered after that
    failure so the persistence manager's final flush can retry. The last
    message must still be on disk. Product: src/agent/session_lifecycle.py
    shutdown, then SessionPersistenceManager.flush_all.
    """
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)

    async def scenario():
        # The manager is process-global. Other tests leave dirty sessions in
        # it, and its flush semaphore binds to the first event loop that has
        # to wait. On a later loop the final flush cannot acquire that
        # semaphore, so this session's one injected failure is never retried.
        previous_sessions = _persistence_manager._sessions
        previous_timer = _persistence_manager._timer_task
        previous_semaphore = _persistence_manager._flush_semaphore
        _persistence_manager._sessions = {}
        _persistence_manager._flush_semaphore = asyncio.Semaphore(session_module._IO_FLUSH_SEMAPHORE)
        if previous_timer is not None:
            try:
                same_loop = previous_timer.get_loop() is asyncio.get_running_loop()
            except RuntimeError:
                same_loop = False
            if not same_loop:
                _persistence_manager._timer_task = None
        try:
            original = AgentSession(session_id="audit-shutdown", session_type="sub")
            original.status = "completed"
            await original.add_message("user", "earlier input")
            await original.async_save(force=True, strict=True)
            manager = SessionManager()
            session = manager.get_session(original.session_id)
            if residency == "hot":
                manager.register_runtime_session(session)
            await session.add_message("assistant", "last completed output")
            expected = list(session.record)
            real_save = session.save
            failed_once = False

            def fail_once():
                nonlocal failed_once
                if not failed_once:
                    failed_once = True
                    raise OSError("injected transient session write failure")
                real_save()

            monkeypatch.setattr(session, "save", fail_once)
            try:
                await manager.shutdown()
                restored = AgentSession.load(session.session_id)
                assert restored.record == expected, "successful shutdown lost the final completed output"
            finally:
                _persistence_manager.unregister(session.session_id)
        finally:
            _persistence_manager._sessions = previous_sessions
            _persistence_manager._timer_task = previous_timer
            _persistence_manager._flush_semaphore = previous_semaphore

    asyncio.run(scenario())
