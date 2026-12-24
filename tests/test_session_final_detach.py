"""Final release keeps ownership through overlapping persistence writes."""
from __future__ import annotations

import asyncio
import threading
from unittest.mock import AsyncMock

import pytest

from src.agent.session import AgentSession, _persistence_manager
from src.agent.session_manager import SessionManager
from src.workflow.execution_loop import WorkflowLoopMixin
from src.workflow.runtime_models import NodeExecutionState


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", tmp_path)
    manager = SessionManager(cold_cache_max_entries=4, history_max_entries=0)
    yield manager
    for sid in list(manager.sessions):
        _persistence_manager.unregister(sid)


def scenario(environment, path):
    manager = environment
    session = AgentSession(session_id="final-detach", session_type="sub",
                           runtime_scope="workflow", workflow_id="w", task_id="t")
    session.status = "completed"
    session.compiled_graph = object()
    session.tools = [object()]
    session.cancel_active_invocation = AsyncMock(return_value=True)
    manager.register_runtime_session(session)
    node = NodeExecutionState(node_id="loop", session_id=session.session_id, status="completed")
    loop = WorkflowLoopMixin()
    loop._session_manager = manager
    if path == "loop":
        release = lambda: loop._reset_node_for_loop_iteration(node, 2)
    elif path == "historical":
        session.lifecycle_profile = "historical_conversation"
        release = lambda: manager._deactivate_historical_session(session)
    else:
        release = lambda: manager._release_runtime_session(session.session_id)
    return session, node, release


# All three detach entry points drain a queued flush. Exercise a failed flush
# at the loop boundary.
@pytest.mark.parametrize("path,second_fails", [
    ('loop', False),
    ('loop', True),
    ('historical', False),
    ('workflow', False),
])
def test_release_drains_a_flush_queued_behind_final_save(environment, path, second_fails):
    manager = environment
    session, node, release = scenario(environment, path)
    first_entered, first_release = threading.Event(), threading.Event()
    second_entered, second_release = threading.Event(), threading.Event()
    writes = []

    def save():
        writes.append(len(writes) + 1)
        entered, proceed = ((first_entered, first_release) if len(writes) == 1
                            else (second_entered, second_release))
        entered.set()
        assert proceed.wait(5)
        if second_fails and len(writes) == 2:
            raise OSError("overlapping persistence flush failed")

    session.save = save

    async def run():
        cleanup = asyncio.create_task(release())
        pending = None
        try:
            assert await asyncio.to_thread(first_entered.wait, 3)
            await session.async_save()  # A real non-force mutation while saving.
            pending = asyncio.create_task(session._flush_to_disk())
            await asyncio.sleep(0)
            first_release.set()
            assert await asyncio.to_thread(second_entered.wait, 3)
            assert not cleanup.done()
            assert manager.sessions[session.session_id] is session
            assert node.session_id == session.session_id
            second_release.set()
            await asyncio.wait_for(asyncio.gather(cleanup, pending), 3)
            assert session.session_id not in manager.sessions
            assert session.session_id not in _persistence_manager._sessions
            assert writes == ([1, 2, 3] if second_fails else [1, 2])
            if path == "loop":
                assert node.session_id == ""
            if path in {"extension", "historical"}:
                assert session.compiled_graph is None and session.tools == []
        finally:
            first_release.set()
            second_release.set()
            await asyncio.gather(cleanup, *([pending] if pending else []), return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("path", ["loop", "historical", "workflow"])
def test_refused_detach_keeps_live_state_and_resumes_projection(environment, monkeypatch, path):
    manager = environment
    session, node, release = scenario(environment, path)
    session.save = lambda: None
    calls = []

    def refuse(sid, **kwargs):
        calls.append((sid, kwargs["expected_session"]))
        return False

    monkeypatch.setattr(manager, "detach_saved_runtime_session", refuse)

    async def run():
        try:
            if path == "loop":
                with pytest.raises(RuntimeError, match="detach refused"):
                    await release()
            else:
                await release()
            assert calls == [(session.session_id, session)]
            assert node.session_id == session.session_id and node.status == "completed"
            assert manager.sessions[session.session_id] is session
            assert session.compiled_graph is not None and session.tools
        finally:
            await session.stop_consumer()

    asyncio.run(run())


def test_loop_cleanup_cannot_detach_a_replacement(environment, monkeypatch):
    manager = environment
    session, node, release = scenario(environment, "loop")
    replacement = AgentSession(session_id=session.session_id)

    async def save(**kwargs):
        session._save_dirty = False
        # Simulate another owner taking over at an asynchronous save boundary.
        manager.register_runtime_session(replacement)

    monkeypatch.setattr(session, "async_save", save)

    async def run():
        with pytest.raises(RuntimeError, match="detach refused"):
            await release()
        assert manager.sessions[session.session_id] is replacement
        assert node.session_id == session.session_id

    asyncio.run(run())


def test_cancelled_loop_release_keeps_owner_until_queued_flush_finishes(environment):
    manager = environment
    session, node, release = scenario(environment, "loop")
    entered, proceed = threading.Event(), threading.Event()
    writes = []

    def save():
        writes.append(1)
        if len(writes) == 2:
            entered.set()
            assert proceed.wait(5)

    session.save = save
    original_save = session.async_save
    queued = []

    async def queue_flush(**kwargs):
        await original_save(**kwargs)
        await original_save()
        queued.append(asyncio.create_task(session._flush_to_disk()))
        await asyncio.sleep(0)

    session.async_save = queue_flush

    async def run():
        cleanup = asyncio.create_task(release())
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            cleanup.cancel()
            await asyncio.sleep(0)
            cleanup.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cleanup
            assert session._save_lock.locked()
            assert manager.sessions[session.session_id] is session
            assert node.session_id == session.session_id
        finally:
            proceed.set()
            await asyncio.gather(cleanup, *queued, return_exceptions=True)

    asyncio.run(run())
