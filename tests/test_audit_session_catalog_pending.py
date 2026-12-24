"""Audit startup visibility when JSON commits before its index projection."""
from __future__ import annotations

from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.session_index.journal import PendingJournal
from tests.test_session_catalog_hydration import indexed_sessions  # noqa: F401
from tests.test_session_index_store import database  # noqa: F401


def test_startup_lists_durable_session_when_only_its_index_write_was_interrupted(indexed_sessions, monkeypatch):
    """After a complete backfill, one JSON save survives an index outage.

    On restart the scanned coverage bypasses replay, and the catalog silently
    accepts a bounded page hiding this pending source. The saved conversation
    disappears from the list even though it opens by ID. Product locations:
    src/agent/session_catalog_hydration.py:49-54 and session_catalog.py:332-338.
    """
    env = indexed_sessions
    env.index_all()
    session = AgentSession(session_id="audit-pending", agent_type="test")
    session.record = [
        {"id": "msg_00001", "type": "user", "content": "saved input"},
        {"id": "msg_00002", "type": "assistant", "content": "saved output"},
    ]

    def unavailable(*args, **kwargs):
        raise ConnectionError("injected temporary index outage")

    with monkeypatch.context() as outage:
        outage.setattr(env.store, "upsert_session", unavailable)
        session.save()

    assert (env.sessions_dir / f"{session.session_id}.json").is_file()
    assert len(PendingJournal(env.data_dir).pending_paths(2)) == 1
    manager = SessionManager()
    manager.load_sessions(hot_runtime_scope="catalog")

    assert {row["session_id"] for row in manager.get_session_summaries()} == {session.session_id}, (
        "a committed session must remain discoverable while its SQL projection is pending"
    )
