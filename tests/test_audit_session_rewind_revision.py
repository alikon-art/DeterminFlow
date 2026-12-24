"""Audit stale rewind recovery against the real session-file revision check."""
from __future__ import annotations

import asyncio
from copy import deepcopy

import pytest

from src import config
from src.agent.checkpoint_branches import CheckpointBranchError
from src.agent.session import AgentSession
from tests.test_session_history_web import entry


def test_rejected_stale_rewind_cannot_overwrite_another_writers_newer_history(monkeypatch, tmp_path):
    """A second owner saves a new turn before the stale owner tries rewind.

    The rewind correctly fails CAS, but _persist_rewind adopts the newer disk
    revision while restoring older content. Its next ordinary flush silently
    erases the other owner's completed turn. Product location:
    src/agent/session_history.py:271-281.
    """
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)

    async def scenario():
        stale = AgentSession.from_dict({
            "session_id": "audit-rewind", "session_type": "main", "agent_type": "test",
            "record": [entry(1, "user", "first input"), entry(2, "assistant", "first output"),
                       entry(3, "user", "second input"), entry(4, "assistant", "second output")],
        })
        await stale.async_save(force=True, strict=True)
        current = AgentSession.load(stale.session_id)
        await current.add_message("user", "new input from another owner")
        await current.add_message("assistant", "new output from another owner")
        await current.async_save(force=True, strict=True)
        expected = deepcopy(current.record)

        with pytest.raises(CheckpointBranchError) as rejected:
            await stale.rewind_history("msg_00003")
        assert rejected.value.code == "save_failed"
        # The normal persistence timer retries dirty state with this method.
        await stale._flush_to_disk()

        assert AgentSession.load(stale.session_id).record == expected, (
            "a failed stale rewind must not authorize overwriting a newer committed turn"
        )

    asyncio.run(scenario())
