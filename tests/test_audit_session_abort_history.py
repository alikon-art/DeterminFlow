"""Audit agreement between stopped live history and its persisted reload."""
from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from src import config
from src.agent.session import AgentSession, _persistence_manager
from tests.test_session_checkpoint import build_session


def test_stop_after_completed_tool_preserves_the_same_context_before_and_after_reload(monkeypatch, tmp_path):
    """Stop on tool_end after a tool has produced a retained visible result.

    The off-mode graph has not yet copied its messages back to lc_messages.
    _rollback_on_error removes the input there but keeps user/AI/tool records,
    so immediate continuation forgets an already completed action while a
    restart remembers it. Product: src/agent/session.py:2949-2969,3149-3183.
    """
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)

    async def scenario():
        effects = []

        async def write():
            effects.append("created chapter")
            return "chapter was created successfully"

        tool = StructuredTool.from_function(coroutine=write, name="write", description="Local effect fixture")
        session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[
            AIMessage(content="creating chapter", tool_calls=[{"id": "write-once", "name": "write", "args": {}}]),
            AIMessage(content="finished"),
        ])
        session.session_type = "main"

        async def stop_after_result(event):
            if event["type"] == "tool_end":
                await session.abort()

        try:
            await session.send_message("create a chapter", stop_after_result, max_rounds=3)
            await session.async_save(force=True, strict=True)
            restored = AgentSession.load(session.session_id)
            assert effects == ["created chapter"]
            assert any(message["role"] == "tool" and message["content"] == "chapter was created successfully"
                       for message in restored.get_model_input_messages())
            assert session.get_model_input_messages() == restored.get_model_input_messages(), (
                "stopping must not make immediate continuation forget a completed action that reload remembers"
            )
        finally:
            _persistence_manager.unregister(session.session_id)

    asyncio.run(scenario())
