from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agent.session import AgentSession


class _ResumeGraph:
    def __init__(
        self,
        events: list[dict] | None = None,
        error: Exception | None = None,
        hang: asyncio.Event | None = None,
    ):
        self.events = events or []
        self.error = error
        self.hang = hang
        self.calls = 0
        self.states: list[dict] = []

    async def astream_events(self, state, **_kwargs):
        self.calls += 1
        self.states.append(state)
        if self.hang is not None:
            self.hang.set()
            await asyncio.Event().wait()
        for event in self.events:
            if event.get("event") == "on_chain_end":
                output = dict((event.get("data") or {}).get("output") or {})
                extra = list(output.get("messages") or [])
                event = {
                    **event,
                    "data": {
                        **(event.get("data") or {}),
                        "output": {
                            **output,
                            "messages": [*state["messages"], *extra],
                        },
                    },
                }
            yield event
        if self.error is not None:
            raise self.error


def _pending_session(*tool_call_ids: str, remaining: int = 2) -> AgentSession:
    session = AgentSession(session_type="sub", agent_type="test")
    session.record = [
        {"id": "msg_00001", "type": "user", "content": "执行操作"},
        {
            "id": "msg_00002",
            "type": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": "write", "arguments": "{}"},
                }
                for tool_call_id in tool_call_ids
            ],
        },
    ]
    session._msg_counter = 2
    session.lc_messages = [
        HumanMessage(content="执行操作"),
        AIMessage(
            content="",
            tool_calls=[
                {"id": tool_call_id, "name": "write", "args": {}}
                for tool_call_id in tool_call_ids
            ],
        ),
    ]
    session.pending_tool_resolutions = {
        tool_call_id: {
            "name": "write",
            "run_id": tool_call_id,
            "metadata": {"action_id": f"action-{tool_call_id}"},
        }
        for tool_call_id in tool_call_ids
    }
    session.pending_tool_remaining_rounds = remaining
    session.status = "awaiting_tool_resolution"
    return session


async def _no_save(*_args, **_kwargs):
    return None


def test_interactive_main_send_message_recovery_is_unchanged():
    async def scenario():
        session = AgentSession(
            session_type="main",
            agent_type="test",
            runtime_scope="interactive",
        )
        session.compiled_graph = _ResumeGraph(error=RuntimeError("provider failed"))
        session.async_save = _no_save

        async def no_compress(*_args, **_kwargs):
            return None

        session._check_and_compress_messages = no_compress
        try:
            await session.send_message("hello")
        except RuntimeError:
            pass
        return session

    session = asyncio.run(scenario())
    assert session.status == "running"
    assert session.failed_turn is not None
    assert session.failed_turn["retryable"] is True
    assert session.record == []


def test_send_message_stays_blocked_while_tool_result_is_pending():
    async def scenario():
        session = _pending_session("call-a")
        session.compiled_graph = _ResumeGraph()
        session.async_save = _no_save
        with pytest.raises(RuntimeError, match="外部工具"):
            await session.send_message("another turn")
        assert session.compiled_graph.calls == 0
        return session.status

    status = asyncio.run(scenario())
    assert status != "error"
