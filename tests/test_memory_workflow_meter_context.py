"""Workflow child isolation must not leak chat callbacks."""

import asyncio
from contextvars import ContextVar

from src.agent.session import AgentSession
from tests.test_workflow_agent_terminal_errors import _manager_with_capture, _stub_agent_definition
from tests.test_workflow_request_fingerprint import _stub_sub_session_runtime, _create_and_drain_sub_session


def test_real_sub_session_clean_context_drops_parent_context(monkeypatch):
    _stub_agent_definition(monkeypatch)
    _stub_sub_session_runtime(monkeypatch)
    unrelated_callback = ContextVar("test_parent_callback", default="absent")
    captured = []

    async def send(self, content, **kwargs):
        captured.append(unrelated_callback.get())
        self.status = "completed"
        return content

    monkeypatch.setattr(AgentSession, "send_message", send)

    async def scenario():
        manager, _ = _manager_with_capture()
        token = unrelated_callback.set("must-not-leak")
        try:
            await _create_and_drain_sub_session(
                manager, task_description="synthetic", agent_type="writer",
                is_workflow_node=True, workflow_id="memory-workflow", task_id="task-1",
            )
        finally:
            unrelated_callback.reset(token)

    asyncio.run(scenario())
    assert captured == ["absent"]
