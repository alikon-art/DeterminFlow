from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Annotated, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import InjectedToolArg, StructuredTool
from pydantic import BaseModel

from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.web.api_routes import get_session_system_prompt


def test_prompt_inspection_uses_llm_visible_tool_schema():
    class ToolArgs(BaseModel):
        action: str
        runtime_callback: Annotated[Callable[[], None], InjectedToolArg]

    def invoke_tool(action: str, runtime_callback: Callable[[], None]) -> str:
        """Run an action."""
        return action

    tool = StructuredTool.from_function(
        invoke_tool,
        name="example_account",
        description="查询账号概况",
        args_schema=ToolArgs,
    )
    manager = SessionManager()
    session = AgentSession(
        session_id="active-sub",
        session_type="sub",
        agent_type="plugin-page-assistant",
        system_prompt="system",
    )
    session.tools = [tool]
    manager.sessions[session.session_id] = session
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(session_manager=manager),
        ),
    )

    response = asyncio.run(get_session_system_prompt(session.session_id, request))

    assert response["tools_count"] == 1
    inspected_tool = response["tools"][0]
    assert inspected_tool["name"] == "example_account"
    assert inspected_tool["parameters"] == {
        "action": {
            "type": "string",
            "description": "",
            "required": True,
        }
    }
    assert inspected_tool["schema"]["function"]["parameters"]["required"] == ["action"]
    assert "runtime_callback" not in inspected_tool["schema"]["function"]["parameters"]["properties"]
    assert response["token_estimate"]["tools"] > 0


def test_prompt_inspection_uses_actual_model_messages_not_display_record(monkeypatch):
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: SimpleNamespace(
            get_default_model=lambda: "provider:model",
            get_default_params=lambda: {
                "temperature": 0.7,
                "reasoning_effort": "high",
            },
            get_provider=lambda _provider_id: {},
        ),
    )
    manager = SessionManager()
    session = AgentSession(
        session_id="model-context",
        session_type="sub",
        agent_type="plugin-page-assistant",
        lifecycle_profile="task",
        system_prompt="system prompt",
        model_params={"temperature": 0.2, "reasoning_effort": "low"},
    )
    session.lc_messages = [
        SystemMessage(content="system prompt"),
        HumanMessage(
            content="<SYSTEM_INJECTION>date</SYSTEM_INJECTION>\n<USER_MESSAGE>你好</USER_MESSAGE>",
            additional_kwargs={
                "display_content": "你好",
                "source": "extension",
                "injection_meta": [{"name": "current_time"}],
            },
        ),
        AIMessage(content="回答"),
    ]
    session.record = [
        {"type": "user", "content": "你好"},
        {"type": "compression_divider", "content": "仅供前端展示"},
    ]
    manager.sessions[session.session_id] = session
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(session_manager=manager),
        ),
    )

    response = asyncio.run(get_session_system_prompt(session.session_id, request))

    assert response["context_scope"] == "current_effective"
    assert response["messages"] == [
        {"role": "system", "content": "system prompt"},
        {
            "role": "user",
            "content": "<SYSTEM_INJECTION>date</SYSTEM_INJECTION>\n<USER_MESSAGE>你好</USER_MESSAGE>",
        },
        {"role": "assistant", "content": "回答"},
    ]
    assert response["message_counts"] == {
        "system": 1,
        "user": 1,
        "assistant": 1,
        "tool": 0,
    }
    assert response["model_config"]["temperature"] == 0.2
    assert response["model_config"]["model_params"]["reasoning_effort"] == "low"


# --- Merged from test_extension_fork_reference.py ---
"""Plugin fork references cannot leak across owner boundaries."""
from types import SimpleNamespace


