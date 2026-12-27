from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src import config
from src.agent import definition
from src.agent.config_manager import AgentConfigManager
from src.agent.definition import ALL_AGENT_DISALLOWED_TOOLS, AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.core.approval_manager import ApprovalManager
from src.core.provider_adapters import get_model_param_schema, get_reasoning_control
from src.core.tool_resolution import pending_tool_resolution
from src.extension_api import (
    PROMPT_APPEND,
    SESSION_RESUME,
    SUBAGENTS_DISABLE,
    TOOLS_INJECT,
    DelegatedSessionRuntime,
    SessionRuntimeDeclaration,
    SessionRuntimeInstance,
)
from src.mcp.tool_adapter import create_session_tools
from src.prompts.manager import PromptManager
from src.session.context import set_session_context
from src.session.prompt_builder import PromptBuilder
from src.session.tool_assembler import SUB_SESSION_DISALLOWED_TOOLS, ToolAssembler
from src.session_runtime.activation import _attach_saved_runtime
from src.session_runtime.availability import list_runtime_models, validate_runtime_model_selection
from src.session_runtime.registry import SessionRuntimeRegistry
from src.tools.communication_tools import create_complete_task_tool, create_send_message_tool
from src.tools.registry import ToolRegistry
from src.tools.resource_reference_tools import create_resource_reference_tools
from src.web.api_routes import router as api_router
from tests._agent_tools_sub_layer_support import (
    ScriptedModel,
    _isolate_storage,
)


# ============================================================
# 3. 原生子代理回报与兜底转交（方案 3.3 “子代理”）
# ============================================================


def test_native_subagent_fallback_forwards_full_text_once_per_turn_under_4000_chars(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    routed: list[dict[str, str]] = []

    async def capture_route(
        from_session_id: str, to_session_id: str, content: str, *, kind: str = "message", delivery: str = "auto",
    ) -> dict:
        del delivery
        routed.append({"from": from_session_id, "to": to_session_id, "content": content, "kind": kind})
        return {"success": True, "message": "ok"}

    monkeypatch.setattr(manager, "route_message", capture_route)

    parent = AgentSession(session_id="main-parent", session_type="main")
    manager.register_main(parent)

    long_reply = "A" * 400 + "TAIL_MUST_BE_TRUNCATED"
    sub = AgentSession(session_id="sub-native-1", session_type="sub", parent_id=parent.session_id)
    manager.register_runtime_session(sub)
    llm = ScriptedModel(responses=[AIMessage(content=long_reply), AIMessage(content="第二轮结论")])
    sub.setup_graph(llm=llm, tools=[])

    async def scenario():
        try:
            await sub.send_message("第一轮任务")
            assert len(routed) == 1
            assert routed[0]["from"] == sub.session_id
            assert routed[0]["to"] == parent.session_id
            assert routed[0]["content"] == long_reply
            assert routed[0]["kind"] == "turn_end"
            assert "[子Agent 本轮结束]" not in routed[0]["content"]

            await sub.send_message("第二轮任务")
            assert len(routed) == 2
            assert routed[1]["content"] == "第二轮结论"
            assert routed[1]["kind"] == "turn_end"
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_native_subagent_does_not_duplicate_after_complete_task_or_send_message_to_parent(
    tmp_path, monkeypatch
):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    routed: list[dict[str, str]] = []

    async def capture_route(
        from_session_id: str, to_session_id: str, content: str, *, kind: str = "message", delivery: str = "auto",
    ) -> dict:
        del delivery
        routed.append({"from": from_session_id, "to": to_session_id, "content": content, "kind": kind})
        return {"success": True, "message": "ok"}

    monkeypatch.setattr(manager, "route_message", capture_route)

    parent = AgentSession(session_id="main-p", session_type="main")
    manager.register_main(parent)

    # 1) 调用 complete_task 后不再发兜底消息
    sub_complete = AgentSession(session_id="sub-complete", session_type="sub", parent_id=parent.session_id)
    manager.register_runtime_session(sub_complete)
    sub_complete.setup_graph(
        llm=ScriptedModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"id": "call-1", "name": "complete_task", "args": {"summary": "已完成分析"}}],
                ),
                AIMessage(content="最终文字总结"),
            ]
        ),
        tools=[create_complete_task_tool(manager)],
    )

    # 2) 调用 send_message 给父会话后不再发兜底消息；发给其他会话时仍给父会话发兜底消息
    sub_send = AgentSession(session_id="sub-send", session_type="sub", parent_id=parent.session_id)
    manager.register_runtime_session(sub_send)
    sub_send.setup_graph(
        llm=ScriptedModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-2",
                            "name": "send_message",
                            "args": {"session_id": parent.session_id, "content": "直接汇报父会话"},
                        }
                    ],
                ),
                AIMessage(content="第一轮结束"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call-3",
                            "name": "send_message",
                            "args": {"session_id": "sibling-1", "content": "发给兄弟会话"},
                        }
                    ],
                ),
                AIMessage(content="第二轮仅联系兄弟后的总结"),
            ]
        ),
        tools=[create_send_message_tool(manager)],
    )

    async def scenario():
        try:
            await sub_complete.send_message("任务1")
            assert len(routed) == 1
            assert routed[0]["content"] == "已完成分析"
            assert routed[0]["kind"] == "report"

            routed.clear()
            await sub_send.send_message("任务2-第一轮")
            assert len(routed) == 1
            assert routed[0]["to"] == parent.session_id
            assert routed[0]["content"] == "直接汇报父会话"

            routed.clear()
            await sub_send.send_message("任务2-第二轮")
            assert len(routed) == 2
            assert routed[0]["to"] == "sibling-1"
            assert routed[1]["to"] == parent.session_id
            assert routed[1]["content"] == "第二轮仅联系兄弟后的总结"
            assert routed[1]["kind"] == "turn_end"
        finally:
            await manager.shutdown()

    asyncio.run(scenario())
