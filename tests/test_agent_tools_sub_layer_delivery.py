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
    _make_stub_models,
    _make_prompt_manager,
    _configure_agents,
    _make_full_registry,
    _isolate_storage,
)


# ============================================================
# 4. 投递不丢失（方案 3.3 “投递”）
# ============================================================


def test_consume_loop_defers_while_blocked_and_processes_after_recovery(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)

    class _SuspendArgs(BaseModel):
        query: str = Field(default="")

    async def _suspend_tool(query: str = ""):
        from src.session.context import get_session_context
        return pending_tool_resolution(
            tool_call_id=get_session_context()["tool_call_id"],
            name="external_wait",
            metadata={"query": query},
        )

    suspend_tool = StructuredTool(
        name="external_wait",
        description="suspends turn",
        args_schema=_SuspendArgs,
        func=lambda **_kw: "",
        coroutine=_suspend_tool,
    )

    async def scenario():
        manager = SessionManager()
        approval_mgr = ApprovalManager()
        manager.inject_dependencies(approval_manager=approval_mgr)

        processed = asyncio.Event()
        llm = ScriptedModel(
            responses=[
                # Turn 1: suspend on external tool call
                AIMessage(
                    content="",
                    tool_calls=[{"id": "ext-1", "name": "external_wait", "args": {"query": "x"}}],
                ),
                # Queued message 1 (after tool resolution)
                AIMessage(content="处理入队通知1"),
                # Queued message 2 (after checkpoint abandon)
                AIMessage(content="处理入队通知2"),
                # Queued message 3 (after approval resolved)
                AIMessage(content="处理入队通知3"),
            ]
        )
        session = AgentSession(session_id="main-defer", session_type="main")
        manager.register_main(session)
        session.setup_graph(llm=llm, tools=[suspend_tool])
        session.start_consumer()

        try:
            # --- 场景 A: pending_tool_resolutions (blocks_new_user_message) ---
            await session.send_message("触发外部工具挂起")
            assert session.status == "awaiting_tool_resolution"
            assert "ext-1" in session.pending_tool_resolutions

            async def cb1(event):
                if event.get("type") == "stream_end":
                    processed.set()

            await session.enqueue("通知1：来自子代理", priority=1, source="agent:sub1", event_callback=cb1)
            await asyncio.sleep(0.005)
            # 挂起期间不得处理、不得丢弃
            assert not processed.is_set()
            assert not session.inbox.empty()

            # 挂起解除后唤醒消费循环处理通知1
            session.pending_tool_resolutions.clear()
            session.status = "running"
            await session.abandon_checkpoint()
            session.notify_inbox_ready()
            await asyncio.wait_for(processed.wait(), timeout=1.0)
            await asyncio.wait_for(session.wait_invocation_complete(), timeout=1.0)
            assert session.get_last_assistant_message() == "处理入队通知1"

            # --- 场景 B: 未完成检查点 -> abandon_checkpoint 后自动唤醒 ---
            processed.clear()
            session.session_checkpoint = {"thread_id": f"{session.session_id}:t-pending", "turn_id": "t-pending"}
            await session.enqueue("通知2：检查点期间到达", priority=1, source="agent:sub2", event_callback=cb1)
            await asyncio.sleep(0.005)
            assert not processed.is_set()
            assert not session.inbox.empty()

            await session.abandon_checkpoint()
            await asyncio.wait_for(processed.wait(), timeout=1.0)
            await asyncio.wait_for(session.wait_invocation_complete(), timeout=1.0)
            assert session.get_last_assistant_message() == "处理入队通知2"

            # --- 场景 C: ApprovalManager 待审批 -> approve 后通过事件自动唤醒 ---
            processed.clear()
            req = approval_mgr.request_approval(command="rm -rf /tmp/demo", session_id=session.session_id)
            await session.enqueue("通知3：审批期间到达", priority=1, source="agent:sub3", event_callback=cb1)
            await asyncio.sleep(0.005)
            assert not processed.is_set()
            assert not session.inbox.empty()

            assert approval_mgr.approve(req.request_id) is True
            await asyncio.wait_for(processed.wait(), timeout=1.0)
            await asyncio.wait_for(session.wait_invocation_complete(), timeout=1.0)
            assert session.get_last_assistant_message() == "处理入队通知3"
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_route_message_activates_cold_interactive_main_session_before_delivery(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(
        tmp_path,
        monkeypatch,
        {"main": {"description": "main", "prompt_template": "main", "tools": ["*"]}},
    )
    models = _make_stub_models(str(tmp_path / "missing-cli"))
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)

    delivered = asyncio.Event()
    fake_llm = ScriptedModel(responses=[AIMessage(content="冷主会话已收到通知")])
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **_kw: fake_llm)

    async def on_chat(event: dict):
        if event.get("type") == "stream_end":
            delivered.set()

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", on_chat)

    async def scenario():
        manager = SessionManager()
        manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(manager, _make_full_registry(manager, tmp_path)))

        # 保存一个交互主会话到磁盘，然后从内存和目录移除（模拟冷态）
        cold_main = AgentSession(
            session_id="cold-main-1",
            session_type="main",
            agent_type="main",
            runtime_scope="interactive",
            task_description="冷主会话",
        )
        cold_main.model_id = "glm:glm-5"
        await cold_main.async_save(force=True, strict=True)

        # 子会话仍在内存中，parent_id 指向冷主会话
        sub = AgentSession(
            session_id="live-sub-1",
            session_type="sub",
            parent_id=cold_main.session_id,
            task_description="子任务",
        )
        manager.register_runtime_session(sub)
        assert cold_main.session_id not in manager.sessions

        activate_calls: list[str] = []
        orig_activate = manager.activate_main_session

        async def spy_activate(session_id: str) -> bool:
            activate_calls.append(session_id)
            return await orig_activate(session_id)

        monkeypatch.setattr(manager, "activate_main_session", spy_activate)

        try:
            result = await manager.route_message(sub.session_id, cold_main.session_id, "子任务回报")
            assert result["success"] is True, result
            assert activate_calls == [cold_main.session_id]
            activated = manager.sessions.get(cold_main.session_id)
            assert activated is not None and activated.compiled_graph is not None
            await asyncio.wait_for(delivered.wait(), timeout=1.0)
            await asyncio.wait_for(activated.wait_invocation_complete(), timeout=1.0)
            assert activated.get_last_assistant_message() == "冷主会话已收到通知"
            assert any("子任务回报" in str(m.get("content", "")) for m in activated.record)
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_route_message_discards_and_logs_when_target_deleted(tmp_path, monkeypatch, caplog):
    _isolate_storage(tmp_path, monkeypatch)

    async def scenario():
        manager = SessionManager()
        sub = AgentSession(
            session_id="orphan-sub",
            session_type="sub",
            parent_id="deleted-main",
            task_description="孤儿任务",
        )
        manager.register_runtime_session(sub)
        try:
            with caplog.at_level(logging.INFO, logger="src.agent.session_manager"):
                result = await manager.route_message(sub.session_id, "deleted-main", "回报内容")
            assert result["success"] is False
            assert "deleted-main" in result["message"]
            assert any("deleted-main" in rec.message and "丢弃" in rec.message for rec in caplog.records)
        finally:
            await manager.shutdown()

    asyncio.run(scenario())
