from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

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
    ORCHESTRATION_TOOLS,
    ScriptedModel,
    _make_stub_models,
    _make_cli_registry,
    _make_prompt_manager,
    _configure_agents,
    _make_full_registry,
    _isolate_storage,
)


# ============================================================
# 2. 按能力标签组装工具和提示（方案 3.5）
# ============================================================


def test_sub_session_with_main_template_strips_orchestration_tools_and_delegation_prompt_native(
    tmp_path, monkeypatch
):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(
        tmp_path,
        monkeypatch,
        {
            "main": {
                "description": "main agent",
                "prompt_template": "main",
                "tools": ["*"],
                "available_for_sub_session": True,
            }
        },
    )
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **_kw: ScriptedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self: None)
    monkeypatch.setattr(AgentSession, "send_message", AsyncMock(return_value="ok"))

    manager = SessionManager()
    prompts = _make_prompt_manager(tmp_path)
    registry = _make_full_registry(manager, tmp_path)
    manager.set_builders(PromptBuilder(prompts), ToolAssembler(manager, registry))

    async def scenario():
        try:
            main_res = await manager.create_main_session(agent_type="main")
            assert main_res["success"] is True
            main_session = manager.get_session(main_res["session_id"])
            main_tool_names = {t.name for t in main_session.tools}
            assert ORCHESTRATION_TOOLS.issubset(main_tool_names)
            assert "多任务管理" in main_session.system_prompt
            assert "create_sub_session" in main_session.system_prompt

            sub_res = await manager.create_sub_session(
                task_description="子任务",
                agent_type="main",
                parent_id=main_session.session_id,
            )
            assert sub_res["success"] is True
            sub_session = manager.get_session(sub_res["session_id"])
            sub_tool_names = {t.name for t in sub_session.tools}
            assert ORCHESTRATION_TOOLS.isdisjoint(sub_tool_names)
            assert "read_file" in sub_tool_names
            assert "MAIN INTRO" in sub_session.system_prompt
            assert "多任务管理" not in sub_session.system_prompt
            assert "合理设置子会话任务粒度" not in sub_session.system_prompt
            assert "create_sub_session" not in sub_session.system_prompt
            view_tools = {"list_sessions", "get_session"}
            assert view_tools.isdisjoint(ALL_AGENT_DISALLOWED_TOOLS)
            assert (ORCHESTRATION_TOOLS - view_tools).issubset(ALL_AGENT_DISALLOWED_TOOLS)
            assert ORCHESTRATION_TOOLS.issubset(SUB_SESSION_DISALLOWED_TOOLS)
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_non_main_template_main_session_maps_legacy_view_tool_while_sub_strips_all(
    tmp_path, monkeypatch
):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(
        tmp_path,
        monkeypatch,
        {
            "observer": {
                "description": "non-main template observer",
                "prompt_template": "subagent",
                "tools": ["check_main_progress", "read_file", "start_session", "stop_session"],
                "available_for_sub_session": True,
            }
        },
    )

    manager = SessionManager()
    registry = _make_full_registry(manager, tmp_path)
    assembler = ToolAssembler(manager, registry)
    observer_def = definition.get_agent_definition("observer")
    assert observer_def is not None

    main_tools = assembler.build(
        "observer",
        session_type="main",
        agent_definition=observer_def,
        workspace_path=str(tmp_path),
    )
    main_names = {t.name for t in main_tools}
    assert "list_sessions" in main_names
    assert "get_session" in main_names
    assert "check_main_progress" not in main_names
    assert "check_sub_progress" not in main_names
    assert "read_file" in main_names
    assert "start_session" not in main_names
    assert "stop_session" not in main_names

    sub_tools = assembler.build(
        "observer",
        session_type="sub",
        agent_definition=observer_def,
        workspace_path=str(tmp_path),
    )
    sub_names = {t.name for t in sub_tools}
    assert ORCHESTRATION_TOOLS.isdisjoint(sub_names)
    assert "read_file" in sub_names


def test_sub_session_with_main_template_strips_orchestration_tools_and_delegation_prompt_cli_and_activation(
    tmp_path, monkeypatch
):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(
        tmp_path,
        monkeypatch,
        {
            "main": {
                "description": "main agent",
                "prompt_template": "main",
                "model": "cli:cli-model",
                "tools": ["*"],
                "available_for_sub_session": True,
            }
        },
    )
    binary = tmp_path / "fixture-cli"
    binary.touch()
    binary.chmod(0o700)
    models = _make_stub_models(str(binary))
    cli_registry = _make_cli_registry()
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)
    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", True)
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self: None)
    monkeypatch.setattr(AgentSession, "send_message", AsyncMock(return_value="ok"))

    work_dir = tmp_path / "ws"
    work_dir.mkdir()
    manager = SessionManager()
    manager._extension_manager = SimpleNamespace(
        session_runtime_registry=cli_registry,
        build_prompt_context=AsyncMock(return_value=""),
    )
    prompts = _make_prompt_manager(tmp_path)
    tool_registry = _make_full_registry(manager, tmp_path)
    manager.set_builders(PromptBuilder(prompts), ToolAssembler(manager, tool_registry))

    async def scenario():
        try:
            # 1) CLI Main 会话仍保留编排工具和委派提示
            main_res = await manager.create_main_session(agent_type="main", workspace_path=str(work_dir))
            assert main_res["success"] is True, main_res
            main_session = manager.get_session(main_res["session_id"])
            main_bridged = {t.name for t in main_session.delegate_bridge_tools}
            assert "create_sub_session" in main_bridged
            assert "多任务管理" in main_session.delegate_append_prompt
            assert "委派统一调用 create_sub_session" in main_session.delegate_append_prompt

            # 2) CLI Sub 会话选 main 模板：无编排工具、无委派提示段
            sub_res = await manager.create_sub_session(
                task_description="CLI 子任务",
                agent_type="main",
                parent_id=main_session.session_id,
                workspace_path=str(work_dir),
            )
            assert sub_res["success"] is True, sub_res
            sub_session = manager.get_session(sub_res["session_id"])
            sub_bridged = {t.name for t in sub_session.delegate_bridge_tools}
            assert ORCHESTRATION_TOOLS.isdisjoint(sub_bridged)
            assert "多任务管理" not in sub_session.system_prompt
            assert "create_sub_session" not in sub_session.system_prompt
            assert "多任务管理" not in sub_session.delegate_append_prompt
            assert "create_sub_session" not in sub_session.delegate_append_prompt
            assert "不要使用你自己的子代理或委派能力（CLI 自带的委派工具已关闭）。" in sub_session.delegate_append_prompt
            assert "任务完成或需要上级决定时调用 complete_task 或 send_message，然后结束本轮。" in sub_session.delegate_append_prompt
            task_brief = (work_dir / ".determinflow" / "TASK.md").read_text(encoding="utf-8")
            assert "create_sub_session" not in task_brief

            # 3) activation._attach_saved_runtime 恢复路径同样按 session_type="sub" 过滤
            saved_sub = AgentSession(
                session_id="cli-sub-recover",
                session_type="sub",
                parent_id=main_session.session_id,
                agent_type="main",
                workspace_path=str(work_dir),
            )
            saved_sub.runtime_kind = "cli_fixture"
            saved_sub.model_id = "cli:cli-model"
            saved_sub._delegate_runtime = object()  # 模拟可挂接的活跃子会话对象
            manager.register_runtime_session(saved_sub)
            await _attach_saved_runtime(manager, saved_sub)
            recovered_bridged = {t.name for t in saved_sub.delegate_bridge_tools}
            assert ORCHESTRATION_TOOLS.isdisjoint(recovered_bridged)
            assert "多任务管理" not in saved_sub.system_prompt
            assert "create_sub_session" not in saved_sub.delegate_append_prompt
            assert "不要使用你自己的子代理或委派能力（CLI 自带的委派工具已关闭）。" in saved_sub.delegate_append_prompt
            assert "任务完成或需要上级决定时调用 complete_task 或 send_message，然后结束本轮。" in saved_sub.delegate_append_prompt
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_cli_append_prompt_sub_keeps_non_delegation_rules_and_main_matches_baseline(tmp_path):
    from src.cli_agent.session_factory import build_append_prompt
    from src.prompts import create_orchestrator

    real_pm = PromptManager()
    builder = PromptBuilder(real_pm)
    agent_def = AgentDefinition(agent_type="subagent", description="通用子代理")

    main_session = AgentSession(
        session_id="cli-main-baseline",
        session_type="main",
        agent_type="main",
        workspace_path=str(tmp_path),
        system_prompt="AGENT INNER PROMPT",
    )
    sub_session = AgentSession(
        session_id="cli-sub-rules",
        session_type="sub",
        parent_id=main_session.session_id,
        agent_type="subagent",
        workspace_path=str(tmp_path),
        system_prompt="AGENT INNER PROMPT",
    )

    # 1) 正常路径（build_cli_adapter，读取真实 config/prompts_config.json）
    main_normal = build_append_prompt(builder, main_session, agent_def, [])
    baseline_main_normal = create_orchestrator(prompt_manager=real_pm).build_sub_agent_prompt(
        custom_append="AGENT INNER PROMPT",
        agent_type="main",
        include_skills=False,
        include_rules=False,
        is_workflow_node=False,
        prompt_template="cli_adapter",
        template_vars={
            "cli_session_id": main_session.session_id,
            "cli_agent_type": main_session.agent_type,
            "cli_agent_description": agent_def.description,
            "cli_role": "Main",
            "cli_worktree": str(tmp_path),
            "cli_tool_list": "（本会话没有可经桥使用的 DF 工具）",
        },
    )
    assert main_normal == baseline_main_normal
    assert (
        "不要使用你自己的子代理或委派能力（CLI 自带的委派工具已关闭），委派统一调用 create_sub_session。\n"
        "任务完成或需要上级决定时调用 complete_task 或 send_message，然后结束本轮。"
    ) in main_normal

    sub_normal = build_append_prompt(builder, sub_session, agent_def, [])
    assert "不要使用你自己的子代理或委派能力（CLI 自带的委派工具已关闭）。" in sub_normal
    assert "任务完成或需要上级决定时调用 complete_task 或 send_message，然后结束本轮。" in sub_normal
    assert "create_sub_session" not in sub_normal
    assert "委派统一调用" not in sub_normal

    # 2) 兜底路径（无 builder，走 _fallback_append_prompt）
    main_fallback = build_append_prompt(None, main_session, agent_def, [])
    assert main_fallback == (
        f"你正在 DeterminFlow 中作为会话 {main_session.session_id} 运行，"
        f"Agent 类型 {main_session.agent_type}：{agent_def.description}。\n"
        f"身份：Main。工作目录：{tmp_path}，只在其中修改文件。\n"
        "与 DF 的交互只通过 determinflow 这个 MCP 下的工具：\n（本会话没有可经桥使用的 DF 工具）\n"
        "不要使用你自己的子代理或委派能力，委派统一调用 create_sub_session。\n"
        "任务完成或需要上级决定时调用 complete_task 或 send_message，然后结束本轮。\n"
        "以下是本 Agent 的职责、Skill 与 Rule：\nAGENT INNER PROMPT"
    )

    sub_fallback = build_append_prompt(None, sub_session, agent_def, [])
    assert "不要使用你自己的子代理或委派能力（CLI 自带的委派工具已关闭）。" in sub_fallback
    assert "任务完成或需要上级决定时调用 complete_task 或 send_message，然后结束本轮。" in sub_fallback
    assert "create_sub_session" not in sub_fallback
    assert "委派统一调用" not in sub_fallback


@pytest.mark.parametrize(
    ("tool_name", "tool_args"),
    [
        ("create_sub_session", {"task_description": "nested"}),
        ("list_sessions", {}),
        ("get_session", {"session_id": "s1"}),
        ("delete_session", {"session_ids": ["s1"]}),
        ("get_session_messages", {"session_id": "s1"}),
    ],
)
def test_sub_session_execution_guard_rejects_all_orchestration_tools(tool_name, tool_args):
    manager = SessionManager()
    sub = AgentSession(session_id="sub-caller", session_type="sub", parent_id="main-root")
    manager.register_runtime_session(sub)

    manager.create_sub_session = AsyncMock(return_value={"success": True})
    manager.check_sub_progress = AsyncMock(return_value={"success": True})
    manager.check_main_progress = AsyncMock(return_value={"success": True})
    manager.delete_sessions = AsyncMock(return_value={"success": True})

    tools = {
        t.name: t
        for t in (*create_session_tools(manager), *create_resource_reference_tools(manager))
    }
    tool = tools[tool_name]

    async def scenario():
        set_session_context(session=sub, session_id=sub.session_id, session_type="sub")
        try:
            raw = await tool.ainvoke(tool_args)
            parsed = json.loads(raw)
            if tool_name == "get_session_messages":
                assert "error" in parsed and "主会话" in parsed["error"]
            else:
                assert parsed["success"] is False
                assert parsed["code"] == "sub_session_forbidden"
                assert tool_name in parsed["message"]
        finally:
            set_session_context()

    # tool_adapter 在各工具函数内部才导入这三个处理函数，替身打在 session_view 上，调用时才会拿到替身。
    list_sessions_for_caller = MagicMock(return_value={"success": True})
    get_session_view = AsyncMock(return_value={"success": True})
    delete_sessions_for_caller = AsyncMock(return_value={"success": True})
    with (
        patch("src.agent.session_view.list_sessions_for_caller", list_sessions_for_caller),
        patch("src.agent.session_view.get_session_view", get_session_view),
        patch("src.agent.session_view.delete_sessions_for_caller", delete_sessions_for_caller),
    ):
        asyncio.run(scenario())
    manager.create_sub_session.assert_not_awaited()
    manager.check_sub_progress.assert_not_awaited()
    manager.check_main_progress.assert_not_awaited()
    manager.delete_sessions.assert_not_awaited()
    list_sessions_for_caller.assert_not_called()
    get_session_view.assert_not_called()
    delete_sessions_for_caller.assert_not_called()
