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
    _make_cli_registry,
    _make_prompt_manager,
    _configure_agents,
    _make_full_registry,
    _isolate_storage,
)


# ============================================================
# 1. create_sub_session 扩参与模型/档位校验
# ============================================================


def test_create_sub_session_args_static_schema_and_dynamic_agent_types(tmp_path, monkeypatch):
    _configure_agents(
        tmp_path,
        monkeypatch,
        {
            "main": {"description": "main", "prompt_template": "main", "available_for_sub_session": True},
            "subagent": {"description": "sub", "prompt_template": "subagent", "available_for_sub_session": True},
            "researcher": {"description": "res", "prompt_template": "subagent", "available_for_sub_session": True},
        },
    )
    tool = next(t for t in create_session_tools(SessionManager()) if t.name == "create_sub_session")
    schema = tool.args_schema.model_json_schema()
    props = schema["properties"]

    assert set(props) == {"task_description", "custom_prompt", "agent_type", "title", "model", "reasoning_effort"}
    assert schema["required"] == ["task_description"]
    assert "subagent" in props["agent_type"]["description"]
    assert "researcher" in props["agent_type"]["description"]
    assert "glm:glm-5" not in props["model"]["description"]
    assert "deepseek" not in props["model"]["description"]
    assert len(props["model"]["description"]) <= 60
    assert len(props["reasoning_effort"]["description"]) <= 60


def test_create_sub_session_title_and_explicit_model_effort_priority(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(
        tmp_path,
        monkeypatch,
        {
            "subagent": {
                "description": "sub",
                "prompt_template": "subagent",
                "model": "glm:glm-5",
                "model_params": {"reasoning_effort": "low", "thinking_budget": 2048},
                "tools": ["read_file"],
            }
        },
    )
    binary = tmp_path / "fixture-cli"
    binary.touch()
    binary.chmod(0o700)
    models = _make_stub_models(str(binary))
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)
    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", True)

    captured: list[dict[str, Any]] = []

    def fake_create_llm(**kwargs):
        captured.append(kwargs)
        return ScriptedModel(responses=[AIMessage(content="ok")])

    monkeypatch.setattr("src.core.llm_client.create_llm", fake_create_llm)
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self: None)
    monkeypatch.setattr(AgentSession, "send_message", AsyncMock(return_value="ok"))

    manager = SessionManager()
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(manager, _make_full_registry(manager, tmp_path)))
    parent = AgentSession(session_id="parent-1", session_type="main")
    parent.model_id = "compat:plain-1"
    manager.register_main(parent)
    tool = next(t for t in create_session_tools(manager) if t.name == "create_sub_session")

    async def scenario():
        set_session_context(session=parent, session_id=parent.session_id, session_type="main")
        try:
            raw = await tool.ainvoke({
                "task_description": "深度分析模块 A",
                "title": "模块 A 分析",
                "model": "qwen:qwen-max",
                "reasoning_effort": "high",
            })
            result = json.loads(raw)
            assert result["success"] is True, result
            sub = manager.get_session(result["session_id"])
            assert sub.custom_title == "模块 A 分析"
            assert sub.display_title == "模块 A 分析"
            assert sub.task_description == "深度分析模块 A"
            assert sub.model_id == "qwen:qwen-max"
            assert sub.model_params["reasoning_effort"] == "xhigh"
            assert sub.model_params["thinking_enabled"] is True
            assert sub.model_params["thinking_budget"] is None
            assert captured and captured[-1]["model_override"] == "qwen:qwen-max"
        finally:
            set_session_context()
            await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("payload", "cli_enabled", "expected_code", "expected_fragments"),
    [
        (
            {"task_description": "t", "model": "unknown:bad"},
            False,
            "invalid_model",
            ["glm:glm-5", "qwen:qwen-max", "compat:plain-1"],
        ),
        (
            {"task_description": "t", "model": "cli:cli-model"},
            False,
            "model_unavailable",
            ["cli:cli-model", "glm:glm-5", "qwen:qwen-max"],
        ),
        (
            {"task_description": "t", "model": "glm:glm-5", "reasoning_effort": "medium"},
            False,
            "invalid_reasoning_effort",
            ["low", "high", "max", "glm:glm-5", "qwen:qwen-max"],
        ),
        (
            {"task_description": "t", "model": "compat:plain-1", "reasoning_effort": "high"},
            False,
            "invalid_reasoning_effort",
            ["不支持", "glm:glm-5", "compat:plain-1"],
        ),
        (
            {"task_description": "t", "reasoning_effort": "ultra"},
            False,
            "invalid_reasoning_effort",
            ["glm:glm-5", "low", "high", "max"],
        ),
    ],
)
def test_create_sub_session_model_and_effort_validation_rejections(
    tmp_path, monkeypatch, payload, cli_enabled, expected_code, expected_fragments
):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(
        tmp_path,
        monkeypatch,
        {
            "subagent": {
                "description": "sub",
                "prompt_template": "subagent",
                "model": "glm:glm-5",
            }
        },
    )
    binary = tmp_path / "fixture-cli"
    binary.touch()
    binary.chmod(0o700)
    models = _make_stub_models(str(binary))
    registry = _make_cli_registry()
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)
    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", cli_enabled)

    manager = SessionManager()
    manager._extension_manager = SimpleNamespace(session_runtime_registry=registry)
    parent = AgentSession(session_id="parent-v", session_type="main")
    manager.register_main(parent)
    tool = next(t for t in create_session_tools(manager) if t.name == "create_sub_session")

    async def scenario():
        set_session_context(session=parent, session_id=parent.session_id, session_type="main")
        try:
            res = json.loads(await tool.ainvoke(payload))
            assert res["success"] is False
            assert res["code"] == expected_code
            for frag in expected_fragments:
                assert frag in res["message"], f"缺少 {frag!r} in {res['message']!r}"
            # CLI 禁用时不应把不可用 CLI 模型列为可用模型
            if not cli_enabled and expected_code != "model_unavailable":
                assert "cli:cli-model" not in res["message"]
        finally:
            set_session_context()
            await manager.shutdown()

    asyncio.run(scenario())


def test_api_models_all_and_validation_share_availability_source(tmp_path, monkeypatch):
    binary = tmp_path / "fixture-cli"
    binary.touch()
    binary.chmod(0o700)
    models = _make_stub_models(str(binary))
    registry = _make_cli_registry()
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)

    app = FastAPI()
    app.include_router(api_router)
    app.state.extension_manager = SimpleNamespace(session_runtime_registry=registry)
    client = TestClient(app)

    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", False)
    api_disabled = {m["value"]: m for m in client.get("/api/models/all").json()["models"]}
    assert api_disabled["cli:cli-model"]["runtime_available"] is False
    err, _ = validate_runtime_model_selection("cli:cli-model", None, model_manager=models, registry=registry)
    assert err is not None and err["code"] == "model_unavailable"

    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", True)
    api_enabled = {m["value"]: m for m in client.get("/api/models/all").json()["models"]}
    assert api_enabled["cli:cli-model"]["runtime_available"] is True
    assert [m["value"] for m in list_runtime_models(model_manager=models, registry=registry)] == list(api_enabled)
    err, overrides = validate_runtime_model_selection("cli:cli-model", "high", model_manager=models, registry=registry)
    assert err is None and overrides == {"reasoning_effort": "high"}
