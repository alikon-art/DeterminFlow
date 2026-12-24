"""U1 子代理层测试：create_sub_session 扩参校验、能力标签组装与硬门禁、原生兜底转交、投递不丢失。"""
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

ORCHESTRATION_TOOLS = frozenset({
    "create_sub_session",
    "check_sub_progress",
    "check_main_progress",
    "get_session_messages",
    "delete_session",
    "start_session",
    "stop_session",
})


class ScriptedModel(BaseChatModel):
    responses: list[AIMessage]
    position: int = 0
    received_messages: list[list] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-u1-test"

    def bind_tools(self, tools, **kwargs):
        return self

    def _next(self) -> AIMessage:
        idx = min(self.position, len(self.responses) - 1)
        self.position += 1
        return self.responses[idx]

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received_messages.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self._next())])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.received_messages.append(list(messages))
        response = self._next()
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=response.content,
                tool_call_chunks=[
                    {
                        "id": call["id"],
                        "name": call["name"],
                        "index": index,
                        "args": json.dumps(call["args"], ensure_ascii=False),
                    }
                    for index, call in enumerate(response.tool_calls)
                ],
            )
        )


class StubModelManager:
    def __init__(self, providers: dict[str, dict[str, Any]], default_model: str = "glm:glm-5"):
        self._providers = providers
        self._default_model = default_model

    def get_all_models(self) -> list[str]:
        result: list[str] = []
        for pid, cfg in self._providers.items():
            for name in cfg.get("models", []):
                result.append(f"{pid}:{name}")
        return result

    def get_native_models(self) -> list[str]:
        return [
            mid
            for mid in self.get_all_models()
            if self._providers[mid.split(":", 1)[0]].get("provider_type") != "cli_agent"
        ]

    def get_provider(self, provider_id: str) -> dict[str, Any] | None:
        return self._providers.get(provider_id)

    def get_default_model(self) -> str:
        return self._default_model

    def get_default_params(self) -> dict[str, Any]:
        return {}

    def get_retry_config(self) -> dict[str, Any]:
        return {}

    def get_model_info(self, model_override: str | None = None) -> dict[str, Any]:
        return {"maxContextTokens": 128000}

    def get_model_capabilities(self, model_id: str) -> dict[str, Any]:
        pid, _ = model_id.split(":", 1)
        provider = self._providers[pid]
        ptype = provider["provider_type"]
        model_params = get_model_param_schema(ptype)
        return {
            "provider_type": ptype,
            "reasoning_control": get_reasoning_control(ptype),
            "reasoning_efforts": list(model_params.get("reasoning_effort", {}).get("options", [])),
            "model_params": model_params,
            "supports_image_input": False,
        }


def _make_stub_models(cli_path: str) -> StubModelManager:
    return StubModelManager(
        providers={
            "glm": {
                "name": "GLM",
                "provider_type": "glm",
                "models": ["glm-5"],
            },
            "qwen": {
                "name": "Qwen",
                "provider_type": "qwen",
                "models": ["qwen-max"],
            },
            "compat": {
                "name": "Compat",
                "provider_type": "openai_compatible",
                "models": ["plain-1"],
            },
            "cli": {
                "name": "CLI Fixture",
                "provider_type": "cli_agent",
                "cli": "fixture",
                "cli_path": cli_path,
                "models": ["cli-model"],
            },
        },
        default_model="glm:glm-5",
    )


def _make_cli_registry(binary_name: str = "fixture") -> SessionRuntimeRegistry:
    class DummyRuntime(SessionRuntimeInstance):
        def __init__(self, host, startup):
            self.host = host
            self.startup = startup

        async def run_turn(self, content: str) -> str:
            return f"cli-reply:{content}"

        async def interrupt(self) -> None:
            pass

        async def close(self) -> None:
            pass

    async def _probe(_provider, _model):
        return {"ok": True}

    registry = SessionRuntimeRegistry(owner_is_running=lambda _pid: True)
    registry.register_plugin(
        "test-plugin",
        [
            SessionRuntimeDeclaration(
                kind="cli_fixture",
                label="Fixture CLI",
                cli=binary_name,
                executables=("fixture-cli",),
                usage_accounting="subscription",
                capabilities=frozenset({PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE, SESSION_RESUME}),
                execution=DelegatedSessionRuntime(create=DummyRuntime, probe=_probe),
            )
        ],
    )
    return registry


def _make_prompt_manager(tmp_path: Path) -> PromptManager:
    prompts_file = tmp_path / "prompts.json"
    prompts_file.write_text(
        json.dumps(
            {
                "agents": {
                    "main": {
                        "sections": [
                            {"name": "intro", "content": "MAIN INTRO", "enabled": True, "order": 0},
                            {
                                "name": "multi_agent",
                                "content": "## 多任务管理\n你可以调用 create_sub_session 派子代理",
                                "enabled": True,
                                "order": 1,
                            },
                            {
                                "name": "notification",
                                "content": "（已合并到 multi_agent section）",
                                "enabled": True,
                                "order": 2,
                            },
                            {
                                "name": "sub_agent_strategy",
                                "content": "合理设置子会话任务粒度",
                                "enabled": True,
                                "order": 3,
                            },
                            {
                                "name": "subagent-usage",
                                "content": "（已合并到 sub_agent_strategy section）",
                                "enabled": True,
                                "order": 4,
                            },
                            {"name": "session_meta", "content": "{{session_meta}}", "enabled": True, "order": 5},
                        ]
                    },
                    "subagent": {
                        "sections": [
                            {"name": "sub_identity", "content": "SUB IDENTITY", "enabled": True, "order": 0},
                            {"name": "custom_task_context", "content": "{{custom_append}}", "enabled": True, "order": 1},
                        ]
                    },
                    "cli_adapter": {
                        "sections": [
                            {"name": "cli_identity", "content": "CLI {{cli_session_id}} {{cli_role}}", "enabled": True, "order": 0},
                            {"name": "cli_tools", "content": "TOOLS:\n{{cli_tool_list}}", "enabled": True, "order": 1},
                            {
                                "name": "cli_delegation",
                                "content": (
                                    "不要使用你自己的子代理或委派能力（CLI 自带的委派工具已关闭），委派统一调用 create_sub_session。\n"
                                    "任务完成或需要上级决定时调用 complete_task 或 send_message，然后结束本轮。"
                                ),
                                "enabled": True,
                                "order": 2,
                            },
                            {"name": "custom_task_context", "content": "{{custom_append}}", "enabled": True, "order": 3},
                        ]
                    },
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return PromptManager(prompts_file, tmp_path / "cache.json", tmp_path / "history.json")


def _configure_agents(tmp_path: Path, monkeypatch, agents: dict[str, dict[str, Any]]) -> AgentConfigManager:
    path = tmp_path / "agents.json"
    path.write_text(json.dumps({"agents": agents}, ensure_ascii=False), encoding="utf-8")
    cfg = AgentConfigManager(path)
    monkeypatch.setattr(definition, "_agent_config_manager", cfg)
    return cfg


def _make_full_registry(manager: SessionManager, tmp_path: Path) -> ToolRegistry:
    groups_path = tmp_path / "tool_groups.json"
    groups_path.write_text(json.dumps({"groups": {}}), encoding="utf-8")
    registry = ToolRegistry(groups_path)
    for tool in create_session_tools(manager):
        registry.register_from_structured_tool(tool, factory=lambda t=tool, **_deps: t)
    for tool in create_resource_reference_tools(manager):
        registry.register_from_structured_tool(tool, factory=lambda t=tool, **_deps: t)

    async def _noop(**_kwargs) -> str:
        return "{}"

    class _NoopArgs(BaseModel):
        value: str = Field(default="")

    for extra_name in ("start_session", "stop_session", "read_file"):
        tool = StructuredTool(
            name=extra_name,
            description=f"stub {extra_name}",
            args_schema=_NoopArgs,
            func=lambda **_kwargs: "{}",
            coroutine=_noop,
        )
        registry.register_from_structured_tool(tool, factory=lambda t=tool, **_deps: t)
    return registry


def _isolate_storage(tmp_path: Path, monkeypatch) -> None:
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(exist_ok=True)
    monkeypatch.setattr("src.config.SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)
    monkeypatch.setattr("src.agent.session_manager._try_emit_event", lambda _event: None)
    monkeypatch.setattr("src.agent.session_lifecycle._try_emit_event", lambda _event: None)
    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli_launch", raising=False)
