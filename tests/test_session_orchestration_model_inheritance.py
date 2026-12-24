"""start_session 模型继承优先级与 CLI 拒绝规则测试。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from src.agent.session_manager import SessionManager
from src.agent.session_proposals import create_session_proposal, start_session_proposal
from src.core.workspace_manager import WorkspaceManager
from src.session.prompt_builder import PromptBuilder
from src.session.tool_assembler import ToolAssembler
from tests.test_agent_tools_session_layer import (
    ScriptedModel,
    StubModelManager,
    _configure_agents,
    _isolate_storage,
    _make_prompt_manager,
    _make_registry,
)


def _setup_orchestration_env(
    tmp_path: Path,
    monkeypatch,
    *,
    providers: dict[str, dict[str, Any]],
    agents: dict[str, dict[str, Any]],
    default_model: str = "glm:glm-5",
) -> tuple[SessionManager, StubModelManager]:
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch, agents)
    stub_models = StubModelManager(providers, default_model=default_model)
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: stub_models)
    monkeypatch.setattr(
        "src.core.llm_client.create_startup_llm",
        lambda **_kwargs: ScriptedModel(responses=[AIMessage(content="ok")]),
    )

    mgr = SessionManager()
    mgr._workspace_manager = WorkspaceManager(tmp_path / "workspaces")
    registry = _make_registry(mgr, tmp_path)
    mgr.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), ToolAssembler(mgr, registry))
    return mgr, stub_models


def test_start_session_inherits_caller_model_and_explicit_reasoning_effort(tmp_path, monkeypatch):
    providers = {
        "glm": {
            "name": "GLM",
            "provider_type": "openai",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["glm-5"],
        },
        "deepseek": {
            "name": "DeepSeek",
            "provider_type": "openai",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["deepseek-v4"],
        },
    }
    agents = {
        "main": {
            "description": "main agent",
            "prompt_template": "main",
            "tools": ["*"],
            "model": "glm:glm-5",
            "available_for_sub_session": True,
        },
    }
    mgr, _ = _setup_orchestration_env(
        tmp_path, monkeypatch, providers=providers, agents=agents
    )

    async def scenario():
        created = await mgr.create_main_session(
            agent_type="main",
            model_id="deepseek:deepseek-v4",
            reasoning_effort="high",
        )
        assert created["success"] is True
        caller_id = created["session_id"]

        # 不传 model 与 agent_type：继承 caller 的 model_id 与显式 reasoning_effort，不漂移到 main 默认值 glm:glm-5
        inherited = await mgr.start_session(
            caller_session_id=caller_id,
            title="继承任务",
            prompt="开始执行",
        )
        assert inherited["success"] is True
        child = mgr.sessions[inherited["session_id"]]
        assert child.model_id == "deepseek:deepseek-v4"
        assert child.model_params.get("reasoning_effort") == "high"

        # 显式传入 reasoning_effort 覆盖 caller 的档位
        override_effort = await mgr.start_session(
            caller_session_id=caller_id,
            title="覆盖档位",
            prompt="开始执行",
            reasoning_effort="low",
        )
        assert override_effort["success"] is True
        child_low = mgr.sessions[override_effort["session_id"]]
        assert child_low.model_id == "deepseek:deepseek-v4"
        assert child_low.model_params.get("reasoning_effort") == "low"

        await mgr.shutdown()

    asyncio.run(scenario())


def test_start_session_model_priority_explicit_then_agent_type_then_caller_then_main_default(
    tmp_path, monkeypatch
):
    providers = {
        "glm": {
            "name": "GLM",
            "provider_type": "openai",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["glm-5"],
        },
        "deepseek": {
            "name": "DeepSeek",
            "provider_type": "openai",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["deepseek-v4"],
        },
        "qwen": {
            "name": "Qwen",
            "provider_type": "openai",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["qwen-max"],
        },
    }
    agents = {
        "main": {
            "description": "main agent",
            "prompt_template": "main",
            "tools": ["*"],
            "model": "glm:glm-5",
            "available_for_sub_session": True,
        },
        "researcher": {
            "description": "researcher with model",
            "prompt_template": "subagent",
            "tools": ["*"],
            "model": "qwen:qwen-max",
            "available_for_sub_session": True,
        },
        "helper": {
            "description": "helper without model",
            "prompt_template": "subagent",
            "tools": ["*"],
            "available_for_sub_session": True,
        },
    }
    mgr, _ = _setup_orchestration_env(
        tmp_path, monkeypatch, providers=providers, agents=agents
    )

    async def scenario():
        created = await mgr.create_main_session(
            agent_type="main",
            model_id="deepseek:deepseek-v4",
            reasoning_effort="high",
        )
        caller_id = created["session_id"]

        # 1. 显式 model 优先级最高（即使 agent_type 自带模型）
        res_explicit = await mgr.start_session(
            caller_session_id=caller_id,
            title="显式模型",
            prompt="执行",
            agent_type="researcher",
            model="glm:glm-5",
        )
        assert res_explicit["success"] is True
        assert mgr.sessions[res_explicit["session_id"]].model_id == "glm:glm-5"
        assert mgr.sessions[res_explicit["session_id"]].model_params.get("reasoning_effort") is None

        # 2. 显式 agent_type 且定义带 model 时用定义的 model
        res_agent_model = await mgr.start_session(
            caller_session_id=caller_id,
            title="代理模型",
            prompt="执行",
            agent_type="researcher",
        )
        assert res_agent_model["success"] is True
        assert mgr.sessions[res_agent_model["session_id"]].model_id == "qwen:qwen-max"

        # 3. 显式 agent_type 但定义无 model 时继承 caller
        res_helper = await mgr.start_session(
            caller_session_id=caller_id,
            title="无模型代理",
            prompt="执行",
            agent_type="helper",
        )
        assert res_helper["success"] is True
        assert mgr.sessions[res_helper["session_id"]].model_id == "deepseek:deepseek-v4"
        assert mgr.sessions[res_helper["session_id"]].model_params.get("reasoning_effort") == "high"

        # 4. caller 无 model_id 时回退主代理定义默认值
        caller_no_model = await mgr.create_main_session(agent_type="main")
        caller_no_model_id = caller_no_model["session_id"]
        mgr.sessions[caller_no_model_id].model_id = None
        res_fallback = await mgr.start_session(
            caller_session_id=caller_no_model_id,
            title="主代理兜底",
            prompt="执行",
        )
        assert res_fallback["success"] is True
        assert mgr.sessions[res_fallback["session_id"]].model_id == "glm:glm-5"

        await mgr.shutdown()

    asyncio.run(scenario())


def test_start_session_inheriting_cli_caller_still_enforces_cli_rejection(tmp_path, monkeypatch):
    providers = {
        "glm": {
            "name": "GLM",
            "provider_type": "openai",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["glm-5"],
        },
        "codex": {
            "name": "Codex",
            "provider_type": "cli_agent",
            "cli_runtime": "cli_codex",
            "models": ["gpt-6.2-sol"],
        },
    }
    agents = {
        "main": {
            "description": "main agent",
            "prompt_template": "main",
            "tools": ["*"],
            "model": "glm:glm-5",
            "available_for_sub_session": True,
        },
    }
    mgr, _ = _setup_orchestration_env(
        tmp_path, monkeypatch, providers=providers, agents=agents
    )

    async def scenario():
        created = await mgr.create_main_session(agent_type="main", model_id="glm:glm-5")
        caller_id = created["session_id"]
        caller = mgr.sessions[caller_id]
        # 模拟发起会话当前使用的是 CLI 委托运行时模型
        caller.model_id = "codex:gpt-6.2-sol"

        # 未注册/不可用的 CLI 运行时必须被现有校验规则拒绝，不放宽
        rejected = await mgr.start_session(
            caller_session_id=caller_id,
            title="CLI继承测试",
            prompt="执行",
        )
        assert rejected["success"] is False
        assert rejected["code"] == "model_unavailable"

        # 即使绕过前端列表静态可用性，create_main_session 的 _reject_cli_runtime 同样生效
        monkeypatch.setattr(
            "src.session_runtime.availability.validate_runtime_model_selection",
            lambda *_args, **_kwargs: (None, {}),
        )
        rejected_by_gate = await mgr.start_session(
            caller_session_id=caller_id,
            title="CLI门禁测试",
            prompt="执行",
        )
        assert rejected_by_gate["success"] is False
        assert (
            rejected_by_gate.get("error") == "cli_runtime_not_eligible"
            or rejected_by_gate.get("code") == "runtime_unavailable"
        )

        await mgr.shutdown()

    asyncio.run(scenario())


def test_own_initiative_proposal_resolves_caller_model_at_start_time(tmp_path, monkeypatch):
    providers = {
        "glm": {
            "name": "GLM",
            "provider_type": "openai",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["glm-5"],
        },
        "deepseek": {
            "name": "DeepSeek",
            "provider_type": "openai",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["deepseek-v4"],
        },
    }
    agents = {
        "main": {
            "description": "main agent",
            "prompt_template": "main",
            "tools": ["*"],
            "model": "glm:glm-5",
            "available_for_sub_session": True,
        },
    }
    mgr, _ = _setup_orchestration_env(
        tmp_path, monkeypatch, providers=providers, agents=agents
    )

    async def scenario():
        created = await mgr.create_main_session(agent_type="main", model_id="glm:glm-5")
        caller = mgr.sessions[created["session_id"]]

        raw = await create_session_proposal(
            mgr,
            caller,
            title="后续建议",
            prompt="开始后续任务",
        )
        proposal_id = json.loads(raw)["proposal_id"]
        # 建议本身不缓存解析后的模型
        assert caller.proposals[0]["model"] is None

        # 提出建议后、真正开始前，发起会话切换了模型
        caller.model_id = "deepseek:deepseek-v4"
        started = await start_session_proposal(mgr, caller.session_id, proposal_id)
        assert started["ok"] is True
        child = mgr.sessions[started["session_id"]]
        assert child.model_id == "deepseek:deepseek-v4"

        await mgr.shutdown()

    asyncio.run(scenario())
