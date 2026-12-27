"""创建子会话和发起会话时，返回实际模型，并在继承模型时带上思考档位。"""
from __future__ import annotations

import asyncio
import inspect
from typing import Any

from langchain_core.messages import AIMessage

from src.agent.session import AgentSession
from src.agent.session_creation_facts import classify_stored_sub_model
from src.agent.session_manager import SessionManager
from src.session.prompt_builder import PromptBuilder
from tests._agent_tools_sub_layer_support import (
    ScriptedModel,
    StubModelManager,
    _configure_agents,
    _isolate_storage,
    _make_prompt_manager,
)
from tests.test_session_orchestration_model_inheritance import _setup_orchestration_env


def _providers() -> dict[str, dict[str, Any]]:
    return {
        "deepseek": {
            "name": "DeepSeek",
            "provider_type": "deepseek",
            "models": ["deepseek-v4"],
        },
        "qwen": {
            "name": "Qwen",
            "provider_type": "qwen",
            "models": ["qwen-max"],
        },
        "glm": {
            "name": "GLM",
            "provider_type": "glm",
            "models": ["glm-5"],
        },
    }


def _agents() -> dict[str, dict[str, Any]]:
    return {
        "main": {
            "description": "main",
            "prompt_template": "main",
            "tools": ["*"],
            "model": "glm:glm-5",
            "model_params": {"thinking_enabled": True, "reasoning_effort": None, "thinking_budget": None},
        },
        "subagent": {
            "description": "sub",
            "prompt_template": "subagent",
            "tools": ["*"],
            "model_params": {"thinking_enabled": False, "reasoning_effort": "low", "thinking_budget": 1},
        },
        "researcher": {
            "description": "researcher",
            "prompt_template": "subagent",
            "tools": ["*"],
            "model": "qwen:qwen-max",
            "model_params": {"thinking_enabled": False, "reasoning_effort": "low", "thinking_budget": 9},
        },
    }


def _prepare(tmp_path, monkeypatch) -> tuple[SessionManager, list[dict[str, Any]]]:
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch, _agents())
    stub = StubModelManager(_providers(), default_model="glm:glm-5")
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: stub)
    seen: list[dict[str, Any]] = []

    def fake_create_llm(**kwargs):
        seen.append(kwargs)
        return ScriptedModel(responses=[AIMessage(content="ok")])

    monkeypatch.setattr("src.core.llm_client.create_llm", fake_create_llm)
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self: None)

    async def fake_send(self, *_args, **_kwargs):
        return ""

    monkeypatch.setattr(AgentSession, "send_message", fake_send)
    manager = SessionManager()
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), None)
    return manager, seen


def _parent(manager: SessionManager, session_id: str, model_id: str | None, params: dict) -> AgentSession:
    parent = AgentSession(session_id=session_id, session_type="main", model_params=dict(params))
    parent.model_id = model_id
    manager.register_runtime_session(parent)
    return parent


def _release_unconsumed_first_turn(manager: SessionManager, result: dict[str, Any]) -> None:
    """发起成功后，首轮消息还在队列里。本测试不启动消费循环，队列非空会被当成仍在执行。

    同一调用方最多同时有 3 个正在执行的被发起会话。这里在下一次发起前清掉这条还没消费的首轮。
    """
    session_id = result.get("session_id")
    session = manager.sessions.get(session_id) if isinstance(session_id, str) else None
    if session is not None:
        session.clear_pending_inbox()


def test_create_sub_session_returns_model_facts_and_inherits_thinking(tmp_path, monkeypatch):
    manager, seen = _prepare(tmp_path, monkeypatch)
    parent = _parent(
        manager,
        "parent-1",
        "deepseek:deepseek-v4",
        {"thinking_enabled": True, "reasoning_effort": "high", "thinking_budget": 128},
    )

    async def scenario():
        try:
            inherited = await manager.create_sub_session("整理接口", parent_id=parent.session_id)
            assert inherited["success"] is True, inherited
            assert inherited["title"] == "整理接口"
            assert inherited["agent_type"] == "subagent"
            assert inherited["runtime_kind"] == "native"
            assert inherited["model"] == "deepseek:deepseek-v4"
            assert inherited["model_source"] == "inherited"
            assert inherited["thinking_enabled"] is True
            assert inherited["reasoning_effort"] == "high"
            assert "requested_reasoning_effort" not in inherited
            child = manager.sessions[inherited["session_id"]]
            assert child.model_params["thinking_enabled"] is True
            assert child.model_params["reasoning_effort"] == "high"
            assert child.model_params["thinking_budget"] == 128
            assert seen[-1]["model_params"]["thinking_enabled"] is True

            owned = await manager.create_sub_session(
                "查资料", agent_type="researcher", parent_id=parent.session_id,
            )
            assert owned["success"] is True, owned
            assert owned["model"] == "qwen:qwen-max"
            assert owned["model_source"] == "agent"
            assert owned["thinking_enabled"] is False
            assert owned["reasoning_effort"] is None
            owned_session = manager.sessions[owned["session_id"]]
            assert owned_session.model_params["thinking_enabled"] is False
            assert owned_session.model_params["reasoning_effort"] == "low"
            assert owned_session.model_params["thinking_budget"] == 9

            explicit_effort = await manager.create_sub_session(
                "指定档位", parent_id=parent.session_id, reasoning_effort="low",
            )
            assert explicit_effort["success"] is True, explicit_effort
            assert explicit_effort["model_source"] == "inherited"
            assert explicit_effort["model"] == "deepseek:deepseek-v4"
            assert explicit_effort["thinking_enabled"] is True
            assert explicit_effort["reasoning_effort"] == "low"
            assert "requested_reasoning_effort" not in explicit_effort
            effort_session = manager.sessions[explicit_effort["session_id"]]
            assert effort_session.model_params["thinking_budget"] == 128

            ultra = await manager.create_sub_session(
                "别名档位",
                parent_id=parent.session_id,
                model_override="deepseek:deepseek-v4",
                reasoning_effort="ultra",
            )
            assert ultra["success"] is True, ultra
            assert ultra["model"] == "deepseek:deepseek-v4"
            assert ultra["model_source"] == "explicit"
            assert ultra["thinking_enabled"] is True
            assert ultra["reasoning_effort"] == "max"
            assert ultra["requested_reasoning_effort"] == "ultra"

            qwen_parent = _parent(
                manager,
                "parent-qwen",
                "qwen:qwen-max",
                {"thinking_enabled": True, "reasoning_effort": "low", "thinking_budget": 128},
            )
            rewritten = await manager.create_sub_session(
                "改写档位", parent_id=qwen_parent.session_id, reasoning_effort="high",
            )
            assert rewritten["success"] is True, rewritten
            assert rewritten["model_source"] == "inherited"
            assert rewritten["reasoning_effort"] == "xhigh"
            assert rewritten["requested_reasoning_effort"] == "high"
            assert manager.sessions[rewritten["session_id"]].model_params["thinking_budget"] is None

            parent.model_params = {"reasoning_effort": "high", "thinking_budget": 32}
            partial = await manager.create_sub_session("缺省思考开关", parent_id=parent.session_id)
            assert partial["success"] is True, partial
            assert partial["model_source"] == "inherited"
            assert partial["thinking_enabled"] is False
            assert partial["reasoning_effort"] is None
            partial_session = manager.sessions[partial["session_id"]]
            assert partial_session.model_params["thinking_enabled"] is False
            assert partial_session.model_params["reasoning_effort"] == "high"
            assert partial_session.model_params["thinking_budget"] == 32

            plain = _parent(manager, "parent-plain", None, {})
            defaulted = await manager.create_sub_session("默认模型", parent_id=plain.session_id)
            assert defaulted["success"] is True, defaulted
            assert defaulted["model_source"] == "default"
            assert defaulted["model"] == "glm:glm-5"
            assert defaulted["thinking_enabled"] is False
            assert defaulted["reasoning_effort"] is None
            assert "requested_reasoning_effort" not in defaulted
        finally:
            for task in list(manager._sub_tasks.values()):
                await task
            await manager.shutdown()

    asyncio.run(scenario())


def test_resume_model_source_compares_stored_model_without_merging_again():
    parent = AgentSession(session_id="parent", session_type="main")
    parent.model_id = "deepseek:deepseek-v4"
    agent = type("Def", (), {"model": "qwen:qwen-max"})()
    stored = AgentSession(session_id="stored", session_type="sub")

    stored.model_id = "qwen:qwen-max"
    assert classify_stored_sub_model(stored, agent, parent) == "agent"
    stored.model_id = "deepseek:deepseek-v4"
    assert classify_stored_sub_model(stored, agent, parent) == "inherited"
    stored.model_id = "glm:glm-5"
    assert classify_stored_sub_model(stored, agent, parent) == "explicit"
    stored.model_id = None
    assert classify_stored_sub_model(stored, type("Empty", (), {"model": None})(), parent) == "default"


def test_start_session_returns_model_facts_without_new_thinking_inheritance(tmp_path, monkeypatch):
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
            "provider_type": "deepseek",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["deepseek-v4"],
        },
        "qwen": {
            "name": "Qwen",
            "provider_type": "qwen",
            "base_url": "https://example.invalid/v1",
            "api_key": "test-key",
            "models": ["qwen-max"],
        },
    }
    agents = {
        "main": {
            "description": "main",
            "prompt_template": "main",
            "tools": ["*"],
            "model": "glm:glm-5",
            "available_for_sub_session": True,
            "model_params": {"thinking_enabled": False},
        },
        "researcher": {
            "description": "researcher",
            "prompt_template": "subagent",
            "tools": ["*"],
            "model": "qwen:qwen-max",
            "available_for_sub_session": True,
            "model_params": {"thinking_enabled": False, "reasoning_effort": "low"},
        },
    }
    manager, stub = _setup_orchestration_env(tmp_path, monkeypatch, providers=providers, agents=agents)
    original_capabilities = stub.get_model_capabilities

    def capabilities(model_id: str) -> dict[str, Any]:
        data = dict(original_capabilities(model_id))
        if model_id.startswith("deepseek:"):
            data["provider_type"] = "deepseek"
            data["reasoning_efforts"] = ["low", "high", "max"]
            data["reasoning_control"] = {"aliases": {"ultra": "max"}}
        return data

    stub.get_model_capabilities = capabilities
    # 首轮不进入消费循环。机器有负载时，前三个会话的首轮还没结束，第四次会撞上并发上限。
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self, **_kwargs: None)

    async def scenario():
        try:
            created = await manager.create_main_session(
                agent_type="main", model_id="deepseek:deepseek-v4", reasoning_effort="high",
            )
            assert created["success"] is True, created
            caller_id = created["session_id"]

            inherited = await manager.start_session(caller_session_id=caller_id, title="继承", prompt="开始")
            assert inherited["success"] is True, inherited
            _release_unconsumed_first_turn(manager, inherited)
            assert inherited["model"] == "deepseek:deepseek-v4"
            assert inherited["model_source"] == "inherited"
            assert inherited["runtime_kind"] == "native"
            assert inherited["agent_type"] == "main"
            assert inherited["title"] == "继承"
            assert inherited["thinking_enabled"] is True
            assert inherited["reasoning_effort"] == "high"
            assert "requested_reasoning_effort" not in inherited

            explicit = await manager.start_session(
                caller_session_id=caller_id,
                title="显式",
                prompt="开始",
                model="deepseek:deepseek-v4",
                reasoning_effort="ultra",
            )
            assert explicit["success"] is True, explicit
            _release_unconsumed_first_turn(manager, explicit)
            assert explicit["model_source"] == "explicit"
            assert explicit["model"] == "deepseek:deepseek-v4"
            assert explicit["reasoning_effort"] == "max"
            assert explicit["requested_reasoning_effort"] == "ultra"
            assert explicit["thinking_enabled"] is True

            agent_owned = await manager.start_session(
                caller_session_id=caller_id, title="定义", prompt="开始", agent_type="researcher",
            )
            assert agent_owned["success"] is True, agent_owned
            _release_unconsumed_first_turn(manager, agent_owned)
            assert agent_owned["model_source"] == "agent"
            assert agent_owned["model"] == "qwen:qwen-max"
            assert agent_owned["thinking_enabled"] is False
            assert agent_owned["reasoning_effort"] is None

            caller = manager.sessions[caller_id]
            caller.model_id = None
            caller.model_params = {}
            defaulted = await manager.start_session(caller_session_id=caller_id, title="默认", prompt="开始")
            assert defaulted["success"] is True, defaulted
            _release_unconsumed_first_turn(manager, defaulted)
            assert defaulted["model_source"] == "default"
            assert defaulted["model"] == "glm:glm-5"
            assert defaulted["reasoning_effort"] is None
            assert "requested_reasoning_effort" not in defaulted
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_route_message_accepts_kind_and_delivery_as_keyword_only():
    signature = inspect.signature(SessionManager.route_message)
    parameters = list(signature.parameters)
    assert parameters[:4] == ["self", "from_session_id", "to_session_id", "content"]
    kind = signature.parameters["kind"]
    delivery = signature.parameters["delivery"]
    assert kind.kind is inspect.Parameter.KEYWORD_ONLY
    assert delivery.kind is inspect.Parameter.KEYWORD_ONLY
    assert kind.default == "message"
    assert delivery.default == "auto"
