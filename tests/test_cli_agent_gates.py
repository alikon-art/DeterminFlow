"""阶段 B：运行时能力声明、资格门禁与 SessionManager 接入（Workflow/Cron 拒绝）。"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import src.config as config
from src.agent.session_manager import SessionManager
from src.cli_agent.capabilities import (
    CAPABILITY_FLAGS,
    CliRuntimeNotEligible,
    assert_cli_runtime_eligible,
    cli_runtime_ineligibility_reason,
    describe_runtimes,
    runtime_supports,
)
from src.extension_api import APPROVAL_REQUESTS, TERMINAL_TAKEOVER, TURN_INTERRUPT
from src.extension_host import ExtensionManager
from tests.session_runtime_fixture import LocalAdapter, fixture_registry

CLI_MODEL = "fixture:fixture-model"


def test_capability_declarations_are_explicit():
    registry = fixture_registry(
        capabilities={APPROVAL_REQUESTS, TERMINAL_TAKEOVER, TURN_INTERRUPT},
        takeover=lambda *_args: None,
    )
    runtimes = {item["kind"]: item for item in describe_runtimes(registry=registry)}
    assert set(runtimes) == {"native", "cli_fixture"}
    assert all(runtimes["native"]["capabilities"][flag] for flag in CAPABILITY_FLAGS)
    assert not any(runtimes["cli_fixture"]["capabilities"][flag] for flag in CAPABILITY_FLAGS)
    assert set(runtimes["cli_fixture"]["unsupported_reasons"]) == set(CAPABILITY_FLAGS) | {"steer", "queue", "rewind"}
    assert all(runtimes["cli_fixture"]["unsupported_reasons"].values())
    assert runtimes["cli_fixture"]["usage_accounting"] == "subscription"
    assert runtime_supports("native", "workflow_node", registry=registry)
    assert not runtime_supports("cli_fixture", "production", registry=registry)
    with pytest.raises(ValueError):
        runtime_supports("native", "nope")


def test_eligibility_only_for_local_interactive_main_and_sub():
    ok = dict(session_type="main", runtime_scope="interactive", enabled=True, runtime_role="controller")
    assert cli_runtime_ineligibility_reason(**ok) is None
    assert cli_runtime_ineligibility_reason(**{**ok, "session_type": "sub"}) is None
    assert "Workflow" in cli_runtime_ineligibility_reason(**{**ok, "is_workflow_node": True})
    assert "Workflow" in cli_runtime_ineligibility_reason(**{**ok, "runtime_scope": "workflow"})
    assert "Cron" in cli_runtime_ineligibility_reason(**{**ok, "checkpoint_kind": "cron"})
    assert "历史续聊" in cli_runtime_ineligibility_reason(**{**ok, "lifecycle_profile": "historical_conversation"})
    assert "禁用" in cli_runtime_ineligibility_reason(**{**ok, "enabled": False})
    assert "Controller" in cli_runtime_ineligibility_reason(**{**ok, "runtime_role": "workflow-executor"})
    with pytest.raises(CliRuntimeNotEligible):
        assert_cli_runtime_eligible(**{**ok, "is_workflow_node": True})


class StubModelManager:
    def __init__(self, providers: dict) -> None:
        self.providers = providers

    def get_provider(self, provider_id):
        provider = self.providers.get(provider_id)
        return dict(provider) if provider else None

    def get_model_provider_type(self, provider_id, _model):
        return self.providers[provider_id]["provider_type"]

    def get_all_models(self):
        return [f"{pid}:{m}" for pid, p in self.providers.items() for m in p["models"]]

    def get_model_info(self, _model_id):
        return {"maxContextTokens": 200000}

    def get_model_capabilities(self, model_id):
        provider_id = model_id.split(":", 1)[0]
        return {"provider_type": self.providers[provider_id]["provider_type"],
                "reasoning_efforts": ["low", "medium", "high"], "reasoning_control": {"aliases": {}}}


@pytest.fixture
def cli_environment(tmp_path, monkeypatch):
    binary = tmp_path / "fixture-cli"
    binary.touch(mode=0o700)
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", True)
    providers = {
        "fixture": {"provider_type": "cli_agent", "cli": "fixture", "cli_path": str(binary),
                    "models": ["fixture-model"], "name": "Fixture CLI"},
        "native": {"provider_type": "openai_compatible", "models": ["m1"], "api_key": "k", "base_url": "http://x"},
    }
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: StubModelManager(providers))
    monkeypatch.setattr("src.agent.session_manager._try_emit_event", lambda _event: None)

    async def no_preflight(*_args, **_kwargs):
        return None
    monkeypatch.setattr("src.agent.session_checkpoint.checkpoint_preflight", no_preflight)
    definition = SimpleNamespace(
        agent_type="main", model=CLI_MODEL, model_params={"reasoning_effort": "high"},
        prompt_template="main", system_prompt_template="", description="主代理", max_turns=9,
        include_skills=True, include_rules=True, tools=["*"], disallowed_tools=None,
    )
    monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _agent_type: definition)

    workspaces = tmp_path / "workspaces"

    def create_workspace(session_id, source_path=None):
        path = workspaces / session_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    manager = SessionManager()
    extension = ExtensionManager(tmp_path, enabled=[], discover_entry_points=False)
    extension.session_runtime_registry = fixture_registry()
    manager.inject_dependencies(
        workspace_manager=SimpleNamespace(create_workspace=create_workspace, base_dir=workspaces),
        extension_manager=extension,
    )
    from langchain_core.tools import StructuredTool
    from pydantic import BaseModel

    class Args(BaseModel):
        text: str = ""

    async def _noop(text: str = "") -> str:
        return text

    def _tool(name):
        return StructuredTool(name=name, description=f"{name} 描述", args_schema=Args, coroutine=_noop)

    tools = [_tool("send_message"), _tool("create_sub_session"), _tool("read_file"), _tool("delete_session")]
    manager.set_builders(
        SimpleNamespace(build=lambda *_a, **_k: "INNER PROMPT"),
        SimpleNamespace(build=lambda *_a, **_k: list(tools)),
    )
    return manager


def test_workflow_node_and_cron_reject_cli_runtime(cli_environment):
    manager = cli_environment

    async def scenario():
        workflow = await manager.create_sub_session(
            task_description="节点任务", agent_type="main", is_workflow_node=True,
            workflow_id="wf", task_id="t", node_id="n", parent_id=None,
        )
        cron = await manager.create_sub_session(
            task_description="定时任务", agent_type="main", checkpoint_kind="cron",
            checkpoint_source_job_id="job-1",
        )
        return workflow, cron

    workflow, cron = asyncio.run(scenario())
    assert workflow == {"success": False, "session_id": "", "error": "cli_runtime_not_eligible",
                        "message": "Workflow 节点不能使用 CLI 委托运行时"}
    assert cron["success"] is False and cron["error"] == "cli_runtime_not_eligible" and "Cron" in cron["message"]
    assert manager.sessions == {}


def test_disabled_environment_rejects_main_creation(cli_environment, monkeypatch):
    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", False)
    result = asyncio.run(cli_environment.create_main_session(agent_type="main"))
    assert result["success"] is False and result["error"] == "cli_runtime_not_eligible"


def test_main_creation_applies_explicit_cli_model_and_effort(cli_environment, monkeypatch):
    from src.agent.definition import get_agent_definition

    manager = cli_environment
    definition = get_agent_definition("main")
    monkeypatch.setattr(definition, "model", "native:m1")

    async def scenario():
        try:
            result = await manager.create_main_session(model_id=CLI_MODEL, reasoning_effort="xhigh")
            assert result["success"], result
            session = manager.get_session(result["session_id"])
            assert session.runtime_kind == "cli_fixture" and session.model_id == CLI_MODEL
            assert session.model_params == {"reasoning_effort": "xhigh"}
            assert session.delegate_runtime.startup.model_params == session.model_params
            assert definition.model == "native:m1"
            assert definition.model_params == {"reasoning_effort": "high"}
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_main_and_sub_sessions_run_on_the_cli_runtime(cli_environment, monkeypatch):
    manager = cli_environment

    async def scenario():
        created = await manager.create_main_session(agent_type="main")
        assert created["success"], created
        main = manager.get_session(created["session_id"])
        assert main.runtime_kind == "cli_fixture" and main.model_id == CLI_MODEL
        assert [tool.name for tool in main.tools] == ["send_message", "create_sub_session"]
        append = main.delegate_runtime.host.system_prompt()["text"]
        assert "INNER PROMPT" in append and "send_message" in append and main.session_id in append
        assert main.delegate_append_prompt == append
        startup = main.delegate_runtime.startup
        assert startup.max_turns == 9 and startup.model_params["reasoning_effort"] == "high"
        from src.cli_agent.bridge_routes import router as bridge_router
        assert bridge_router.prefix == "/api/cli-bridge"
        reply = await manager.send_message_to_session(main.session_id, "你好")
        assert reply["success"] and reply["reply"] == "你好"
        assert main.external_session_id
        assert main.get_summary()["runtime_kind"] == "cli_fixture"
        switched = await manager.update_session_model(main.session_id, model_id="native:m1", reasoning_effort=None)
        assert switched["success"] is False and "不能切换" in switched["message"]

        parent_received = asyncio.Event()
        run_turn = LocalAdapter.run_turn

        async def observe_adapter_turn(adapter, content):
            result = await run_turn(adapter, content)
            if adapter.startup.session_id == main.session_id:
                parent_received.set()
            return result

        monkeypatch.setattr(LocalAdapter, "run_turn", observe_adapter_turn)
        sub = await manager.create_sub_session(task_description="子任务", agent_type="main", parent_id=main.session_id)
        assert sub["success"], sub
        sub_session = manager.get_session(sub["session_id"])
        assert sub_session.runtime_kind == "cli_fixture" and sub_session.parent_id == main.session_id
        task = manager._sub_tasks[sub_session.session_id]
        await asyncio.wait_for(task, timeout=1)
        assert sub_session.status == "completed"
        assert sub_session.record[-1]["content"] == "子任务"
        # Sub 未经桥汇报，父会话应消费 Core 兜底路由的最终文本。
        await asyncio.wait_for(parent_received.wait(), timeout=1)
        await asyncio.wait_for(main.wait_invocation_complete(), timeout=1)
        routed, reply = main.record[-2:]
        assert routed["type"] == "user" and routed["content"].endswith("子任务")
        assert "[子Agent 本轮结束]" not in routed["content"]
        assert reply["type"] == "assistant" and reply["content"] == routed["content"]
        await manager.shutdown()
        assert not main.delegate_connected and not sub_session.delegate_connected

    asyncio.run(scenario())
