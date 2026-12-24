"""用假适配器验证 Provider 配置、错误出口和打断。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.cli_agent.session_factory import session_runtime_info
from src.core.model_manager import ModelManager
from src.core.model_probe import probe_configured_model
from src.extension_api import (
    APPROVAL_REQUESTS,
    PROMPT_APPEND,
    SESSION_RESUME,
    SUBAGENTS_DISABLE,
    TERMINAL_TAKEOVER,
    TOOLS_INJECT,
    TURN_INTERRUPT,
    CliQuotaExhausted,
    CliRuntimeError,
    DelegatedSessionRuntime,
    SessionRuntimeDeclaration,
)
from src.session_runtime.errors import RuntimeUnavailableError
from src.session_runtime.model_resolution import resolve_runtime_kind
from src.session_runtime.registry import SessionRuntimeRegistry
from src.web.api_routes import router
from tests.session_runtime_fixture import fixture_registry


def load_models(path, providers):
    path.write_text(json.dumps({"providers": providers, "default_params": {}}), encoding="utf-8")
    return ModelManager(str(path))


def test_provider_configuration_validates_cli_overrides_without_blocking_load(tmp_path, monkeypatch):
    models = load_models(tmp_path / "models.json", {
        "legacy": {"name": "Legacy", "provider_type": "cli_agent", "cli": "", "models": ["ok", "bad"],
                   "cli_path": "/local/claude", "models_config": {"bad": {"provider_type": "openai"}}},
        "native": {"name": "Native", "provider_type": "openai", "models": ["bad", "ok"],
                   "models_config": {"bad": {"provider_type": "cli_agent"}}},
    })
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)
    assert resolve_runtime_kind("legacy:ok") == "cli_claude"
    for provider in ("legacy", "native"):
        with pytest.raises(ValueError, match="Provider 顶层"):
            models.get_model_provider_type(provider, "bad")
    app = FastAPI()
    app.include_router(router)
    app.state.extension_manager = SimpleNamespace(session_runtime_registry=fixture_registry())
    client = TestClient(app)
    visible = client.get("/api/models/all").json()["models"]
    assert {model["value"] for model in visible} == {"legacy:ok", "native:ok"}

    body = {
        "provider_id": "new-cli", "name": "CLI", "provider_type": "cli_agent",
        "cli": "fixture", "models": ["m"], "cli_path": "/http/custom",
    }
    invalid = client.post("/api/model-providers", json={
        **body, "models_config": {"m": {"provider_type": "cli_agent"}},
    })
    assert invalid.status_code == 400 and "Provider 顶层" in invalid.json()["detail"]
    invalid = client.post("/api/model-providers", json={**body, "cli": "../bad"})
    assert invalid.status_code == 400
    created = client.post("/api/model-providers", json=body)
    assert created.status_code == 200 and created.json()["success"]
    assert models.get_provider("new-cli")["cli"] == "fixture"
    assert models.get_provider("new-cli")["cli_path"] == "/http/custom"
    assert resolve_runtime_kind("new-cli:m") == "cli_fixture"

    rejected = client.put("/api/model-providers/native", json={"provider_type": "cli_agent"})
    assert rejected.status_code == 400 and models.get_provider("native")["provider_type"] == "openai"
    updated = client.put("/api/model-providers/legacy", json={
        "name": "Legacy updated", "models_config": {}, "cli": "another", "cli_path": "/http/overwritten",
    })
    assert updated.status_code == 200 and models.get_provider("legacy")["cli_path"] == "/http/overwritten"
    assert resolve_runtime_kind("legacy:ok") == "cli_another"
    cleared = client.put("/api/model-providers/legacy", json={"cli_path": ""})
    assert cleared.status_code == 200 and "cli_path" not in models.get_provider("legacy")


@pytest.fixture
def environment(tmp_path, monkeypatch):
    binary = tmp_path / "fixture-cli"
    binary.write_text("模拟路径，仅用于本机路径校验", encoding="utf-8")
    binary.chmod(0o700)
    models = load_models(tmp_path / "models.json", {
        "cli": {"name": "Fixture", "provider_type": "cli_agent", "cli": "fixture", "models": ["m"],
                "cli_path": str(binary)},
    })
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)
    monkeypatch.setattr("src.config.CLI_AGENT_SESSIONS_ENABLED", True)
    monkeypatch.setattr("src.config.CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setenv("DETERMINFLOW_RUNTIME_ROLE", "controller")
    definition = SimpleNamespace(
        model="cli:m", model_params={}, prompt_template="subagent", system_prompt_template="",
        description="假运行时", max_turns=5,
    )

    def get_agent_definition(agent_type):
        fields = vars(definition).copy()
        fields["agent_type"] = agent_type
        return SimpleNamespace(**fields)

    monkeypatch.setattr("src.agent.definition.get_agent_definition", get_agent_definition)
    behavior = SimpleNamespace(
        before_create=None, create_error=None, turn_error=None, hold=False, instances=[], probes=[], events=[],
    )

    class FakeRuntime:
        def __init__(self, host, startup):
            if behavior.before_create:
                behavior.before_create(host)
            if behavior.create_error:
                raise behavior.create_error()
            self.host = host
            self.startup = startup
            self.entered = asyncio.Event()
            self.interrupted = asyncio.Event()
            behavior.instances.append(self)

        async def run_turn(self, content):
            self.entered.set()
            if behavior.hold:
                await self.interrupted.wait()
            if behavior.turn_error:
                raise behavior.turn_error()
            await self.host.remember_external_session_id("fixture-external")
            return content

        async def close(self):
            pass

        async def interrupt(self):
            self.interrupted.set()

    async def probe(provider, model):
        behavior.probes.append((provider, model))
        return {"ok": True, "version": "fixture", "model": model}

    def takeover(external_id, worktree, provider):
        return {"command": f"{provider['cli_path']} resume {external_id}", "cwd": worktree}

    registry = SessionRuntimeRegistry(owner_is_running=lambda owner: owner == "fixture")
    registry.register_plugin("fixture", [SessionRuntimeDeclaration(
        kind="cli_fixture", cli="fixture", label="Fixture CLI", usage_accounting="subscription",
        capabilities=frozenset({
            PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE, SESSION_RESUME,
            APPROVAL_REQUESTS, TURN_INTERRUPT, TERMINAL_TAKEOVER,
        }),
        execution=DelegatedSessionRuntime(FakeRuntime, probe, takeover),
        executables=("fixture-cli",),
    )])
    async def notify_session_end(_session):
        pass

    extension_manager = SimpleNamespace(session_runtime_registry=registry, notify_session_end=notify_session_end)
    manager = SessionManager()
    manager.inject_dependencies(
        extension_manager=extension_manager,
        workspace_manager=SimpleNamespace(create_workspace=lambda _session_id: tmp_path),
    )
    manager.set_builders(SimpleNamespace(build=lambda *_args, **_kwargs: "提示"), None)
    app = FastAPI()
    app.include_router(router)
    app.state.extension_manager = extension_manager
    app.state.session_manager = manager

    async def record(event):
        behavior.events.append(event)

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", record)
    return SimpleNamespace(
        app=app, manager=manager, registry=registry, behavior=behavior, binary=binary, models=models,
    )


@pytest.mark.parametrize(
    ("enabled", "registered", "executable_mode", "reason"),
    [
        (False, False, None, "CLI 委托运行时已在本环境禁用"),
        (True, False, None, "会话运行时未登记：cli_fixture"),
        (True, True, None, "本机未找到可用的 CLI：fixture"),
        (True, True, 0o600, "本机未找到可用的 CLI：fixture"),
        (True, True, 0o700, None),
    ],
    ids=["disabled", "unregistered", "missing-cli", "non-executable", "available"],
)
def test_model_list_reports_runtime_availability(environment, monkeypatch, enabled, registered, executable_mode, reason):
    environment.models.add_provider("native", {"name": "Native", "provider_type": "openai", "models": ["m"]})
    monkeypatch.setattr("src.config.CLI_AGENT_SESSIONS_ENABLED", enabled)
    if not registered:
        environment.app.state.extension_manager.session_runtime_registry = SessionRuntimeRegistry()
    if not executable_mode:
        environment.binary.unlink()
    else:
        environment.binary.chmod(executable_mode)
    # 拦截子进程启动，即使请求内部捕获错误也能检测到尝试。
    start_process = Mock(side_effect=AssertionError("模型列表不应启动子进程"))
    monkeypatch.setattr("subprocess.Popen", start_process)

    response = TestClient(environment.app).get("/api/models/all")

    assert response.status_code == 200
    cli, native = response.json()["models"]
    assert cli["value"] == "cli:m"
    assert cli["runtime_kind"] == "cli_fixture"
    assert cli["runtime_available"] is (reason is None)
    assert cli["runtime_unavailable_reason"] == reason
    assert native["value"] == "native:m"
    assert native["runtime_kind"] == "native"
    assert native["runtime_available"] is True
    assert native["runtime_unavailable_reason"] is None
    start_process.assert_not_called()
    assert not environment.behavior.probes and not environment.behavior.instances


@pytest.mark.parametrize(
    ("enabled", "role"),
    [(False, "controller"), (True, "workflow-executor")],
    ids=["disabled", "wrong-role"],
)
def test_environment_gate_blocks_both_probe_and_create(environment, monkeypatch, enabled, role):
    monkeypatch.setattr("src.config.CLI_AGENT_SESSIONS_ENABLED", enabled)
    monkeypatch.setenv("DETERMINFLOW_RUNTIME_ROLE", role)
    client = TestClient(environment.app)
    probe = client.post("/api/model-providers/models/probe", json={"model": "cli:m"})
    assert probe.status_code == 422 and probe.json()["detail"]["code"] == "cli_runtime_not_eligible"
    creation = client.post("/api/sessions/main/new", json={}).json()
    assert not creation["success"] and creation["error"] == "cli_runtime_not_eligible"
    assert not environment.behavior.probes and not environment.behavior.instances
    assert not environment.manager.sessions


@pytest.mark.parametrize(("code", "public_code"), [
    ("execution_limit", "execution_limit"),
    ("runtime_unavailable", "runtime_unavailable"),
    ("tool_timeout", "session_failed"),
])
def test_runtime_error_code_survives_create_message_and_stream_end(environment, code, public_code):
    behavior = environment.behavior
    if code == "runtime_unavailable":
        message = "提供方缺少本地会话凭据"
        factory = lambda: RuntimeUnavailableError(message)
    else:
        message = "会话已达到执行轮次上限" if code == "execution_limit" else "会话运行失败，请稍后再试"
        factory = lambda: CliRuntimeError("私有厂商文本", code=code)

    with TestClient(environment.app) as client:
        behavior.create_error = factory
        failed = client.post("/api/sessions/main/new", json={}).json()
        assert failed["code"] == failed["error"] == public_code and failed["message"] == message
        assert not environment.manager.sessions
        assert not list((environment.binary.parent / "cli-sessions").iterdir())
        behavior.create_error = None
        session_id = client.post("/api/sessions/main/new", json={}).json()["session_id"]
        try:
            behavior.turn_error = factory
            result = client.post(f"/api/sessions/{session_id}/message", json={"message": "测试"}).json()
            assert result["code"] == public_code and result["message"] == message
            for event_type in ("stream_end", "chain_end"):
                event = next(event for event in behavior.events if event["type"] == event_type)
                assert event["error"] == {"code": public_code, "message": message}
            detail = client.get(f"/api/sessions/{session_id}").json()
            assert detail["last_error"]["message"] == message and detail["last_error"]["code"] == public_code
            assert detail["runtime"]["provider"] == "fixture"
        finally:
            client.portal.call(environment.manager.shutdown)


def test_subscription_window_survives_stream_and_reload(environment):
    resets_at = 1900000000
    with TestClient(environment.app) as client:
        failure = lambda: CliQuotaExhausted("内部额度原文", resets_at=resets_at)
        environment.behavior.create_error = failure
        creation = client.post("/api/sessions/main/new", json={}).json()
        environment.behavior.create_error = None
        session_id = client.post("/api/sessions/main/new", json={}).json()["session_id"]
        try:
            environment.behavior.turn_error = failure
            result = client.post(f"/api/sessions/{session_id}/message", json={"message": "测试"}).json()
            event = next(item for item in environment.behavior.events if item["type"] == "stream_end")
            restored = AgentSession.load(session_id)
            for surface in (creation, result, event["error"], restored.last_error, restored.failed_turn["error"]):
                assert surface["code"] == "quota_exhausted" and surface["resets_at"] == resets_at
                assert surface["provider_error_code"] == "provider_quota_exhausted"
                assert surface["message"] == "模型额度或余额不足，窗口重置时间 2030-03-17T17:46:40+00:00"
        finally:
            client.portal.call(environment.manager.shutdown)


def test_unexpected_adapter_creation_failure_cleans_launch_state(environment):
    from src.cli_agent.session_tokens import session_tokens

    issued = []

    def allocate_before_failure(host):
        host.write_private_file("setup.txt", "临时启动文件")
        path = Path(host.bridge_launch()["env"]["DETERMINFLOW_SESSION_TOKEN_FILE"])
        issued.append((path.read_text(encoding="utf-8"), path))

    environment.behavior.before_create = allocate_before_failure
    environment.behavior.create_error = lambda: RuntimeError("内部构造失败")
    with TestClient(environment.app, raise_server_exceptions=False) as client:
        response = client.post("/api/sessions/main/new", json={})
        assert response.status_code == 200
        assert response.json() == {
            "success": False, "session_id": "", "error": "runtime_unavailable",
            "code": "runtime_unavailable", "message": "会话运行时实例无法创建",
        }
        token, path = issued[0]
        assert session_tokens.resolve(token) is None and not path.parent.exists()
        assert not environment.manager.sessions


@pytest.mark.parametrize("original", [None, b"previous task\r\n"], ids=["new-brief", "existing-brief"])
def test_failed_final_save_rolls_back_task_brief_and_launch(environment, monkeypatch, original):
    from src.cli_agent.session_tokens import session_tokens

    brief = environment.binary.parent / ".determinflow" / "TASK.md"
    if original is not None:
        brief.parent.mkdir()
        brief.write_bytes(original)
    issued = []

    def allocate(host):
        path = Path(host.bridge_launch()["env"]["DETERMINFLOW_SESSION_TOKEN_FILE"])
        issued.append((path.read_text(encoding="utf-8"), path))

    checked_brief = []

    async def fail_after_writing_brief(session):
        checked_brief.append(session.session_id.encode() in brief.read_bytes())
        raise OSError("注入最终保存失败")

    environment.behavior.before_create = allocate
    monkeypatch.setattr("src.agent.session_final_save.final_runtime_save", fail_after_writing_brief)
    with TestClient(environment.app) as client:
        response = client.post("/api/sessions/main/new", json={}).json()
        assert response["success"] is False and response["code"] == "runtime_unavailable"
        assert checked_brief == [True]
        token, path = issued[0]
        assert session_tokens.resolve(token) is None and not path.parent.exists()
        assert not environment.manager.sessions
        if original is None:
            assert not brief.exists()
        else:
            assert brief.read_bytes() == original


def test_sub_first_turn_notification_uses_public_failure(environment):
    async def scenario():
        manager = environment.manager
        main = await manager.create_main_session()
        assert main["success"]
        notifications = manager.notification_broadcaster.subscribe()
        try:
            environment.behavior.turn_error = lambda: CliRuntimeError("内部厂商错误正文")
            result = await manager.create_sub_session(
                task_description="子任务", agent_type="main", parent_id=main["session_id"],
                workspace_path=str(environment.binary.parent),
            )
            assert result["success"]
            event = await asyncio.wait_for(notifications.get(), timeout=1)
            assert event["type"] == "error" and event["from"] == result["session_id"]
            assert event["parent_session_id"] == main["session_id"]
            forwarded, = [item for item in environment.behavior.events if item["type"] == "notification"]
            assert forwarded == {"type": "notification", "session_id": main["session_id"], "data": event}
            assert "会话运行失败，请稍后再试" in event["content"]
            assert "内部厂商错误正文" not in event["content"]
        finally:
            manager.notification_broadcaster.unsubscribe(notifications)
            await manager.shutdown()

    asyncio.run(scenario())


def test_failed_sub_is_read_only_in_detail_http_and_websocket(environment):
    from src.web.ws_handlers import _process_session_message

    async def scenario():
        import httpx

        manager = environment.manager
        main = await manager.create_main_session()
        notifications = manager.notification_broadcaster.subscribe()
        try:
            environment.behavior.turn_error = lambda: CliRuntimeError("内部厂商错误正文")
            created = await manager.create_sub_session(
                task_description="子任务", agent_type="main", parent_id=main["session_id"],
                workspace_path=str(environment.binary.parent),
            )
            assert created["success"]
            session_id = created["session_id"]
            first_failure = await asyncio.wait_for(notifications.get(), 1)
            assert first_failure["from"] == session_id and first_failure["status"] == "error"
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=environment.app), base_url="http://test",
            ) as client:
                detail = (await client.get(f"/api/sessions/{session_id}")).json()
                assert detail["status"] == "error" and detail["runtime"]["attached"]
                http_error = (await client.post(
                    f"/api/sessions/{session_id}/message", json={"message": "再次投递"},
                )).json()
            environment.behavior.events.clear()
            await _process_session_message(manager, session_id, "再次投递")
            ws_error, = environment.behavior.events
            assert ws_error["session_id"] == session_id and ws_error["terminal"] is False
            assert detail["runtime"]["available"] is False
            reason = detail["runtime"]["unavailable_reason"]
            assert reason and "子会话" in reason
            for error in (http_error, ws_error):
                assert error["code"] == "runtime_unavailable" and error["message"] == reason
        finally:
            manager.notification_broadcaster.unsubscribe(notifications)
            await manager.shutdown()

    asyncio.run(scenario())


def test_idle_sessions_receive_runtime_deactivation_update(environment, monkeypatch):
    from src.session_runtime.deactivation import deactivate_runtime_owner

    async def scenario():
        events = []

        async def capture(event):
            events.append(event)

        monkeypatch.setattr("src.agent.session_manager._try_emit_event", lambda _event: None)
        monkeypatch.setattr("src.web.event_bus.event_bus.emit_event", capture)
        manager, registry = environment.manager, environment.registry
        try:
            created = [await manager.create_main_session() for _ in range(2)]
            assert all(result["success"] for result in created)
            sessions = [manager.sessions[result["session_id"]] for result in created]
            assert all(not session.invocation_active for session in sessions)
            registry.revoke_plugin("fixture")
            await deactivate_runtime_owner(registry, "fixture", manager)
            assert sorted(events, key=lambda event: event["session_id"]) == [
                {"type": "session_update", "action": "runtime_unavailable", "session_id": session_id}
                for session_id in sorted(session.session_id for session in sessions)
            ]
            for session in sessions:
                info = session_runtime_info(session, registry=registry)
                assert not info["available"] and "已停用" in info["unavailable_reason"]
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_termination_does_not_hide_native_runtime_capabilities_in_detail(environment):
    session = AgentSession(session_type="sub", parent_id="parent")
    session.compiled_graph = object()
    environment.manager.register_runtime_session(session)
    with TestClient(environment.app) as client:
        endpoint = f"/api/sessions/{session.session_id}"
        before = client.get(endpoint).json()["runtime"]
        assert before["available"] and any(before["capabilities"].values())
        session.request_termination()
        assert client.get(endpoint).json()["runtime"] == before
        client.portal.call(environment.manager.shutdown)


def test_registered_adapter_probes_takes_over_and_interrupts_without_new_events(environment, monkeypatch):
    environment.models.update_provider("cli", {"cli_path": ""})
    monkeypatch.setenv("PATH", str(environment.binary.parent))
    model, = TestClient(environment.app).get("/api/models/all").json()["models"]
    assert model["runtime_available"] is True

    async def scenario():
        registry, manager, behavior = environment.registry, environment.manager, environment.behavior
        probe = await probe_configured_model("cli:m", runtime_registry=registry)
        assert probe == {"ok": True, "version": "fixture", "model": "m"}
        assert behavior.probes == [(
            {"cli": "fixture", "cli_path": str(environment.binary), "provider_id": "cli"}, "m",
        )]
        assert not behavior.instances
        created = await manager.create_main_session()
        assert created["success"]
        session = manager.get_session(created["session_id"])
        instance, = behavior.instances
        assert session.runtime_kind == "cli_fixture" and instance.startup.model_name == "m"
        behavior.hold = True
        running = asyncio.create_task(session.send_message("没有后续事件"))
        try:
            await asyncio.wait_for(instance.entered.wait(), timeout=1)
            await session.abort()
            assert instance.interrupted.is_set()
            assert await asyncio.wait_for(running, timeout=1) == "没有后续事件"
            takeover = session_runtime_info(session, registry=registry)["takeover"]
            assert takeover == {"command": f"{environment.binary} resume fixture-external",
                                "cwd": instance.startup.workspace_path}
        finally:
            if not running.done():
                running.cancel()
                await asyncio.gather(running, return_exceptions=True)
            await manager.shutdown()

    asyncio.run(scenario())
