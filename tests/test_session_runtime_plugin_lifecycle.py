"""使用实际 Extension 宿主验证委托运行时的启停、降级和关停顺序。"""
from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from src import config, web_server
from src.agent.session import AgentSession, _persistence_manager
from src.cli_agent.session_tokens import session_tokens
from src.extension_api import CoreRuntime
from src.extension_host import ExtensionManager
from src.extension_host.plugin_management import PluginManagement
from src.session_runtime.errors import RuntimeUnavailableError
from src.tools.registry import ToolRegistry
from tests.session_runtime_fixture import LocalAdapter, fixture_declaration
from tests._extension_host_support import _write_manifest
from tests.test_session_runtime_recovery import (  # noqa: F401
    anyio_backend, api_client, new_manager, runtime_environment, saved_session,
)

pytestmark = pytest.mark.anyio


class PluginAdapter(LocalAdapter):
    lifecycle = None

    def __init__(self, host, startup):
        super().__init__(host, startup)
        self.started = asyncio.Event()
        self.token = None
        self.token_file = None

    async def run_turn(self, content):
        if content != "阻塞轮次":
            return await super().run_turn(content)
        launch = self.host.bridge_launch()
        self.token_file = Path(launch["env"]["DETERMINFLOW_SESSION_TOKEN_FILE"])
        self.token = self.token_file.read_text(encoding="utf-8")
        self.host.report_connected(True)
        await self.host.remember_external_session_id("external-running")
        self.started.set()
        await asyncio.Event().wait()

    async def close(self):
        await super().close()
        if self.lifecycle is not None:
            self.lifecycle.append("runtime:close")


class RuntimePlugin:
    def register(self, registrar):
        registrar.add_session_runtime(fixture_declaration(adapter=PluginAdapter))

    async def start(self, _runtime):
        pass

    async def stop(self):
        if PluginAdapter.lifecycle is not None:
            PluginAdapter.lifecycle.append("plugin:stop")


def create_runtime_plugin():
    return RuntimePlugin()


def install_fixture(env):
    env.provider["cli"] = "fixture"
    config_path = env.root / "config" / "extensions.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({"enabled": ["fixture"]}), encoding="utf-8")
    _write_manifest(env.root / "extensions" / "dependency", "dependency")
    manifest_dir = env.root / "extensions" / "fixture"
    _write_manifest(manifest_dir, "fixture", ["dependency"])
    with (manifest_dir / "extension.toml").open("a", encoding="utf-8") as handle:
        handle.write(f'\nbackend = "{__name__}:create_runtime_plugin"\n')


def plugin_host(env):
    return ExtensionManager(env.root, discover_entry_points=False)


@pytest.fixture
def prior_dirty_session(runtime_environment, monkeypatch):
    # Reproduce a previous test's unsaved Session deterministically. The extra
    # registry belongs to this fixture and is restored without leaking the seed.
    monkeypatch.setattr(_persistence_manager, "_sessions", {})
    session = AgentSession(session_id="prior-test", session_type="main")
    session._save_dirty = True
    _persistence_manager.register(session)
    return session


@pytest.fixture
def isolated_web(runtime_environment, monkeypatch, prior_dirty_session):
    env = runtime_environment
    # Keep the singleton shared by cached imports and by periodic and shutdown flushes.
    monkeypatch.setattr(_persistence_manager, "_sessions", {})
    config_dir = env.root / "config"
    config_dir.mkdir()
    for name in ("SKILLS_CONFIG_FILE", "RULES_CONFIG_FILE", "AGENTS_CONFIG_FILE", "PRESET_PHRASES_FILE",
                 "PROMPTS_CONFIG_FILE"):
        source = getattr(config, name)
        target = config_dir / source.name
        shutil.copyfile(source, target)
        monkeypatch.setattr(config if name == "PROMPTS_CONFIG_FILE" else web_server, name, target)

    for name, relative in {
        "CONFIG_DIR": "config", "DATA_DIR": "data", "WORKFLOWS_DIR": "workflows", "RULES_DIR": "rules",
        "LOCAL_SKILLS_DIR": "skills", "MARKETPLACE_SKILLS_DIR": "marketplace",
    }.items():
        monkeypatch.setattr(web_server, name, env.root / relative)
    monkeypatch.setattr(config, "DATA_DIR", env.root / "data")
    monkeypatch.setattr(web_server, "WORKFLOW_EXECUTOR_MODE", "inline")
    monkeypatch.delenv("DETERMINFLOW_EXTENSIONS", raising=False)
    monkeypatch.delenv("DETERMINFLOW_DESKTOP", raising=False)
    from src.agent import definition
    monkeypatch.setattr(definition, "_agent_config_manager", None)
    from src.workflow.executor_pool import ExecutorLeaseGroup
    monkeypatch.setattr(ExecutorLeaseGroup, "for_inline", lambda *_a: SimpleNamespace(
        acquire=lambda _timeout: None, release=lambda: None,
    ))
    from src.workflow import manager as workflow
    monkeypatch.setattr(workflow, "DATA_DIR", web_server.DATA_DIR)
    monkeypatch.setattr(workflow, "WORKFLOWS_DIR", web_server.WORKFLOWS_DIR)
    async def empty_recovery(*_args, **_kwargs):
        return {}
    monkeypatch.setattr(workflow.WorkflowManager, "recover_workflow_tasks", empty_recovery)

    async def no_service(*_args, **_kwargs):
        pass
    for name in ("setup_logging", "ensure_dirs"):
        monkeypatch.setattr(web_server, name, lambda: None)
    for name in ("require_checkpoint_available", "close_checkpointer"):
        monkeypatch.setattr(web_server, name, no_service)
    monkeypatch.setattr(web_server, "MCPClient", lambda: SimpleNamespace(
        connect_all=no_service, close=no_service, get_tools=lambda: [], connections={},
    ))
    from src.token_calibration import service as token_calibration
    monkeypatch.setattr(token_calibration, "start_token_calibration", no_service)
    monkeypatch.setattr(token_calibration, "stop_token_calibration", no_service)
    from src.agent.config_manager import AgentConfigManager
    monkeypatch.setattr(AgentConfigManager, "start_file_watcher", lambda *_a, **_k: None)
    from src.cron.scheduler import CronScheduler
    from src.storage_retention.service import StorageRetentionService
    from src.roundtable.runner import RoundtableManager
    for cls in (CronScheduler, StorageRetentionService):
        monkeypatch.setattr(cls, "start", no_service)
        monkeypatch.setattr(cls, "stop", no_service)
    monkeypatch.setattr(RoundtableManager, "load_sessions", lambda _self: None)

    from src.core.llm_client import DeferredChatModel

    def startup_llm(*, model_override=None, **options):
        assert model_override != "cli:model", "CLI 模型传入原生客户端"
        return DeferredChatModel({"model_override": model_override, **options})
    monkeypatch.setattr(web_server, "create_startup_llm", startup_llm)
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", startup_llm)
    original_setup = AgentSession.setup_graph

    def setup_native_graph(session, *args, **kwargs):
        assert session.runtime_kind == "native", "委托会话编译了原生图"
        return original_setup(session, *args, **kwargs)
    monkeypatch.setattr(AgentSession, "setup_graph", setup_native_graph)
    return env


@pytest.mark.parametrize("use_cli", [False, True], ids=["native", "cli"])
async def test_empty_startup_has_no_session_and_can_configure_main_agent(isolated_web, use_cli):
    env = isolated_web
    if use_cli:
        install_fixture(env)
    else:
        env.agent.model = None
    app = FastAPI()
    app.state.extension_manager = plugin_host(env)
    from src.web.api_routes import router
    app.include_router(router)

    async with web_server.lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/api/sessions")).json() == {
                "sessions": [], "active_sub_count": 0, "main_session_id": None,
            }
            status = (await client.get("/api/system/status")).json()
            assert status["main_session"] is None and status["main_sessions"] == []
            model = "cli:model" if use_cli else "native:configured"
            response = await client.put("/api/agent-definitions/main", json={"model": model})
            assert response.status_code == 200 and response.json()["success"]
            assert app.state.agent_config_manager.get_agent_config("main")["model"] == model
            assert app.state.session_manager.get_session_summaries() == []
    assert list(env.sessions_dir.glob("*.json")) == []


async def test_process_startup_hands_the_configured_timeout_to_each_supervisor(isolated_web, monkeypatch):
    from src.workflow import executor_pool

    seen = []

    class SupervisorReached(RuntimeError):
        pass

    class RecordingSupervisor:
        def __init__(self, *, startup_timeout, **_options):
            seen.append(startup_timeout)

        async def start(self):
            raise SupervisorReached

        async def stop(self):
            pass

    monkeypatch.setattr(web_server, "WORKFLOW_EXECUTOR_MODE", "process")
    monkeypatch.setattr(web_server, "WORKFLOW_EXECUTOR_STARTUP_TIMEOUT_SECONDS", 437)
    monkeypatch.setattr(executor_pool, "WorkflowExecutorSupervisor", RecordingSupervisor)
    monkeypatch.setitem(
        executor_pool.WorkflowExecutorPool.__init__.__kwdefaults__, "data_dir", isolated_web.root / "data",
    )
    app = SimpleNamespace(state=SimpleNamespace(extension_manager=plugin_host(isolated_web)))

    with pytest.raises(SupervisorReached):
        async with web_server.lifespan(app):
            pass
    assert seen == [437]


async def test_plugin_target_state_applies_only_on_restart_and_recovers_external_id(isolated_web, monkeypatch):
    env = isolated_web
    install_fixture(env)
    lifecycle = []
    monkeypatch.setattr(PluginAdapter, "lifecycle", lifecycle)
    enabled_host = plugin_host(env)
    async with web_server.lifespan(SimpleNamespace(state=SimpleNamespace(extension_manager=enabled_host))):
        # 从宿主读取实际启动的会话管理器。
        manager = enabled_host._runtime.session_manager
        created = await manager.create_main_session()
        assert created["success"], created
        original = manager.get_session(created["session_id"])
        assert original.runtime_kind == "cli_fixture" and original.model_id == "cli:model"
        assert await original.send_message("上一轮") == "上一轮"
        sid = original.session_id
        management = PluginManagement(enabled_host)
        management.set_enabled("fixture", False)
        assert management.restart_required() and enabled_host.is_running("fixture")
        assert await original.send_message("重启前继续可用") == "重启前继续可用"
    assert lifecycle == ["runtime:close", "plugin:stop"]

    saved_session(env, "deletable", runtime_kind="cli_fixture")
    disabled_host = plugin_host(env)
    async with web_server.lifespan(SimpleNamespace(state=SimpleNamespace(extension_manager=disabled_host))):
        manager = disabled_host._runtime.session_manager
        assert {item["session_id"] for item in manager.get_session_summaries()} == {sid, "deletable"}
        original = manager.get_session(sid)
        assert original.model_id == "cli:model" and original.compiled_graph is None
        unavailable = await manager.send_message_to_session(sid, "没有插件")
        assert unavailable["code"] == "runtime_unavailable" and "未登记" in unavailable["message"]
        assert (await manager.delete_session("deletable"))["success"]
        management = PluginManagement(disabled_host)
        management.set_enabled("fixture", True)
        assert management.restart_required() and not disabled_host.is_running("fixture")
        assert (await manager.send_message_to_session(sid, "重启前仍只读"))["code"] == "runtime_unavailable"

    restored_host = plugin_host(env)
    async with web_server.lifespan(SimpleNamespace(state=SimpleNamespace(extension_manager=restored_host))):
        manager = restored_host._runtime.session_manager
        restored = manager.get_session(sid)
        assert restored.delegate_runtime.startup.external_session_id == "external-new"
        assert restored.lc_messages == []
        assert await restored.send_message("重启后继续") == "重启后继续"


async def test_lifespan_keeps_legacy_claude_read_only_without_cli_plugin(isolated_web):
    env = isolated_web
    env.provider.pop("cli")
    original = saved_session(env, runtime_kind="cli_claude")
    host = plugin_host(env)
    async with web_server.lifespan(SimpleNamespace(state=SimpleNamespace(extension_manager=host))):
        manager = host._runtime.session_manager
        assert [item["session_id"] for item in manager.get_session_summaries()] == ["legacy"]
        async with api_client(manager) as client:
            listed = (await client.get("/api/runtimes")).json()["runtimes"]
            assert [entry["kind"] for entry in listed] == ["native"]
            detail = (await client.get("/api/sessions/legacy")).json()
            assert detail["model_id"] == original["model_id"] and not detail["has_graph"]
            assert detail["messages"] == original["record"]
            runtime = detail["runtime"]
            assert runtime["kind"] == "cli_claude" and runtime["external_session_id"] == "original-external"
            assert not runtime["available"] and not runtime["attached"]
            reason = "会话运行时未登记：cli_claude"
            assert runtime["unavailable_reason"] == reason
            reply = (await client.post("/api/sessions/legacy/message", json={"message": "继续"})).json()
            assert reply["code"] == "runtime_unavailable" and reply["message"] == reason
            assert manager.get_session("legacy").lc_messages == []


async def test_shutdown_cancels_direct_turn_and_settles_queued_reply(runtime_environment):
    env = runtime_environment
    install_fixture(env)
    host = plugin_host(env)
    manager = new_manager(env, host)
    runtime = CoreRuntime(FastAPI(), manager, object(), ToolRegistry(str(env.root / "tool_groups.json")), None)
    await host.start(runtime)
    try:
        created = await manager.create_main_session()
        assert created["success"], created
        session = manager.get_session(created["session_id"])
        adapter = session.delegate_runtime
        direct = asyncio.create_task(session.send_message("阻塞轮次"))
        await asyncio.wait_for(adapter.started.wait(), timeout=1)
        queued = asyncio.create_task(session.enqueue("等待回复", wait_reply=True))
        await asyncio.sleep(0)
        # 直接调用持有进程锁，单纯取消消费者不能让 shutdown 继续。
        shutdown = asyncio.create_task(manager.shutdown())
        try:
            done, _ = await asyncio.wait({shutdown}, timeout=1)
            assert shutdown in done, "直接调用仍持有进程锁，关停未完成"
            await shutdown
            for task in (direct, queued):
                with pytest.raises(RuntimeUnavailableError, match="正在关闭"):
                    await asyncio.wait_for(task, timeout=1)
            assert session_tokens.resolve(adapter.token) is None and not adapter.token_file.exists()
            assert not session.invocation_active and not manager.sessions
        finally:
            for task in (direct, queued):
                if not task.done():
                    task.cancel()
            await asyncio.gather(direct, queued, return_exceptions=True)
            if not shutdown.done() and session._consumer_task is not None:
                session._consumer_task.cancel()
            await asyncio.wait_for(shutdown, timeout=2)
    finally:
        if manager.sessions:
            await manager.shutdown()
        await host.stop()


async def test_shutdown_status_recovers_through_lifespan_without_cli(isolated_web):
    env = isolated_web
    manager = new_manager(env)
    created = await manager.create_main_session()
    assert created["success"]
    sid = created["session_id"]
    original = manager.get_session(sid)
    assert await original.send_message("上一轮") == "上一轮"
    external_id = original.external_session_id
    await manager.shutdown()
    assert AgentSession.load(sid).status == "error"
    env.binary.unlink()

    install_fixture(env)
    host = plugin_host(env)
    async with web_server.lifespan(SimpleNamespace(state=SimpleNamespace(extension_manager=host))):
        recovered = host._runtime.session_manager
        async with api_client(recovered) as client:
            path = f"/api/sessions/{sid}"
            missing = (await client.get(path)).json()
            assert missing["status"] == "running" and not missing["runtime"]["available"]
            assert recovered._session_catalog.get(sid).status == "running"
            env.binary.touch(mode=0o700)
            detail = (await client.get(path)).json()
            assert detail["status"] == "running" and detail["runtime"]["available"]
            reply = (await client.post(path + "/message", json={"message": "重启后继续"})).json()
            assert reply["success"] and reply["reply"] == "重启后继续"
            assert recovered.get_session(sid).delegate_runtime.startup.external_session_id == external_id


async def test_native_model_conflict_is_read_only_on_restore_and_startup(isolated_web, monkeypatch):
    env = isolated_web
    original = saved_session(
        env, runtime_kind="native", model_id="legacy:bad", external_session_id=None,
    )
    # 模型列表只能看到正常模型，存档中的冲突选择依然在原 Provider 配置里。
    providers = {
        "legacy": {
            "provider_type": "openai", "models": ["bad", "ok"],
            "models_config": {"bad": {"provider_type": "cli_agent"}},
        },
    }
    env.models.get_provider = providers.get
    env.models.get_native_models = lambda: ["legacy:ok"]
    env.models.get_default_model = lambda: "legacy:ok"
    env.agent.model = "legacy:ok"
    original_setup = AgentSession.setup_graph

    def setup_only_unrelated(session, *args, **kwargs):
        assert session.session_id != original["session_id"], "冲突会话不应构建原生图"
        return original_setup(session, *args, **kwargs)

    monkeypatch.setattr(AgentSession, "setup_graph", setup_only_unrelated)
    manager = new_manager(env)
    try:
        assert not await manager.activate_main_session("legacy")
    finally:
        await manager.shutdown()

    # 冲突的旧主会话保留模型与历史。
    hosts = plugin_host(env)
    async with web_server.lifespan(SimpleNamespace(state=SimpleNamespace(extension_manager=hosts))):
        manager = hosts._runtime.session_manager
        async with api_client(manager) as client:
            path = "/api/sessions/legacy"
            detail = (await client.get(path)).json()
            assert detail["model_id"] == "legacy:bad" and not detail["has_graph"]
            assert detail["messages"] == original["record"]
            assert not detail["runtime"]["available"] and "配置冲突" in detail["runtime"]["unavailable_reason"]
            reply = (await client.post(path + "/message", json={"message": "继续"})).json()
            assert reply["code"] == "runtime_unavailable"


async def test_lifespan_keeps_delegate_history_when_adapter_construction_fails(isolated_web, monkeypatch):
    env = isolated_web
    saved_session(env)

    construction_attempts = []

    def fail_construction(_self, _host, startup):
        construction_attempts.append(startup.session_id)
        raise RuntimeError("内部构造错误")

    monkeypatch.setattr(PluginAdapter, "__init__", fail_construction)
    install_fixture(env)
    host = plugin_host(env)
    async with web_server.lifespan(SimpleNamespace(state=SimpleNamespace(extension_manager=host))):
        session = host._runtime.session_manager.get_session("legacy")
        assert "legacy" in construction_attempts
        assert session.delegate_runtime is None and session.external_session_id == "original-external"
        assert not (env.root / "cli-sessions" / "legacy").exists()


async def test_runtime_failure_fails_active_and_queued_messages_and_revokes_bridge(
    runtime_environment, monkeypatch,
):
    env = runtime_environment
    install_fixture(env)
    host = plugin_host(env)
    manager = new_manager(env, host)
    app = FastAPI()
    app.state.session_manager = manager
    from src.cli_agent.bridge_routes import router as bridge
    app.include_router(bridge)
    runtime = CoreRuntime(app, manager, object(), ToolRegistry(str(env.root / "tool_groups.json")), None)
    await host.start(runtime)
    active_events, queued_events = [], []
    async def on_active(event):
        active_events.append(event)
    async def on_queued(event):
        queued_events.append(event)
    created = await manager.create_main_session()
    assert created["success"]
    session = manager.get_session(created["session_id"])
    adapter = session.delegate_runtime
    try:
        active = asyncio.create_task(session.enqueue("阻塞轮次", wait_reply=True, event_callback=on_active))
        await asyncio.wait_for(adapter.started.wait(), timeout=1)
        queued_put = asyncio.Event()
        original_put = session.inbox.put
        async def put(message):
            await original_put(message)
            queued_put.set()
        monkeypatch.setattr(session.inbox, "put", put)
        queued = asyncio.create_task(session.enqueue("已排队", wait_reply=True, event_callback=on_queued))
        await asyncio.wait_for(queued_put.wait(), timeout=1)
        token = adapter.token
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 1234)), base_url="http://test",
        ) as client:
            headers = {"Authorization": f"Bearer {token}"}
            before = await client.get("/api/cli-bridge/tools", headers=headers)
            assert before.status_code == 200 and session_tokens.resolve(token) == session.session_id
            await asyncio.wait_for(
                host._degrade_runtime_extension("fixture", RuntimeError("私有子进程错误"), runtime),
                timeout=1,
            )
            assert host.get_state("fixture")["status"] == "degraded"
            assert session.delegate_runtime is None and not session.delegate_connected
            for task in (active, queued):
                with pytest.raises(RuntimeUnavailableError, match="已停用"):
                    await asyncio.wait_for(task, timeout=1)
            assert session.last_error["code"] == "runtime_unavailable" and "私有子进程错误" not in session.last_error["message"]
            for events in (active_events, queued_events):
                terminal = [event for event in events if event["type"] == "stream_end"]
                assert len(terminal) == 1
                assert terminal[0]["outcome"] == "failed" and terminal[0]["error"]["code"] == "runtime_unavailable"
            assert session.inbox.empty()
            assert session_tokens.resolve(token) is None and not adapter.token_file.exists()
            rejected = await client.post("/api/cli-bridge/call", headers=headers, json={"name": "echo"})
            assert rejected.status_code == 401
            result = await manager.send_message_to_session(session.session_id, "新轮次")
            assert result["code"] == "runtime_unavailable"
    finally:
        await manager.shutdown()
        await host.stop()
