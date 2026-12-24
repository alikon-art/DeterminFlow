"""会话文件是委托运行时身份的唯一来源，冷恢复从不重建原生历史。"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from src import config
from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.session_runtime.activation import recover_delegate_main
from src.session_runtime.errors import RuntimeUnavailableError
from src.web.api_routes import router
from src.web.checkpoint_branch_routes import router as branch_router
from src.web.ws_handlers import (
    _process_checkpoint_resume, _process_edit_message, _process_retry_turn, _process_session_message,
)
from tests.session_runtime_fixture import fixture_registry
from tests.test_session_catalog_hydration import database, indexed_sessions  # noqa: F401


pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def runtime_environment(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    binary = tmp_path / "fixture-cli"
    binary.touch()
    binary.chmod(0o700)
    provider = {"provider_type": "cli_agent", "cli": "fixture", "cli_path": str(binary), "models": ["model"]}
    providers = {"cli": provider}
    models = SimpleNamespace(
        get_provider=providers.get,
        get_all_models=lambda: [f"{key}:{model}" for key, value in providers.items() for model in value["models"]],
        get_native_models=lambda: [],
        get_default_model=lambda: None,
        get_default_params=lambda: {},
    )
    agent = AgentDefinition(
        agent_type="main", description="测试 Agent", prompt_template="main",
        model="cli:model", model_params={"reasoning_effort": "high"}, max_turns=3,
    )
    monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", True)
    monkeypatch.setattr(config, "CLI_AGENT_IDLE_UNLOAD_SECONDS", 0)
    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    monkeypatch.setenv("DETERMINFLOW_RUNTIME_ROLE", "controller")
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)
    monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _type: agent)

    return SimpleNamespace(root=tmp_path, sessions_dir=sessions_dir, binary=binary,
                           provider=provider, models=models, agent=agent)


def saved_session(env, session_id="legacy", **fields):
    record = [
        {"id": "msg_00001", "type": "user", "content": "前一轮问题"},
        {"id": "msg_00002", "type": "assistant", "content": "前一轮回复"},
    ]
    data = {
        "session_id": session_id, "session_type": "main", "agent_type": "main",
        "runtime_scope": "interactive", "status": "completed", "model_id": "cli:model",
        "runtime_kind": "cli_fixture", "external_session_id": "original-external",
        "workspace_path": str(env.root), "system_prompt": "DF 提示", "record": record,
        "created_at": "2026-11-27T00:00:00+00:00", "updated_at": "2026-11-28T00:00:00+00:00",
    }
    data.update(fields)
    (env.sessions_dir / f"{session_id}.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def new_manager(env, extension=None, *, register_fixture=True):
    from src.extension_host import ExtensionManager

    if extension is None:
        extension = ExtensionManager(env.root, enabled=[], discover_entry_points=False)
        if register_fixture:
            extension.session_runtime_registry = fixture_registry()
    manager = SessionManager()
    manager.inject_dependencies(
        workspace_manager=SimpleNamespace(create_workspace=lambda _sid: env.root),
        extension_manager=extension,
    )
    return manager


def api_client(manager):
    app = FastAPI()
    app.state.session_manager = manager
    app.state.extension_manager = manager._extension_manager
    app.include_router(router)
    app.include_router(branch_router, prefix="/api")
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.parametrize("kind", ["cli_claude", "cli_retired"])
async def test_persisted_identity_survives_round_trip_without_model_history(runtime_environment, kind):
    env = runtime_environment
    data = saved_session(env, runtime_kind=kind, context={"messages": [{"role": "user", "content": "旧模型历史"}]})
    if kind == "cli_retired":
        # 走以前没有 record 的 context 回退路径。
        del data["record"]
        path = env.sessions_dir / "legacy.json"
        path.write_text(json.dumps(data), encoding="utf-8")
    session = AgentSession.load("legacy")
    await session.async_save(force=True, strict=True)
    restored = AgentSession.load("legacy")
    assert restored.runtime_kind == session.runtime_kind == kind
    assert restored.record == session.record
    assert restored.lc_messages == session.lc_messages == []
    assert restored.context == session.context == {"messages": []}


@pytest.mark.parametrize(("broken", "reason"), [
    ("runtime_missing", "会话运行时未登记：cli_claude"),
    ("model_deleted", "已删除"),
    ("cli_changed", "已变更"),
    ("external_id_missing", "外部会话 ID"),
])
async def test_recovery_and_operations_reject_broken_attachment(runtime_environment, monkeypatch, broken, reason):
    env = runtime_environment
    fields = {}
    if broken == "runtime_missing":
        fields["runtime_kind"] = "cli_claude"
        env.provider.pop("cli")
    elif broken == "external_id_missing":
        fields["external_session_id"] = None
    original = saved_session(env, **fields)
    if broken == "model_deleted":
        env.provider["models"].clear()
    elif broken == "cli_changed":
        env.provider["cli"] = "another"
    monkeypatch.setattr(AgentSession, "setup_graph", lambda *_a, **_k: pytest.fail("为 CLI 会话编译了原生图"))
    async def record(event):
        events.append(event)
    events = []
    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", record)

    manager = new_manager(env, register_fixture=broken != "runtime_missing")
    # 模拟启动恢复，随后在另一管理器走真实从存储恢复入口。
    manager.load_sessions()
    assert not await recover_delegate_main(manager, manager.get_session("legacy"))
    await manager.shutdown()
    manager = new_manager(env, register_fixture=broken != "runtime_missing")
    try:
        assert not await manager.activate_main_session("legacy")
        session = manager.get_session("legacy")
        helper = AgentSession(session_id="helper", session_type="sub", parent_id="legacy")
        manager.register_runtime_session(helper)
        assert session.compiled_graph is None and session.model_id == original["model_id"]
        async with api_client(manager) as client:
            root = "/api/sessions/legacy"
            info = (await client.get(root)).json()["runtime"]
            assert not info["available"] and not info["attached"]
            assert reason in info["unavailable_reason"]
            assert info["unsupported_reasons"]["branching"] == info["unavailable_reason"]
            message = (await client.post(root + "/message", json={"message": "消息"})).json()
            assert message["code"] == "runtime_unavailable" and message["message"] == info["unavailable_reason"]
            assert (await client.post(root + "/compress")).json()["code"] == "runtime_unavailable"
            fork = await client.post(root + "/fork", json={"message_id": "msg_00001"})
            switch = await client.put(root + "/model", json={"model_id": "cli:model"})
            assert fork.json()["detail"]["code"] == switch.json()["detail"]["code"] == "runtime_unavailable"
        for result in (
            await manager.route_message("helper", "legacy", "转交"),
            await manager.edit_message_to_session("legacy", "msg_00001", "编辑"),
        ):
            assert result["code"] == "runtime_unavailable" and reason in result["message"]
        await _process_session_message(manager, "legacy", "发送")
        await _process_edit_message(manager, "legacy", "msg_00001", "编辑")
        await _process_retry_turn(manager, "legacy", "failed")
        await _process_checkpoint_resume(manager, "legacy")
        assert [event.get("code") for event in events] == [
            "runtime_unavailable", "rewind_not_allowed", "runtime_unavailable", "runtime_unavailable",
        ]
        with pytest.raises(RuntimeUnavailableError, match=reason):
            await asyncio.wait_for(session.enqueue("等待回复", wait_reply=True), timeout=1)
        assert session.inbox.empty() and session.record == original["record"]
    finally:
        await manager.shutdown()


async def test_native_history_capabilities_follow_saved_model_availability(runtime_environment):
    env = runtime_environment
    saved_session(env, runtime_kind="native", external_session_id=None)
    manager = new_manager(env)
    try:
        async with api_client(manager) as client:
            path = "/api/sessions/legacy"
            response = await client.get(path)
            assert response.status_code == 200
            detail = response.json()
            assert detail["type"] == "main" and detail["runtime_scope"] == "interactive"
            unavailable = detail["runtime"]
            assert unavailable["kind"] == "native" and unavailable["available"] is False
            reason = unavailable["unavailable_reason"]
            assert reason == "模型的会话运行时配置已变更，请恢复原配置"
            for feature in ("rewind", "branching"):
                assert unavailable["capabilities"][feature] is False
                assert unavailable["unsupported_reasons"][feature] == reason

            env.provider["provider_type"] = "openai"
            response = await client.get(path)
            assert response.status_code == 200
            available = response.json()["runtime"]
            assert available["available"] is True and available["unavailable_reason"] is None
            for feature in ("rewind", "branching"):
                assert available["capabilities"][feature] is True
                assert feature not in available["unsupported_reasons"]
    finally:
        await manager.shutdown()


async def test_detail_recovers_availability_before_routing_starts_consumer(runtime_environment, monkeypatch):
    env = runtime_environment
    env.binary.unlink()
    saved_session(env)
    manager = new_manager(env)
    manager.load_sessions()
    main = manager.get_session("legacy")
    source = AgentSession(session_id="helper", session_type="sub", parent_id="legacy")
    manager.register_runtime_session(source)
    ended = asyncio.Event()
    async def record(event):
        if event["type"] == "stream_end":
            ended.set()
    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", record)
    try:
        assert not await recover_delegate_main(manager, main)
        async with api_client(manager) as client:
            path = "/api/sessions/legacy"
            before = (await client.get(path)).json()["runtime"]
            assert not before["available"] and "本机未找到" in before["unavailable_reason"]
            new = (await client.post("/api/sessions/main/new", json={})).json()
            assert new["code"] == "runtime_unavailable" and new["message"] == before["unavailable_reason"]
            env.binary.touch()
            env.binary.chmod(0o700)
            after = (await client.get(path)).json()["runtime"]
            assert after["available"] and not after["attached"] and main.delegate_runtime is None
        assert (await manager.route_message("helper", "legacy", "接着聊"))["success"]
        await asyncio.wait_for(ended.wait(), timeout=1)
        assert main.delegate_runtime.startup.external_session_id == "original-external"
        assert "接着聊" in main.get_last_assistant_message()
        assert main.lc_messages == []
        result = await manager.send_message_to_session("legacy", "第二条")
        assert result["success"] and result["reply"] == "第二条"
    finally:
        await manager.shutdown()


async def test_availability_is_checked_again_before_adapter_call(runtime_environment, monkeypatch):
    env = runtime_environment
    manager = new_manager(env)
    events = []

    async def record(event):
        events.append(event)
        if event["type"] == "stream_start":
            env.binary.unlink()

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", record)
    try:
        async with api_client(manager) as client:
            created = (await client.post("/api/sessions/main/new", json={})).json()
            assert created["success"]
            sid = created["session_id"]
            message = (await client.post(f"/api/sessions/{sid}/message", json={"message": "开始"})).json()
            failure = (await client.post("/api/sessions/main/new", json={})).json()
            terminal = next(event for event in events if event["type"] == "stream_end")
            assert terminal["outcome"] == "failed"
            for result in (message, failure, terminal["error"]):
                assert result["code"] == "runtime_unavailable" and result["message"] == failure["message"]
            assert manager.get_session(sid).record == []
            assert manager.get_session(sid).external_session_id is None
    finally:
        await manager.shutdown()


async def test_retry_attaches_cold_main_with_saved_external_id(runtime_environment, monkeypatch):
    env = runtime_environment
    saved_session(env, failed_turn={
        "failure_id": "old-failure", "content": "可以安全重试", "retryable": True,
        "tool_started": False, "attempt_count": 1,
    })
    manager = new_manager(env)
    manager.load_sessions()
    session = manager.get_session("legacy")
    assert session.delegate_runtime is None
    events = []

    async def record(event):
        events.append(event)

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", record)
    try:
        await _process_retry_turn(manager, "legacy", "old-failure")
        assert session.delegate_runtime.startup.external_session_id == "original-external"
        assert session.get_last_assistant_message() == "可以安全重试" and session.failed_turn is None
        assert next(event for event in events if event["type"] == "stream_end")["outcome"] == "completed"
    finally:
        await manager.shutdown()


async def test_cold_delegate_sub_is_visible_but_never_enqueued(runtime_environment):
    env = runtime_environment
    saved_session(env, "cold-sub", session_type="sub", parent_id="parent")
    manager = new_manager(env)
    manager.register_main(AgentSession(session_id="parent", session_type="main"))
    try:
        # 路由入口首先遇到一个尚未载入内存的 Sub。
        routed = await asyncio.wait_for(manager.route_message("parent", "cold-sub", "转交"), timeout=1)
        assert routed["code"] == "runtime_unavailable"
        async with api_client(manager) as client:
            detail = (await client.get("/api/sessions/cold-sub")).json()
            assert not detail["has_graph"] and not detail["can_rehydrate"] and not detail["runtime"]["available"]
            sent = (await client.post("/api/sessions/cold-sub/message", json={"message": "继续"})).json()
            assert sent["code"] == "runtime_unavailable" and sent["message"] == routed["message"]
        sub = manager.get_session("cold-sub")
        assert sub.lc_messages == [] and sub.inbox.empty()
    finally:
        await manager.shutdown()


async def test_attachment_stays_owned_during_cold_cache_pressure(runtime_environment, monkeypatch):
    env = runtime_environment
    saved_session(env)
    saved_session(env, "cache-pressure")
    manager = new_manager(env)
    manager._cold_cache_max_entries = 1
    entered, release = asyncio.Event(), asyncio.Event()
    attachments = []

    async def prompt_context(*_args):
        attachments.append("挂接")
        entered.set()
        await release.wait()
        return ""

    manager.set_builders(SimpleNamespace(build=lambda *_a, **_k: "提示"), None)
    monkeypatch.setattr(manager, "_build_extension_prompt_context", prompt_context)
    first = manager.get_session("legacy")
    first_message = asyncio.create_task(first.enqueue("第一条", wait_reply=True))
    second_message = None
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert manager.get_session("cache-pressure") is not None
        second = manager.get_session("legacy")
        second_message = asyncio.create_task(second.enqueue("第二条", wait_reply=True))
        # 让另一次投递实际竞争锁，再结束第一条的异步装配。
        await asyncio.sleep(0)
        release.set()
        assert await asyncio.wait_for(asyncio.gather(first_message, second_message), timeout=1) == ["第一条", "第二条"]
        assert attachments == ["挂接"] and manager.get_session("legacy") is first is second
        assert [message["content"] for message in first.record if message["type"] == "user"] == [
            "前一轮问题", "第一条", "第二条",
        ]
    finally:
        release.set()
        await asyncio.gather(*(task for task in (first_message, second_message) if task), return_exceptions=True)
        if manager.sessions.get("legacy") is not first:
            await first.stop_consumer()
        await manager.shutdown()


async def test_checkpoint_resume_rejects_cold_and_attached_delegate(runtime_environment, monkeypatch):
    from unittest.mock import Mock

    env = runtime_environment
    saved_session(env)
    manager = new_manager(env)
    native_factory = Mock(side_effect=AssertionError("委托会话不能创建原生客户端"))
    native_graph = Mock(side_effect=AssertionError("委托会话不能构建原生图"))
    monkeypatch.setattr("src.core.llm_client.create_llm", native_factory)
    monkeypatch.setattr(AgentSession, "setup_graph", native_graph)
    events = []

    async def record(event):
        events.append(event)

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", record)
    try:
        async with api_client(manager) as client:
            path = "/api/sessions/legacy/resume-checkpoint"
            for attached, reason in ((False, "尚未挂接"), (True, "不支持原生检查点恢复")):
                if attached:
                    assert await manager.activate_main_session("legacy")
                response = await client.post(path)
                assert response.status_code == 409
                detail = response.json()["detail"]
                assert detail["code"] == "runtime_unavailable" and reason in detail["message"]
                await _process_checkpoint_resume(manager, "legacy")
                assert {key: events[-1][key] for key in detail} == detail
        native_factory.assert_not_called()
        native_graph.assert_not_called()
    finally:
        await manager.shutdown()


async def test_prompt_inspection_reads_persisted_append_snapshot(runtime_environment):
    from src.core.token_count import estimate_text_tokens

    env = runtime_environment
    saved_session(env)
    manager = new_manager(env)
    try:
        async with api_client(manager) as client:
            path = "/api/sessions/legacy/system-prompt"
            legacy = (await client.get(path)).json()
            assert legacy["system_prompt_available"] is False and legacy["system_prompt"] == ""
            assert "无法还原" in legacy["system_prompt_unavailable_reason"]
            assert await manager.activate_main_session("legacy")
            session = manager.get_session("legacy")
            actual = session.delegate_runtime.host.system_prompt()["text"]
            assert actual != session.system_prompt and actual
            await manager.shutdown()
        manager = new_manager(env)
        async with api_client(manager) as client:
            cold = (await client.get(path)).json()
            assert cold["system_prompt_available"] is True and cold["system_prompt"] == actual
            assert cold["token_estimate"]["system_prompt"] == estimate_text_tokens(actual, "cli:model")
            assert not cold["runtime"]["attached"]
    finally:
        await manager.shutdown()


async def test_cli_summaries_hydrate_from_index_and_match_scan_and_detail(
    monkeypatch, runtime_environment, indexed_sessions,
):
    from src.agent.session_catalog import SessionCatalog
    from src.session_index import sync
    from src.session_runtime.launch import prepare_launch_directory

    env = runtime_environment
    env.sessions_dir = indexed_sessions.sessions_dir
    creator = new_manager(env)
    result = await creator.create_main_session()
    assert result["success"]
    new_sid = result["session_id"]
    created = json.loads((env.sessions_dir / f"{new_sid}.json").read_text(encoding="utf-8"))
    assert not created["record"] and created["runtime_label"] == "Fixture CLI"
    await creator.shutdown()
    saved_session(env, "cold-sub", session_type="sub", runtime_label="Fixture CLI")
    prepare_launch_directory("cold-sub")
    saved_session(env, "missing-plugin", runtime_kind="cli_retired", runtime_label="已退役 CLI")
    prepare_launch_directory("missing-plugin")
    indexed_sessions.index_all()
    indexed = new_manager(env)
    scan = new_manager(env)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(SessionCatalog, "scan", lambda *_a: pytest.fail("会话列表未使用索引"))
            indexed.load_sessions(hot_runtime_scope="catalog")
        assert not indexed.sessions
        monkeypatch.setattr(sync, "index_enabled", lambda: False)
        scan.load_sessions(hot_runtime_scope="catalog")
        async with api_client(indexed) as client:
            cold_rows = {item["session_id"]: item for item in (await client.get("/api/sessions")).json()["sessions"]}
            for sid in ("cold-sub", new_sid, "missing-plugin"):
                cold = cold_rows[sid]
                expected = ("cli_retired", "已退役 CLI") if sid == "missing-plugin" else ("cli_fixture", "Fixture CLI")
                assert (cold["runtime_kind"], cold["runtime"]["label"]) == expected
                detail = (await client.get(f"/api/sessions/{sid}")).json()["runtime"]
                hot = next(item["runtime"] for item in indexed.get_session_summaries() if item["session_id"] == sid)
                from_scan = next(item["runtime"] for item in scan.get_session_summaries() if item["session_id"] == sid)
                assert hot == from_scan == cold["runtime"] == {**detail, "takeover": None}
            assert "冷载入" in cold_rows["cold-sub"]["runtime"]["unavailable_reason"]
            assert "未登记" in cold_rows["missing-plugin"]["runtime"]["unavailable_reason"]
            assert cold_rows[new_sid]["runtime"]["available"]
    finally:
        await indexed.shutdown()
        await scan.shutdown()
