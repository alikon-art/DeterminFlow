import asyncio
import json
from types import SimpleNamespace

import pytest

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.testclient import TestClient

from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.web import api_routes, ws_handlers


def test_new_main_keeps_an_implicit_model_unresolved(monkeypatch):
    async def scenario():
        definition = SimpleNamespace(
            model=None,
            model_params={},
            prompt_template="main",
            system_prompt_template="",
        )
        created_with = []
        fake_llm = object()
        monkeypatch.setattr(
            "src.agent.definition.get_agent_definition",
            lambda _agent_type: definition,
        )
        monkeypatch.setattr(
            "src.core.llm_client.create_startup_llm",
            lambda **options: created_with.append(options) or fake_llm,
        )
        monkeypatch.setattr(AgentSession, "setup_graph", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(AgentSession, "start_consumer", lambda *_args, **_kwargs: None)
        monkeypatch.setattr(
            "src.agent.session_manager._try_emit_event",
            lambda _event: None,
        )

        manager = SessionManager()
        manager.set_builders(
            SimpleNamespace(build=lambda *_args, **_kwargs: "system prompt"),
            SimpleNamespace(build=lambda *_args, **_kwargs: []),
        )
        result = await manager.create_main_session(agent_type="main")
        return manager.get_session(result["session_id"]), created_with

    session, created_with = asyncio.run(scenario())

    assert session.model_id is None
    assert created_with[0]["model_override"] is None


@pytest.fixture
def main_creation_api(monkeypatch):
    from src.core.provider_adapters import get_reasoning_control

    agent_params = {"reasoning_effort": "medium", "thinking_enabled": False, "thinking_budget": 4096}
    definition = SimpleNamespace(
        model="native:default", model_params=agent_params, prompt_template="main", system_prompt_template="",
    )
    agent_updates = []
    manager = SessionManager()
    manager.inject_dependencies(agent_config_manager=SimpleNamespace(
        update_agent=lambda *args: agent_updates.append(args) or True,
    ))
    control = get_reasoning_control("qwen")
    monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _agent_type: definition)
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: SimpleNamespace(
        get_all_models=lambda: ["native:default", "relay:qwen"],
        get_provider=lambda provider_id: {"provider_type": "qwen"} if provider_id == "relay" else None,
        get_model_capabilities=lambda _model_id: {
            "provider_type": "qwen", "reasoning_efforts": control["options"], "reasoning_control": control,
        },
    ))
    llm_options = []
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **options: llm_options.append(options))
    monkeypatch.setattr(AgentSession, "setup_graph", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(AgentSession, "start_consumer", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("src.agent.session_manager._try_emit_event", lambda _event: None)

    app = FastAPI()
    app.state.session_manager = manager
    app.include_router(api_routes.router)
    return TestClient(app), manager, definition, agent_updates, llm_options


def test_main_creation_applies_native_model_and_effort_only_to_the_session(main_creation_api):
    client, manager, definition, agent_updates, llm_options = main_creation_api

    result = client.post("/api/sessions/main/new", json={"model_id": "relay:qwen", "reasoning_effort": "high"}).json()

    assert result["success"], result
    session = manager.get_session(result["session_id"])
    assert session.model_id == "relay:qwen"
    assert session.model_params == {"reasoning_effort": "xhigh", "thinking_enabled": True, "thinking_budget": None}
    assert llm_options == [{"model_override": session.model_id, "streaming": True, "model_params": session.model_params}]
    assert definition.model == "native:default"
    assert definition.model_params == {"reasoning_effort": "medium", "thinking_enabled": False, "thinking_budget": 4096}
    assert agent_updates == []


@pytest.mark.parametrize(("body", "message"), [
    ({"model_id": "relay:missing"}, "模型未配置: relay:missing"),
    ({"model_id": "relay:qwen", "reasoning_effort": "ultra"}, "模型 relay:qwen 不支持推理强度 ultra"),
], ids=["unconfigured-model", "unsupported-effort"])
def test_main_creation_rejects_invalid_model_selection(main_creation_api, body, message):
    client, manager, _, _, llm_options = main_creation_api

    response = client.post("/api/sessions/main/new", json=body)

    assert response.status_code == 200
    assert response.json() == {"success": False, "session_id": "", "message": message}
    assert manager.sessions == {}
    assert llm_options == []


def test_delete_refuses_pre_stream_invocation():
    async def scenario():
        session = AgentSession(
            session_id="pre-stream-delete",
            session_type="sub",
            agent_type="test",
        )
        session.compiled_graph = object()
        entered_compression = asyncio.Event()
        never_finish = asyncio.Event()

        async def no_save():
            return None

        async def block_compression(*_args, **_kwargs):
            entered_compression.set()
            await never_finish.wait()

        session.async_save = no_save
        session._check_and_compress_messages = block_compression
        task = asyncio.create_task(session.send_message("still active"))
        await entered_compression.wait()
        manager = SessionManager()
        manager.sessions[session.session_id] = session
        result = await manager.delete_session(session.session_id)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return manager, session, result

    manager, session, result = asyncio.run(scenario())
    assert result["success"] is False
    assert session.session_id in manager.sessions
    assert "生成中" in result["message"]


def test_unbound_chat_has_empty_snapshot_and_rejects_legacy_writes(monkeypatch):
    from src.web.event_bus import EventBus

    bus = EventBus()
    monkeypatch.setattr(ws_handlers, "event_bus", bus)
    manager = SessionManager()
    session = AgentSession(session_id="existing", session_type="main")
    session.model_id = "example:explicit"
    manager.register_main(session)
    monkeypatch.setattr("src.compression.checker.get_compression_checker", lambda: SimpleNamespace(
        get_context_stats=lambda *, messages, model_override: {
            "message_count": len(messages), "model": model_override,
        },
    ))
    app = FastAPI()
    app.state.session_manager = manager
    app.include_router(api_routes.router)

    @app.websocket("/chat")
    async def chat_ws(ws: WebSocket):
        await ws_handlers.handle_chat_ws(ws, app.state)

    with TestClient(app) as client:
        with client.websocket_connect("/chat") as ws:
            snapshot = ws.receive_json()
            assert (snapshot["type"], snapshot["status"], snapshot["messages"]) == ("snapshot", "idle", [])
            for command in (
                {"type": "message", "content": "legacy"},
                {"type": "edit_message", "session_id": "existing", "message_id": "message-1", "content": "edit"},
                {"type": "retry_turn", "failure_id": "failure-1"},
            ):
                ws.send_json(command)
                error = ws.receive_json()
                assert (error["type"], error["code"], error["terminal"]) == ("error", "session_required", False)

        for path in ("/api/sessions/message", "/api/sessions//message"):
            response = client.post(path, json={"message": "legacy"})
            assert response.status_code == 400 and response.json()["detail"]["code"] == "session_required"
        assert client.get("/api/compression/stats").json() is None
        assert client.get("/api/compression/stats?session_id=existing").json() == {
            "message_count": 0, "model": "example:explicit",
        }
    assert session.record == []


def test_chat_ws_resync_returns_a_fresh_authoritative_snapshot(monkeypatch):
    class _FakeBus:
        def __init__(self):
            self.snapshots: list[dict] = []

        async def subscribe(self, _channel, _ws):
            return None

        async def subscribe_session(self, _session_id, _ws):
            return None

        async def unsubscribe(self, _channel, _ws):
            return None

        def enqueue_to_ws(self, _ws, event):
            self.snapshots.append(event)
            return True

        def get_session_revision(self, _session_id):
            return 7

        def get_active_stream(self, _session_id):
            return None

    class _FakeWebSocket:
        query_params = {"session_id": "session-1"}

        def __init__(self):
            self.receive_count = 0

        async def accept(self):
            return None

        async def receive_text(self):
            self.receive_count += 1
            if self.receive_count == 1:
                return json.dumps({"type": "resync", "session_id": "session-1"})
            raise WebSocketDisconnect()

        async def send_text(self, _message):
            return None

    class _Broadcaster:
        def subscribe(self):
            return asyncio.Queue()

        def unsubscribe(self, _queue):
            return None

    session = SimpleNamespace(
        session_id="session-1",
        record=[],
        status="running",
        token_usage={},
    )
    session_manager = SimpleNamespace(
        get_session=lambda session_id: session if session_id == "session-1" else None,
        get_main_session=lambda: session,
        notification_broadcaster=_Broadcaster(),
    )
    fake_bus = _FakeBus()
    monkeypatch.setattr(ws_handlers, "event_bus", fake_bus)

    asyncio.run(ws_handlers.handle_chat_ws(
        _FakeWebSocket(),
        SimpleNamespace(session_manager=session_manager),
    ))

    assert len(fake_bus.snapshots) == 2
    assert all(snapshot["type"] == "snapshot" for snapshot in fake_bus.snapshots)
    assert all(snapshot["messages"] == [] for snapshot in fake_bus.snapshots)
    assert fake_bus.snapshots[-1]["revision"] == 7


@pytest.mark.parametrize("family,effort,expected_effort", [
    ("deepseek", "low", "low"),
    ("qwen", "max", "xhigh"),
    ("qwen", None, None),
])
def test_first_main_model_selection_updates_existing_session_and_default(
    monkeypatch, family, effort, expected_effort,
):
    from src.core.provider_adapters import get_reasoning_control

    async def scenario():
        session = AgentSession(
            session_id="main-model-switch",
            session_type="main",
            agent_type="reviewer",
            model_params={"reasoning_effort": "high", "thinking_budget": 4096},
        )
        session.model_id = None
        session.tools = ["tool-a"]
        saved = False
        compiled_with = None

        async def fake_save():
            nonlocal saved
            saved = True

        def fake_setup_graph(*, llm, tools):
            nonlocal compiled_with
            compiled_with = (llm, tools)

        class FakeModelManager:
            @staticmethod
            def get_provider(provider_id):
                assert provider_id == "second"
                return {"provider_type": family}

            @staticmethod
            def get_all_models():
                return ["first:model-a", "second:model-b"]

            @staticmethod
            def get_model_capabilities(model_id):
                assert model_id == "second:model-b"
                control = get_reasoning_control(family)
                return {
                    "provider_type": family,
                    "reasoning_control": control,
                    "reasoning_efforts": control["options"],
                }

        class FakeAgentConfigManager:
            def __init__(self):
                self.updates = []

            @staticmethod
            def get_agent_config(agent_type):
                assert agent_type == "main"
                return {
                    "model": None,
                    "model_params": {"temperature": 0.2, "reasoning_effort": "high", "thinking_budget": 4096},
                }

            def update_agent(self, agent_type, updates):
                self.updates.append((agent_type, updates))
                return True

        session.async_save = fake_save
        session.setup_graph = fake_setup_graph
        manager = SessionManager()
        manager.sessions[session.session_id] = session
        agent_config_manager = FakeAgentConfigManager()
        manager.inject_dependencies(agent_config_manager=agent_config_manager)
        fake_llm = object()
        monkeypatch.setattr(
            "src.core.model_manager.get_model_manager",
            lambda: FakeModelManager(),
        )
        monkeypatch.setattr(
            "src.core.llm_client.create_startup_llm",
            lambda **_kwargs: fake_llm,
        )

        result = await manager.update_session_model(
            session.session_id,
            model_id="second:model-b",
            reasoning_effort=effort,
        )
        return session, result, saved, compiled_with, fake_llm, agent_config_manager

    session, result, saved, compiled_with, fake_llm, agent_config_manager = asyncio.run(scenario())

    assert result["success"] is True
    assert session.model_id == "second:model-b"
    if expected_effort is None:
        assert "reasoning_effort" not in session.model_params
    else:
        assert session.model_params["reasoning_effort"] == expected_effort
        assert session.model_params["thinking_enabled"] is True
    assert session.model_params["thinking_budget"] == (
        None if family == "qwen" and expected_effort is not None else 4096
    )
    assert saved is True
    assert compiled_with == (fake_llm, ["tool-a"])
    assert agent_config_manager.updates == [(
        "main",
        {
            "model": "second:model-b",
            "model_params": {"temperature": 0.2, **session.model_params},
        },
    )]


def test_session_round_trip_preserves_model_selection():
    session = AgentSession(
        session_id="model-round-trip",
        session_type="main",
        model_params={"reasoning_effort": "max", "thinking_enabled": True},
    )
    session.model_id = "openai:model-a"

    restored = AgentSession.from_dict(session.to_dict())

    assert restored.model_id == "openai:model-a"
    assert restored.model_params == {
        "reasoning_effort": "max",
        "thinking_enabled": True,
    }


def test_unsupported_family_effort_leaves_session_unchanged(monkeypatch):
    session = AgentSession(
        session_id="invalid-effort", session_type="main",
        model_params={"reasoning_effort": "high"},
    )
    session.model_id = "relay:old-model"
    manager = SessionManager()
    manager.sessions[session.session_id] = session
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: SimpleNamespace(
        get_all_models=lambda: ["relay:qwen"],
        get_provider=lambda _: {"provider_type": "qwen"},
        get_model_capabilities=lambda _: {
            "reasoning_efforts": ["low", "medium", "xhigh"],
            "reasoning_control": {"aliases": {"high": "xhigh"}},
        },
    ))
    result = asyncio.run(manager.update_session_model(
        session.session_id, model_id="relay:qwen", reasoning_effort="ultra",
    ))
    assert result["success"] is False
    assert session.model_id == "relay:old-model"
    assert session.model_params == {"reasoning_effort": "high"}
