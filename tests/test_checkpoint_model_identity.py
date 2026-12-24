"""重启后恢复检查点时，按实际调用的模型判断身份是否改变。"""
from __future__ import annotations

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage

from src.agent.session_checkpoint import CheckpointNotResumable
from src.agent.session_manager import SessionManager
from src.core.llm_client import DeferredChatModel, _resolve_model_override
from src.core.model_call_metering import attach_resolved_model_id
from tests.test_agent_tools_session_layer import (
    StubModelManager,
    _configure_agents,
    _isolate_storage,
)
from tests.test_session_checkpoint import (  # noqa: F401 - autouse fixture
    build_session,
    install_saver,
    native_saver,
    no_op,
    unregister_checkpoint_test_sessions,
)
from tests.test_tool_input_recovery import ScriptedModel

DEFAULT, OTHER = "fake:default-model", "fake:other-model"


class BrokenModel(ScriptedModel):
    def _next(self, kwargs):
        raise ValueError("backend stopped in the middle of the turn")


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    sessions_dir = _isolate_storage(tmp_path, monkeypatch)
    # 出厂配置同样把没选的推理强度写成 null；切换模型时这个键会被去掉。
    _configure_agents(tmp_path, monkeypatch, {"main": {
        "description": "main agent", "prompt_template": "main", "tools": ["*"],
        "model_params": {"reasoning_effort": None, "temperature": 0.7},
    }})
    models = StubModelManager({"fake": {
        "provider_type": "openai", "models": ["default-model", "other-model"],
    }}, default_model=DEFAULT)
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)
    monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))
    monkeypatch.setattr("src.core.model_step_retry.should_enable_model_step_retry", lambda *_a, **_k: False)
    monkeypatch.setattr("src.agent.session.AgentSession._check_and_compress_messages", no_op)

    def create_startup_llm(model_override=None, **_kwargs):
        llm = (ScriptedModel if models.healthy else BrokenModel)(responses=[AIMessage(content="finished")])
        attach_resolved_model_id(llm, _resolve_model_override(model_override, models))
        return llm

    monkeypatch.setattr("src.core.llm_client.create_startup_llm", create_startup_llm)
    models.healthy = False
    models.sessions_dir = sessions_dir
    return models


async def interrupted_session(models, model_id=None) -> str:
    manager = SessionManager()
    created = await manager.create_main_session(model_id=model_id)
    session = manager.sessions[created["session_id"]]
    with pytest.raises(ValueError):
        await session.send_message("question")
    assert session.model_id == model_id  # 未明确选择时仍然是“跟随默认”
    await session.stop_consumer()
    await session.async_save(force=True, strict=True)
    models.healthy = True
    return session.session_id


async def restarted(session_id):
    manager = SessionManager()
    assert await manager.activate_main_session(session_id)
    return manager, manager.sessions[session_id]


def scenario(monkeypatch, tmp_path, body):
    async def run():
        async with native_saver("sqlite", tmp_path) as saver:
            install_saver(monkeypatch, saver)
            await body()
    asyncio.run(run())


@pytest.mark.parametrize("model_id", [None, OTHER])
def test_unchanged_model_resumes_after_restart(monkeypatch, tmp_path, runtime, model_id):
    async def body():
        sid = await interrupted_session(runtime, model_id)
        _, session = await restarted(sid)
        assert await session.resume_checkpoint() == "finished"
        await session.stop_consumer()
    scenario(monkeypatch, tmp_path, body)


@pytest.mark.parametrize("change", ["default", "removed", "selected"])
def test_changed_model_is_refused_until_it_is_selected_again(monkeypatch, tmp_path, runtime, change):
    async def body():
        sid = await interrupted_session(runtime)
        if change != "selected":
            runtime._default_model = OTHER
        if change == "removed":
            runtime._providers["fake"]["models"].remove("default-model")
        manager, session = await restarted(sid)
        if change == "selected":
            result = await manager.update_session_model(sid, model_id=OTHER, reasoning_effort=None)
            assert result["success"], result
        with pytest.raises(CheckpointNotResumable, match="身份已改变"):
            await session.resume_checkpoint()
        if change != "removed":
            session.model_params["temperature"] = 0.1
            result = await manager.update_session_model(sid, model_id=DEFAULT, reasoning_effort=None)
            assert result["success"], result
            with pytest.raises(CheckpointNotResumable, match="身份已改变"):
                await session.resume_checkpoint()
            session.model_params["temperature"] = 0.7
            assert await session.resume_checkpoint() == "finished"
        await session.stop_consumer()
    scenario(monkeypatch, tmp_path, body)


def test_old_reference_without_a_model_stays_resumable(monkeypatch, tmp_path, runtime):
    async def body():
        sid = await interrupted_session(runtime)
        path = runtime.sessions_dir / f"{sid}.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["session_checkpoint"]["model_id"] = None
        path.write_text(json.dumps(saved), encoding="utf-8")
        _, session = await restarted(sid)
        assert await session.resume_checkpoint() == "finished"
        await session.stop_consumer()
    scenario(monkeypatch, tmp_path, body)


def test_usage_names_the_default_model_without_selecting_it(monkeypatch, tmp_path, runtime):
    async def body():
        runtime.healthy = True
        manager = SessionManager()
        created = await manager.create_main_session()
        session = manager.sessions[created["session_id"]]
        assert await session.send_message("question") == "finished"
        call, = session.get_token_usage_calls()
        assert (call["provider"], call["model"], call["model_id"]) == ("fake", "default-model", DEFAULT)
        assert session.model_id is None
        await session.stop_consumer()
    scenario(monkeypatch, tmp_path, body)


def test_effective_model_of_other_clients(monkeypatch, tmp_path, runtime):
    session = build_session(monkeypatch, tmp_path)
    assert session.effective_model_id is None  # 没有身份的客户端不猜
    session.setup_graph(DeferredChatModel({"model_override": None}), [])
    assert session.effective_model_id == DEFAULT
    session.model_id = OTHER
    assert session.effective_model_id == OTHER
