"""UC 单元测试共用的管理器、门控模型和两种检查点配置。"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.session.prompt_builder import PromptBuilder
from src.session.tool_assembler import ToolAssembler
from tests.test_agent_tools_session_layer import (
    ScriptedModel,
    _configure_agents,
    _configure_models,
    _isolate_storage,
    _make_prompt_manager,
    _make_registry,
)
from tests.test_checkpoint_stop import eventually
from tests.test_session_checkpoint import no_op
from tests.test_session_follow_ups import runtime

__all__ = ["AIMessage", "Env", "eventually", "uc_env"]


def step_tool() -> StructuredTool:
    async def step() -> str:
        """执行一步。"""
        return "step done"

    return StructuredTool.from_function(coroutine=step, name="step", description="执行一步")


class Env:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp_path = tmp_path
        self.monkeypatch = monkeypatch
        self.models = _configure_models(monkeypatch)
        self.created: list[dict[str, Any]] = []
        self.model = ScriptedModel(responses=[AIMessage(content="完成")])
        self.managers: list[SessionManager] = []

        def create_llm(**kwargs):
            self.created.append(kwargs)
            return self.model

        monkeypatch.setattr("src.core.llm_client.create_llm", create_llm)
        monkeypatch.setattr("src.core.llm_client.create_startup_llm", create_llm)
        monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_op)

    def manager(self) -> SessionManager:
        manager = SessionManager()
        registry = _make_registry(manager, self.tmp_path)
        manager.set_builders(PromptBuilder(_make_prompt_manager(self.tmp_path)), ToolAssembler(manager, registry))
        self.managers.append(manager)
        return manager

    def restart(self) -> SessionManager:
        """换一个全新的管理器，并清掉旧进程的刷盘登记。"""
        for old in self.managers:
            for session in old.sessions.values():
                session_module._persistence_manager.unregister(session.session_id)
        manager = self.manager()
        manager.load_sessions()
        return manager

    def session(self, manager, session_id, *, model=None, tools=(), start=False, **fields) -> AgentSession:
        """注册一个图已就绪的会话。"""
        names = ("session_type", "parent_id", "agent_type", "task_description")
        fields.setdefault("session_type", "main")
        session = AgentSession(session_id=session_id, **{key: fields.pop(key) for key in names if key in fields})
        session.model_id = "glm:glm-5"
        for key, value in fields.items():
            setattr(session, key, value)
        session.setup_graph(model or self.model, list(tools))
        manager.register_runtime_session(session)
        if start:
            session.start_consumer()
        return session

    def gated(self, *responses) -> ScriptedModel:
        """最后一次调用卡住，前面的调用正常返回。"""
        gate, entered = asyncio.Event(), asyncio.Event()

        class Gated(ScriptedModel):
            async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
                last = self.position >= len(self.responses) - 1
                if last:
                    entered.set()
                    await gate.wait()
                async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
                    yield chunk

        model = Gated(responses=[*responses, AIMessage(content="完成")])
        object.__setattr__(model, "control", SimpleNamespace(gate=gate, entered=entered))
        return model

    async def close(self) -> None:
        for manager in self.managers:
            for task in list(manager._sub_tasks.values()):
                task.cancel()
            for session in list(manager.sessions.values()):
                await session.stop_follow_up_tasks()
                await session.stop_consumer()
                session_module._persistence_manager.unregister(session.session_id)


@asynccontextmanager
async def uc_env(monkeypatch, tmp_path, backend):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch)
    sessions_dir = tmp_path / "sessions"
    async with runtime(monkeypatch, sessions_dir, backend):
        monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", sessions_dir)
        monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)
        env = Env(tmp_path, monkeypatch)
        try:
            yield env
        finally:
            await env.close()
