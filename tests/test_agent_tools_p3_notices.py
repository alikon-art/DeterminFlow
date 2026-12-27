"""一轮异常结束只通知父会话或发起方一次，已经回报过或被工具停止的不再发。"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError
from openai import BadRequestError, ContentFilterFinishReasonError

from src import config
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.extension_api import CliRuntimeError
from src.session_runtime.availability import check_delegate_delivery
from src.session_runtime.errors import RuntimeUnavailableError
from src.session_runtime.host import SessionHost
from src.session.prompt_builder import PromptBuilder
from src.tools.communication_tools import create_complete_task_tool
from tests._agent_tools_sub_layer_support import (
    StubModelManager,
    _configure_agents,
    _isolate_storage,
    _make_prompt_manager,
)
from tests.test_agent_tools_session_layer import ScriptedModel as GatedModel


class _FailedGraph:
    def __init__(self, error: BaseException):
        self._error = error

    async def astream_events(self, *_args, **_kwargs):
        yield {"event": "on_chat_model_start", "name": "model", "data": {}}
        raise self._error


class _Runtime:
    def __init__(self, handler):
        self._handler = handler

    async def run_turn(self, content: str) -> str:
        return await self._handler(content)

    async def interrupt(self) -> None:
        return None

    async def close(self) -> None:
        return None


def _install_prompt_builder(manager: SessionManager, tmp_path) -> None:
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), None)


def _capture(manager: SessionManager):
    routed: list[dict[str, str]] = []

    async def route(from_session_id: str, to_session_id: str, content: str, *, kind: str = "message", delivery: str = "auto"):
        del delivery
        routed.append({"from": from_session_id, "to": to_session_id, "content": content, "kind": kind})
        return {"success": True, "message": "ok"}

    manager.route_message = route
    return routed


def _sub(manager: SessionManager, parent: AgentSession, session_id: str = "sub-1") -> AgentSession:
    session = AgentSession(
        session_id=session_id, session_type="sub", parent_id=parent.session_id, agent_type="subagent",
    )
    manager.register_runtime_session(session)
    return session


def _content_error() -> BadRequestError:
    return BadRequestError(
        "Content Exists Risk",
        response=SimpleNamespace(status_code=400, headers={}, request=None),
        body=None,
    )


def test_first_turn_failure_keeps_timeline_event_and_parent_message(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch, {
        "subagent": {"description": "sub", "prompt_template": "subagent", "tools": ["*"], "model_params": {}},
    })
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: StubModelManager({"glm": {"name": "GLM", "provider_type": "glm", "models": ["glm-5"]}}),
    )
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kwargs: GatedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self: None)

    async def fail_send(self, *_args, **_kwargs):
        raise RuntimeError("模型不可用")

    monkeypatch.setattr(AgentSession, "send_message", fail_send)
    chats: list[dict] = []

    async def emit_chat(event):
        chats.append(event)

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", emit_chat)
    manager = SessionManager()
    _install_prompt_builder(manager, tmp_path)
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-1", session_type="main")
    parent.model_id = "glm:glm-5"
    manager.register_runtime_session(parent)
    notifications = manager.notification_broadcaster.subscribe()

    async def scenario():
        try:
            created = await manager.create_sub_session("首轮会失败", parent_id=parent.session_id)
            assert created["success"] is True
            await manager._sub_tasks[created["session_id"]]
            session = manager.sessions[created["session_id"]]
            assert session.status == "error"
            assert len(chats) == 1
            assert chats[0]["type"] == "notification"
            assert chats[0]["session_id"] == parent.session_id
            event = chats[0]["data"]
            assert event["type"] == "error"
            assert event["from"] == session.session_id
            assert event["parent_session_id"] == parent.session_id
            assert event["status"] == "error"
            assert event["content"] == f"子会话 {session.session_id} 运行出错: 模型不可用"
            assert notifications.get_nowait() == event
            assert notifications.empty()
            assert len(routed) == 1
            assert routed[0]["from"] == session.session_id
            assert routed[0]["to"] == parent.session_id
            assert routed[0]["kind"] == "failure"
            assert routed[0]["content"] == "本轮失败：模型不可用。会话已保留，可用 send_message 续接或另派"
            assert "[子Agent" not in routed[0]["content"]
        finally:
            manager.notification_broadcaster.unsubscribe(notifications)
            await manager.shutdown()

    asyncio.run(scenario())


def test_cli_sub_session_failure_says_reassign_and_hides_vendor_text(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch, {
        "subagent": {"description": "sub", "prompt_template": "subagent", "tools": ["*"], "model_params": {}},
    })
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: StubModelManager({"glm": {"name": "GLM", "provider_type": "glm", "models": ["glm-5"]}}),
    )
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kwargs: GatedModel(responses=[AIMessage(content="ok")]))
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self: None)

    async def fail_send(self, *_args, **_kwargs):
        self.runtime_kind = "cli_fixture"
        raise CliRuntimeError("内部厂商错误正文")

    monkeypatch.setattr(AgentSession, "send_message", fail_send)
    manager = SessionManager()
    _install_prompt_builder(manager, tmp_path)
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-cli", session_type="main")
    parent.model_id = "glm:glm-5"
    manager.register_runtime_session(parent)

    async def scenario():
        try:
            created = await manager.create_sub_session("CLI 会失败", parent_id=parent.session_id)
            await manager._sub_tasks[created["session_id"]]
            assert manager.sessions[created["session_id"]].status == "error"
            assert len(routed) == 1
            assert routed[0]["kind"] == "failure"
            assert "会话运行失败，请稍后再试" in routed[0]["content"]
            assert routed[0]["content"].endswith("可另派")
            assert "会话已保留" not in routed[0]["content"]
            assert "内部厂商错误正文" not in routed[0]["content"]
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_ui_abort_notifies_stopped_and_tool_stop_does_not(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-stop", session_type="main")
    manager.register_runtime_session(parent)

    async def one_turn(session_id: str, *, tool_stop: bool):
        gate = asyncio.Event()
        entered = asyncio.Event()
        session = _sub(manager, parent, session_id)
        session.setup_graph(
            llm=GatedModel(responses=[AIMessage(content="不应转交")], gate=gate, entered=entered),
            tools=[],
        )
        task = asyncio.create_task(session.send_message("执行"))
        await asyncio.wait_for(entered.wait(), timeout=5)
        if tool_stop:
            session.clear_pending_inbox()
        await session.abort()
        gate.set()
        await asyncio.wait_for(task, timeout=5)

    async def scenario():
        try:
            await one_turn("sub-ui", tool_stop=False)
            assert len(routed) == 1
            assert routed[0]["kind"] == "stopped"
            assert routed[0]["content"] == "本轮被用户中止。会话已保留，可用 send_message 续接或另派"
            routed.clear()
            await one_turn("sub-tool", tool_stop=True)
            assert routed == []
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_empty_output_notifies_once_and_prior_report_suppresses_it(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    monkeypatch.setattr("src.core.graph_builder.require_routable_model_output", lambda _response: None)
    manager = SessionManager()
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-empty", session_type="main")
    manager.register_runtime_session(parent)
    empty = _sub(manager, parent, "sub-empty")
    empty.setup_graph(llm=GatedModel(responses=[AIMessage(content="   ")]), tools=[])
    reported = _sub(manager, parent, "sub-reported")
    reported.setup_graph(
        llm=GatedModel(responses=[
            AIMessage(content="", tool_calls=[{"id": "call-1", "name": "complete_task", "args": {"summary": "已完成"}}]),
            AIMessage(content=""),
        ]),
        tools=[create_complete_task_tool(manager)],
    )

    async def scenario():
        try:
            await empty.send_message("空回复")
            assert routed == [{
                "from": empty.session_id,
                "to": parent.session_id,
                "content": "本轮结束但没有输出。会话已保留，可用 send_message 续接或另派",
                "kind": "failure",
            }]
            routed.clear()
            await reported.send_message("已回报")
            assert routed == [{
                "from": reported.session_id,
                "to": parent.session_id,
                "content": "已完成",
                "kind": "report",
            }]
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_originator_is_notified_only_for_its_own_turn(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    routed = _capture(manager)
    origin = AgentSession(session_id="origin-1", session_type="main")
    child = AgentSession(session_id="child-1", session_type="main")
    child.origin_session_id = "origin-1"
    child.origin_depth = 1
    manager.register_runtime_session(origin)
    manager.register_runtime_session(child)

    async def scenario():
        try:
            child.setup_graph(llm=GatedModel(responses=[AIMessage(content="不会用到")]), tools=[])
            child.start_consumer()
            child.compiled_graph = _FailedGraph(RuntimeError("发起方这轮失败"))
            with pytest.raises(RuntimeError):
                await child.enqueue("处理", source="agent:origin-1", wait_reply=True)
            assert len(routed) == 1
            assert routed[0]["to"] == "origin-1"
            assert routed[0]["kind"] == "failure"
            assert "本轮失败：" in routed[0]["content"]
            assert routed[0]["content"].endswith("会话已保留，可用 send_message 续接或另派")
            routed.clear()
            child.compiled_graph = _FailedGraph(RuntimeError("用户这轮失败"))
            with pytest.raises(RuntimeError):
                await child.enqueue("用户自己问", source="human", wait_reply=True)
            assert routed == []
        finally:
            await child.stop_consumer()
            await manager.shutdown()

    asyncio.run(scenario())


def test_recoverable_exits_notify_failure_and_keep_the_session(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-recover", session_type="main")
    manager.register_runtime_session(parent)
    cases = [
        (_FailedGraph(GraphRecursionError("limit")), "execution_limit", "当前对话已达递归上限"),
        (_FailedGraph(_content_error()), "content_safety", "请求被安全审查拦截"),
        (_FailedGraph(ContentFilterFinishReasonError()), "content_filter", "生成内容被安全审查拦截"),
    ]

    async def scenario():
        try:
            for index, (graph, code, reason) in enumerate(cases):
                session = _sub(manager, parent, f"sub-recover-{index}")
                session.setup_graph(llm=GatedModel(responses=[AIMessage(content="不会用到")]), tools=[])
                session.compiled_graph = graph
                assert await session.send_message("触发") == ""
                assert session.status == "running"
                assert routed[-1]["kind"] == "failure"
                assert f"本轮失败：{reason}（错误码 {code}）" in routed[-1]["content"]
                assert routed[-1]["content"].endswith("会话已保留，可用 send_message 续接或另派")
            assert len(routed) == 3
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_inbox_failure_notifies_with_message_source(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-inbox", session_type="main")
    manager.register_runtime_session(parent)
    session = _sub(manager, parent, "sub-inbox")
    session.setup_graph(llm=GatedModel(responses=[AIMessage(content="ok")]), tools=[])
    session.compiled_graph = _FailedGraph(RuntimeError("消费失败"))

    async def scenario():
        session.start_consumer()
        try:
            with pytest.raises(RuntimeError):
                await session.enqueue("排队的任务", source="agent:parent-inbox", wait_reply=True)
            assert len(routed) == 1
            assert routed[0]["kind"] == "failure"
            assert routed[0]["to"] == parent.session_id
            assert routed[0]["content"].startswith("本轮失败：")
            assert "会话已保留，可用 send_message 续接或另派" in routed[0]["content"]
        finally:
            await session.stop_consumer()
            await manager.shutdown()

    asyncio.run(scenario())


def test_notice_is_idempotent_when_routing_fails(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    session = AgentSession(session_id="sub-once", session_type="sub", parent_id="parent-once")
    calls = {"count": 0}

    async def fail_route(**_kwargs):
        calls["count"] += 1
        raise RuntimeError("路由失败")

    session._checkpoint_manager = SimpleNamespace(route_message=fail_route)

    async def scenario():
        from src.agent.session_turn_notice import notify_turn_failure

        await notify_turn_failure(session, RuntimeError("第一次"))
        await notify_turn_failure(session, RuntimeError("第二次"))
        assert calls["count"] == 1
        assert session._turn_notice_sent is True

    asyncio.run(scenario())


def test_host_reports_stop_and_empty_output_but_not_adapter_failure(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    manager = SessionManager()
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-host", session_type="main")
    manager.register_runtime_session(parent)

    def attach(session: AgentSession, handler):
        host = SessionHost(session, append_prompt="", workspace_path=str(tmp_path), session_manager=manager)
        session.attach_delegate_runtime(_Runtime(handler), host=host, tools=[], kind="cli_fixture")
        return host

    async def scenario():
        try:
            failed = AgentSession(session_id="cli-fail", session_type="sub", parent_id=parent.session_id)
            manager.register_runtime_session(failed)

            async def fail_turn(_content: str) -> str:
                raise CliRuntimeError("内部厂商错误正文")

            failed_host = attach(failed, fail_turn)
            with pytest.raises(CliRuntimeError):
                await failed_host.run_turn(
                    "失败", source="human", source_name="", attachments=None,
                )
            assert routed == []

            stopped = AgentSession(session_id="cli-stop", session_type="sub", parent_id=parent.session_id)
            manager.register_runtime_session(stopped)

            async def abort_during(_content: str) -> str:
                stopped._abort_requested = True
                return "不应转交"

            stopped_host = attach(stopped, abort_during)
            await stopped_host.run_turn("中止", source="human", source_name="", attachments=None)
            assert routed[-1]["kind"] == "stopped"
            assert "本轮被用户中止" in routed[-1]["content"]

            tool_stopped = AgentSession(session_id="cli-tool-stop", session_type="sub", parent_id=parent.session_id)
            manager.register_runtime_session(tool_stopped)
            tool_stopped._turn_stopped_by_tool = True
            tool_stopped._abort_requested = True
            tool_host = attach(tool_stopped, lambda _content: asyncio.sleep(0, result="文本"))
            before = len(routed)
            await tool_host.run_turn(
                "工具停止", source="human", source_name="", attachments=None,
            )
            assert len(routed) == before

            empty = AgentSession(session_id="cli-empty", session_type="sub", parent_id=parent.session_id)
            manager.register_runtime_session(empty)
            empty_host = attach(empty, lambda _content: asyncio.sleep(0, result="  "))
            await empty_host.run_turn("空", source="human", source_name="", attachments=None)
            assert routed[-1]["kind"] == "failure"
            assert routed[-1]["content"].startswith("本轮结束但没有输出")
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_cli_sub_inbox_failure_says_reassign_before_status_is_error(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)

    async def passthrough(session, *, queued=False):
        del queued
        return session

    monkeypatch.setattr("src.session_runtime.activation.prepare_turn_entry", passthrough)
    manager = SessionManager()
    routed = _capture(manager)
    parent = AgentSession(session_id="parent-cli-inbox", session_type="main")
    manager.register_runtime_session(parent)

    async def scenario():
        streaming = _sub(manager, parent, "cli-streaming")
        streaming.runtime_kind = "cli_fixture"
        streaming.status = "streaming"
        try:
            from src.agent.session_turn_notice import notify_turn_failure

            await notify_turn_failure(streaming, CliRuntimeError("内部厂商错误正文"))
            assert streaming.status == "streaming"
            assert len(routed) == 1
            assert routed[0]["to"] == parent.session_id
            assert routed[0]["kind"] == "failure"
            assert routed[0]["content"].endswith("可另派")
            assert "可用 send_message 续接" not in routed[0]["content"]
            assert "内部厂商错误正文" not in routed[0]["content"]
            routed.clear()

            failed = _sub(manager, parent, "cli-inbox")

            async def fail_turn(_content: str) -> str:
                raise CliRuntimeError("内部厂商错误正文")

            host = SessionHost(
                failed, append_prompt="", workspace_path=str(tmp_path), session_manager=manager,
            )
            failed.attach_delegate_runtime(_Runtime(fail_turn), host=host, tools=[], kind="cli_fixture")
            failed.start_consumer()
            with pytest.raises(CliRuntimeError):
                await failed.enqueue("后续任务", source=f"agent:{parent.session_id}", wait_reply=True)
            assert failed.status == "error"
            assert len(routed) == 1
            assert routed[0]["from"] == failed.session_id
            assert routed[0]["to"] == parent.session_id
            assert routed[0]["kind"] == "failure"
            assert routed[0]["content"].endswith("可另派")
            assert "可用 send_message 续接" not in routed[0]["content"]
            assert "会话运行失败，请稍后再试" in routed[0]["content"]
            assert "内部厂商错误正文" not in routed[0]["content"]
            with pytest.raises(RuntimeUnavailableError, match="无法继续投递"):
                check_delegate_delivery(failed)
        finally:
            await manager.shutdown()

    asyncio.run(scenario())
