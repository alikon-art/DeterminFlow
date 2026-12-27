"""P3 单元 UF：子代理向父发消息、兜底转交的去向、删除标头设置项、首轮失败通知的去重标记。"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from src import config
from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.agent.session_turn_notice import (
    begin_turn_sources,
    handoff_targets,
    note_native_report,
    notify_turn_failure,
    resolve_message_target,
)
from src.cli_agent.bridge_routes import execute_bridged_tool
from src.core.token_count import count_text
from src.mcp.tool_adapter import create_session_tools
from src.prompts.sub_agent_prompts import build_sub_agent_sections
from src.session.context import set_session_context
from src.session.prompt_builder import PromptBuilder
from src.session.tool_assembler import ToolAssembler
from src.session_runtime.host import SessionHost
from src.tools.communication_tools import create_send_message_tool
from tests._agent_tools_sub_layer_support import (
    StubModelManager,
    _configure_agents,
    _isolate_storage,
    _make_prompt_manager,
)
from tests.test_agent_tools_session_layer import ScriptedModel
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_ui_settings_config import _run_isolated_config

REPO_ROOT = Path(__file__).resolve().parents[1]
SIBLING = "同级子代理"
NOTICE_KINDS = ["turn_end", "report", "failure", "stopped", "awaiting_input"]


@asynccontextmanager
async def _storage(backend, tmp_path, monkeypatch):
    """off 走旧存储，sqlite 走原生检查点。"""
    _isolate_storage(tmp_path, monkeypatch)
    monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))
    if backend == "off":
        yield
        return
    async with native_saver(backend, tmp_path) as saver:
        install_saver(monkeypatch, saver)
        yield


def _family(manager: SessionManager, **replies: list) -> dict[str, AgentSession]:
    """一个主会话带若干子代理。主会话不启动消费循环，收到的消息留在收件箱里。"""
    root = AgentSession(session_id="main-R", session_type="main", agent_type="main")
    root.setup_graph(llm=ScriptedModel(responses=[AIMessage(content="不会用到")]), tools=[])
    manager.register_runtime_session(root)
    family = {"root": root}
    for name, responses in replies.items():
        session = AgentSession(
            session_id=f"sub-{name}", session_type="sub", parent_id=root.session_id, agent_type="subagent",
        )
        session.setup_graph(
            llm=ScriptedModel(responses=[
                item if isinstance(item, AIMessage) else AIMessage(content=item) for item in responses
            ]),
            tools=[create_send_message_tool(manager)],
        )
        manager.register_runtime_session(session)
        family[name] = session
    return family


def _spy_routes(manager: SessionManager) -> list[tuple[str, str, str]]:
    """保留真实路由，只记下成功送达的 (发送方, 接收方, 类型)。"""
    routes: list[tuple[str, str, str]] = []
    original = manager.route_message

    async def route(from_session_id, to_session_id, content, *, kind="message", delivery="auto"):
        result = await original(from_session_id, to_session_id, content, kind=kind, delivery=delivery)
        assert result["success"] is True, result
        routes.append((from_session_id, to_session_id, kind))
        return result

    manager.route_message = route
    return routes


async def _settle(*sessions: AgentSession) -> None:
    """一轮结束时先转交再结清出队计数，所以两边都结清时不会再有新的轮次。"""
    async def drain():
        while any(session.inbox._unfinished_tasks for session in sessions):
            for session in sessions:
                await session.inbox.join()

    await asyncio.wait_for(drain(), timeout=30)


def _call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": f"call-{name}", "name": name, "args": args}])


# ---------------------------------------------------------------- 工具装配


class _Registry:
    def __init__(self, manager):
        self._tools = create_session_tools(manager)

    def instantiate_all(self, **_deps):
        return list(self._tools)


@pytest.mark.parametrize(("template", "tools", "disallowed"), [
    ("subagent", None, None),
    ("subagent", [], ["send_message"]),
    ("subagent", ["*"], ["send_message"]),
    ("subagent", ["*"], None),
    ("main", ["*"], ["send_message"]),
])
@pytest.mark.parametrize("complete_task", [True, False])
def test_interactive_sub_always_has_one_send_message(tmp_path, monkeypatch, template, tools, disallowed, complete_task):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch, {"worker": {"description": "w", "prompt_template": template}})
    manager = SessionManager()
    names = [tool.name for tool in ToolAssembler(manager, _Registry(manager)).build(
        "worker", session_type="sub", interactive_sub=True, enable_complete_node_task=complete_task,
        agent_definition=AgentDefinition(
            agent_type="worker", description="w", prompt_template=template, tools=tools, disallowed_tools=disallowed,
        ),
    )]
    assert names.count("send_message") == 1
    if template == "subagent":
        assert ("complete_task" in names) is complete_task


def test_non_interactive_subs_do_not_get_send_message(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch, {
        "worker": {"description": "w", "prompt_template": "subagent"},
        "compressor": {"description": "c", "prompt_template": "compressor"},
    })
    manager = SessionManager()
    assembler = ToolAssembler(manager, _Registry(manager))
    worker = AgentDefinition(agent_type="worker", description="w", tools=[])
    node = AgentSession(session_id="wf", session_type="sub", workflow_id="w", task_id="t", runtime_scope="workflow")
    cron = AgentSession(session_id="cron", session_type="sub")
    cron._checkpoint_kind = "cron"

    def names(**kwargs):
        return [tool.name for tool in assembler.build("worker", session_type="sub", agent_definition=worker, **kwargs)]

    assert names(session=node, is_workflow_node=True) == ["complete_task"]
    assert names(is_workflow_node=True, interactive_sub=False) == ["complete_task"]
    assert names(session=cron) == ["complete_task"]
    assert assembler.build("compressor", session_type="sub", interactive_sub=True) == []


# ---------------------------------------------------------------- parent 别名


def test_parent_alias_resolves_or_fails_with_code(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    manager = SessionManager()
    _family(manager, A=["无"])
    routes = _spy_routes(manager)
    tool = create_send_message_tool(manager)
    assert "session_id 填 parent 表示你的父会话" in tool.description
    assert resolve_message_target("parent", None) is None
    assert resolve_message_target("sub-x", None) == "sub-x"

    async def scenario():
        try:
            set_session_context(session_id="sub-A", parent_id="main-R")
            sent = json.loads(await tool.ainvoke({"session_id": "parent", "content": "缺少版本号"}))
            assert sent["success"] is True and sent["session_id"] == "main-R"
            set_session_context(session_id="main-R", parent_id=None)
            failed = json.loads(await tool.ainvoke({"session_id": "parent", "content": "无处可发"}))
            assert failed["success"] is False and failed["code"] == "parent_not_found"
            assert routes == [("sub-A", "main-R", "message")]
        finally:
            set_session_context()
            await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_native_message_to_parent_alias_counts_as_reported(tmp_path, monkeypatch, backend):
    async def scenario():
        async with _storage(backend, tmp_path, monkeypatch):
            manager = SessionManager()
            family = _family(manager, A=[_call("send_message", session_id="parent", content="缺少版本号"), "等回复"])
            routes = _spy_routes(manager)
            try:
                assert await family["A"].send_message("任务") == "等回复"
                assert routes == [("sub-A", "main-R", "message")]
            finally:
                await manager.shutdown()

    asyncio.run(scenario())


# ---------------------------------------------------------------- 兜底去向：原生


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_sibling_reply_goes_back_once_then_to_the_parent(tmp_path, monkeypatch, backend):
    async def scenario():
        async with _storage(backend, tmp_path, monkeypatch):
            manager = SessionManager()
            family = _family(manager, A=["A 收到"], B=["B 答复"])
            routes = _spy_routes(manager)
            a, b = family["A"], family["B"]
            a.start_consumer()
            b.start_consumer()
            try:
                await manager.route_message("sub-A", "sub-B", "请核对")
                await _settle(a, b)
                assert routes == [
                    ("sub-A", "sub-B", "message"),
                    ("sub-B", "sub-A", "turn_end"),
                    ("sub-A", "main-R", "turn_end"),
                ]
            finally:
                await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_mutual_sibling_messages_stop_after_two_turns_each(tmp_path, monkeypatch, backend):
    async def scenario():
        async with _storage(backend, tmp_path, monkeypatch):
            manager = SessionManager()
            family = _family(manager, A=["A 一", "A 二"], B=["B 一", "B 二"])
            routes = _spy_routes(manager)
            a, b = family["A"], family["B"]
            await manager.route_message("sub-A", "sub-B", "你好")
            await manager.route_message("sub-B", "sub-A", "你好")
            a.start_consumer()
            b.start_consumer()
            try:
                await _settle(a, b)
                for session in (a, b):
                    assert sum(entry["type"] == "user" for entry in session.record) == 2
                assert sorted(routes[2:]) == sorted([
                    ("sub-A", "sub-B", "turn_end"), ("sub-B", "sub-A", "turn_end"),
                    ("sub-A", "main-R", "turn_end"), ("sub-B", "main-R", "turn_end"),
                ])
            finally:
                await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_replying_to_the_sibling_leaves_nothing_to_hand_off(tmp_path, monkeypatch, backend):
    async def scenario():
        async with _storage(backend, tmp_path, monkeypatch):
            manager = SessionManager()
            family = _family(
                manager, A=["不启动"], B=[_call("send_message", session_id="sub-A", content="结论"), "已回复"],
            )
            routes = _spy_routes(manager)
            family["B"].start_consumer()
            try:
                await manager.route_message("sub-A", "sub-B", "请核对")
                await _settle(family["B"])
                assert routes == [("sub-A", "sub-B", "message"), ("sub-B", "sub-A", "message")]
            finally:
                await manager.shutdown()

    asyncio.run(scenario())


# ---------------------------------------------------------------- 兜底去向：规则


def _source(session_id: str, kind: str, relation: str = SIBLING) -> dict:
    return {"session_id": session_id, "relation": relation, "title": "", "kind": kind}


def _bare_sub() -> AgentSession:
    return AgentSession(session_id="sub-X", session_type="sub", parent_id="main-R")


def test_each_distinct_sibling_sender_gets_one_copy(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    session = _bare_sub()
    session._turn_agent_sources = [
        _source("sub-A", "message"), _source("sub-B", "message"), _source("sub-A", "message"),
        _source("sub-C", "turn_end"), _source("main-R", "message", "父会话"),
    ]
    # 父会话和同级都发过消息：父会话和每个不同的同级各一条。
    assert handoff_targets(session, "agent:sub-A") == ["main-R", "sub-A", "sub-B"]
    from_parent = session._turn_agent_sources.pop()
    # 只有同级发过消息：只发同级。
    assert handoff_targets(session, "agent:sub-A") == ["sub-A", "sub-B"]
    note_native_report(session, "send_message", "sub-A", False, False)
    assert handoff_targets(session, "agent:sub-A") == ["sub-B"]
    session._turn_agent_sources.append(from_parent)
    assert handoff_targets(session, "agent:sub-A") == ["main-R", "sub-B"]


@pytest.mark.parametrize("kind", NOTICE_KINDS)
def test_notices_are_never_answered_to_their_sender(tmp_path, monkeypatch, kind):
    _isolate_storage(tmp_path, monkeypatch)
    session = _bare_sub()
    begin_turn_sources(session, _source("sub-A", kind))
    assert handoff_targets(session, "agent:sub-A") == ["main-R"]

    started = AgentSession(session_id="main-S", session_type="main")
    started.origin_session_id = "main-R"
    begin_turn_sources(started, _source("main-R", kind, "发起方"))
    assert handoff_targets(started, "agent:main-R") == []
    begin_turn_sources(started, _source("main-R", "message", "发起方"))
    assert handoff_targets(started, "agent:main-R") == ["main-R"]
    assert handoff_targets(started, "human") == []


def test_sources_are_cleared_when_the_next_turn_starts(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)
    session = _bare_sub()
    begin_turn_sources(session, _source("sub-A", "message"))
    begin_turn_sources(session, None)
    assert handoff_targets(session, "human") == ["main-R"]


# ---------------------------------------------------------------- 兜底去向：CLI


class _Runtime:
    def __init__(self, handler):
        self._handler = handler

    async def run_turn(self, content: str) -> str:
        return await self._handler(content)

    async def interrupt(self) -> None:
        return None

    async def close(self) -> None:
        return None


def _as_cli(manager, session, tmp_path, handler) -> None:
    host = SessionHost(session, append_prompt="", workspace_path=str(tmp_path), session_manager=manager)
    session.attach_delegate_runtime(
        _Runtime(handler), host=host, tools=[create_send_message_tool(manager)], kind="cli_fixture",
    )


def _cli_setup(tmp_path, monkeypatch, handler):
    _isolate_storage(tmp_path, monkeypatch)

    async def passthrough(session, *, queued=False):
        del queued
        return session

    monkeypatch.setattr("src.session_runtime.activation.prepare_turn_entry", passthrough)
    manager = SessionManager()
    family = _family(manager, A=["A 收到"])
    cli = AgentSession(session_id="sub-CLI", session_type="sub", parent_id="main-R", agent_type="subagent")
    manager.register_runtime_session(cli)
    _as_cli(manager, cli, tmp_path, lambda content: handler(cli, content))
    return manager, family, cli


def test_cli_sub_follows_the_same_handoff_rules(tmp_path, monkeypatch):
    async def reply(_cli, _content):
        return "CLI 答复"

    manager, family, cli = _cli_setup(tmp_path, monkeypatch, reply)
    routes = _spy_routes(manager)

    async def scenario():
        cli.start_consumer()
        family["A"].start_consumer()
        try:
            await manager.route_message("sub-A", "sub-CLI", "请核对")
            await _settle(cli, family["A"])
            assert routes == [
                ("sub-A", "sub-CLI", "message"),
                ("sub-CLI", "sub-A", "turn_end"),
                ("sub-A", "main-R", "turn_end"),
            ]
            routes.clear()
            await manager.route_message("sub-A", "sub-CLI", "只是通知", kind="turn_end")
            await _settle(cli, family["A"])
            assert routes == [("sub-A", "sub-CLI", "turn_end"), ("sub-CLI", "main-R", "turn_end")]
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize(("target", "expected"), [
    ("parent", [("sub-CLI", "main-R", "message")]),
    ("sub-A", [("sub-CLI", "sub-A", "message"), ("sub-CLI", "main-R", "turn_end")]),
])
def test_cli_bridge_records_the_resolved_target(tmp_path, monkeypatch, target, expected):
    async def send(cli, _content):
        result = await execute_bridged_tool(cli, "send_message", {"session_id": target, "content": "缺少版本号"})
        assert result["is_error"] is False
        return "等回复"

    manager, _family_sessions, cli = _cli_setup(tmp_path, monkeypatch, send)
    routes = _spy_routes(manager)

    async def scenario():
        try:
            await cli.send_message("任务")
            assert routes == expected
            assert cli.delegate_bridge_send_targets == {expected[0][1]}
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


# ---------------------------------------------------------------- 首轮失败通知的标记


@pytest.mark.parametrize("delivered", [True, False])
def test_first_turn_failure_marks_the_event_only_when_relayed(tmp_path, monkeypatch, delivered):
    _isolate_storage(tmp_path, monkeypatch)
    _configure_agents(tmp_path, monkeypatch, {
        "subagent": {"description": "sub", "prompt_template": "subagent", "tools": ["*"], "model_params": {}},
    })
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: StubModelManager({"glm": {"name": "GLM", "provider_type": "glm", "models": ["glm-5"]}}),
    )
    monkeypatch.setattr(
        "src.core.llm_client.create_llm", lambda **_kwargs: ScriptedModel(responses=[AIMessage(content="ok")]),
    )
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _self: None)

    async def fail_send(_self, *_args, **_kwargs):
        raise RuntimeError("模型不可用")

    monkeypatch.setattr(AgentSession, "send_message", fail_send)
    chats: list[dict] = []

    async def emit_chat(event):
        chats.append(event)

    monkeypatch.setattr("src.web.event_bus.event_bus.emit_chat", emit_chat)
    manager = SessionManager()
    manager.set_builders(PromptBuilder(_make_prompt_manager(tmp_path)), None)

    async def route(**_kwargs):
        return {"success": delivered, "message": ""}

    manager.route_message = route
    parent = AgentSession(session_id="parent-1", session_type="main")
    parent.model_id = "glm:glm-5"
    manager.register_runtime_session(parent)
    notifications = manager.notification_broadcaster.subscribe()

    async def scenario():
        try:
            created = await manager.create_sub_session("首轮会失败", parent_id=parent.session_id)
            assert created["success"] is True
            await manager._sub_tasks[created["session_id"]]
            event = notifications.get_nowait()
            assert chats[0]["data"] == event
            if delivered:
                assert event["relayed_as_message"] is True
            else:
                assert "relayed_as_message" not in event
        finally:
            manager.notification_broadcaster.unsubscribe(notifications)
            await manager.shutdown()

    asyncio.run(scenario())


def test_failure_notice_reports_whether_it_was_sent(tmp_path, monkeypatch):
    _isolate_storage(tmp_path, monkeypatch)

    async def ok(**_kwargs):
        return {"success": True}

    async def broken(**_kwargs):
        raise RuntimeError("路由失败")

    async def scenario():
        error = RuntimeError("失败")
        session = _bare_sub()
        assert await notify_turn_failure(session, error, manager=SimpleNamespace(route_message=ok)) is True
        assert await notify_turn_failure(session, error, manager=SimpleNamespace(route_message=ok)) is False
        assert await notify_turn_failure(_bare_sub(), error, manager=SimpleNamespace(route_message=broken)) is False
        main = AgentSession(session_id="main-1", session_type="main")
        assert await notify_turn_failure(main, error, manager=SimpleNamespace(route_message=ok)) is False

    asyncio.run(scenario())


# ---------------------------------------------------------------- 设置项与提示词


def test_leftover_header_setting_is_ignored(tmp_path):
    (tmp_path / "settings.json").write_text(json.dumps({
        "agent": {"AGENT_MESSAGE_HEADER": "[旧模板 {source_id}]", "MAX_SUB_SESSIONS": 7},
    }, ensure_ascii=False), encoding="utf-8")
    result = _run_isolated_config(tmp_path, """
import json
from src import config
key = "AGENT_MESSAGE_HEADER"
updated = config.update_config({key: "x", "MAX_SUB_SESSIONS": 8}, persist=True)
print(json.dumps({
    "read": hasattr(config, key), "exposed": key in updated,
    "other": updated["MAX_SUB_SESSIONS"],
    "stored": json.loads(config.SETTINGS_CONFIG_FILE.read_text(encoding="utf-8"))["agent"]["MAX_SUB_SESSIONS"],
}))
""")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"read": False, "exposed": False, "other": 8, "stored": 8}
    assert "AGENT_MESSAGE_HEADER" not in (REPO_ROOT / "config" / "settings.json").read_text(encoding="utf-8")
    assert all(item["key"] != "AGENT_MESSAGE_HEADER" for item in config.CONFIG_ITEMS)


def test_sub_prompt_explains_asking_the_parent_outside_workflows():
    prompts = json.loads((REPO_ROOT / "config" / "prompts_config.json").read_text(encoding="utf-8"))
    sections = prompts["agents"]["subagent"]["sections"]
    ask = next(section for section in sections if section["name"] == "sub_ask_parent")
    assert ask["token_estimate"] == count_text(ask["content"])
    for text in ("send_message", "parent", "结束本轮等回复", "complete_task"):
        assert text in ask["content"]
    chat = [section.name for section in build_sub_agent_sections(sections)]
    assert chat.index("sub_ask_parent") == chat.index("sub_execution") + 1
    assert "sub_ask_parent" not in [
        section.name for section in build_sub_agent_sections(sections, is_workflow_node=True)
    ]
