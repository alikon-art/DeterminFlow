"""第二期单元 U5：用户输入请求后端（ask_user、offer、判定、持久化、接口、状态与通知）。"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import ToolMessage

import src.config as config
from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionMetadata
from src.agent.session_manager import SessionManager
from src.agent.session_scope import is_interactive_delegated_sub, is_interactive_main
from src.cli_agent.bridge_routes import BridgeCallRequest, call_bridged_tool
from src.cli_agent.session_tokens import session_tokens
from src.cli_agent.tool_bridge_policy import bridged_tools
from src.core.tool_envelope import failure_identity, result_outcome
from src.core.tool_results import normalize_core_tool_result
from src.core.user_input_manager import DEFERRED_TOOL_MESSAGE, resolve_wait_timeout
from src.extension_api import (
    DelegatedSessionRuntime,
    PROMPT_APPEND,
    SESSION_RESUME,
    SUBAGENTS_DISABLE,
    TOOLS_INJECT,
    SessionRuntimeDeclaration,
)
from src.mcp.tool_adapter import create_session_tools
from src.session.context import set_session_context
from src.session.tool_assembler import ToolAssembler
from src.session_runtime.host import SessionHost
from src.session_runtime.registry import SessionRuntimeRegistry
from src.tools.coding_tools import _ask_user, create_coding_tools_direct
from src.web.api_routes import router as api_router
from src.web.event_bus import event_bus
from src.web.ws_handlers import _build_session_snapshot


def _make_main_session(
    session_id: str = "main-u5",
    *,
    runtime_kind: str = "native",
    workspace_path: str = "/tmp",
    title: str = "测试主会话",
) -> AgentSession:
    session = AgentSession(
        session_id=session_id,
        session_type="main",
        runtime_scope="interactive",
        agent_type="main",
        workspace_path=workspace_path,
        task_description=title,
    )
    session.runtime_kind = runtime_kind
    session._invocation_active = True
    return session


def _bind_context(session: AgentSession, *, call_id: str = "call-1") -> None:
    set_session_context(
        session=session,
        session_id=session.session_id,
        session_type=session.session_type,
        runtime_scope=session.runtime_scope,
        workspace_path=session.workspace_path or "",
        parent_id=session.parent_id,
        agent_type=session.agent_type,
        workflow_id=session.workflow_id or "",
        task_id=session.task_id or "",
        lifecycle_profile=session.lifecycle_profile,
        resource_owner=session.resource_owner,
        external_ref=session.external_ref,
        scope_hash=session.scope_hash,
        model_id=session.model_id,
        tool_call_id=call_id,
    )


def _capture_events(monkeypatch) -> list[tuple[str, dict]]:
    recorded: list[tuple[str, dict]] = []

    async def fake_emit_event(event: dict):
        recorded.append(("events", dict(event)))

    async def fake_emit_chat(event: dict):
        recorded.append(("chat", dict(event)))

    monkeypatch.setattr(event_bus, "emit_event", fake_emit_event)
    monkeypatch.setattr(event_bus, "emit_chat", fake_emit_chat)
    return recorded


def _deferred_question(request_id: str, question: str) -> dict:
    return {
        "request_id": request_id,
        "kind": "question",
        "status": "deferred",
        "created_at": "2026-12-10T00:00:00+00:00",
        "question": question,
        "options": [{"label": "A", "description": ""}, {"label": "B", "description": ""}],
        "multi_select": False,
    }


def test_session_scope_predicates_cover_all_session_kinds():
    native_main = AgentSession(session_id="m1", session_type="main", runtime_scope="interactive")
    cli_main = AgentSession(session_id="m2", session_type="main", runtime_scope="interactive")
    cli_main.runtime_kind = "cli_codex"
    originated_main = AgentSession(session_id="m3", session_type="main", runtime_scope="interactive")
    originated_main.origin_session_id = "m1"
    originated_main.origin_depth = 1

    delegated_sub = AgentSession(
        session_id="s1", session_type="sub", parent_id="m1", runtime_scope="interactive",
    )
    cli_sub = AgentSession(
        session_id="s2", session_type="sub", parent_id="m2", runtime_scope="interactive",
    )
    cli_sub.runtime_kind = "cli_codex"

    wf_main = AgentSession(session_id="wm1", session_type="main", runtime_scope="workflow")
    wf_node = AgentSession(
        session_id="wn1", session_type="sub", runtime_scope="workflow",
        workflow_id="wf1", task_id="t1",
    )
    wf_node.node_id = "n1"
    wf_rehydrated = AgentSession(
        session_id="wr1", session_type="sub", runtime_scope="interactive",
        workflow_id="wf1", task_id="t1", lifecycle_profile="historical_conversation",
    )
    wf_rehydrated.node_id = "n1"

    cron_sub = AgentSession(session_id="c1", session_type="sub", runtime_scope="interactive")
    cron_sub._checkpoint_kind = "cron"

    for s in (native_main, cli_main, originated_main):
        assert is_interactive_main(s) is True
        assert is_interactive_delegated_sub(s) is False
    for s in (delegated_sub, cli_sub):
        assert is_interactive_main(s) is False
        assert is_interactive_delegated_sub(s) is True
    for s in (wf_main, wf_node, wf_rehydrated, cron_sub, None):
        assert is_interactive_main(s) is False
        assert is_interactive_delegated_sub(s) is False


def test_tool_assembler_removes_ask_user_only_for_interactive_delegated_sub():
    coding_tools = create_coding_tools_direct()

    class StubRegistry:
        def instantiate_all(self, **deps):
            return list(coding_tools)

    assembler = ToolAssembler(SessionManager(), StubRegistry())
    sub_def = AgentDefinition(
        agent_type="subagent_with_ask",
        description="test",
        prompt_template="subagent",
        tools=["read_file", "ask_user"],
    )

    names_flag = {
        t.name
        for t in assembler.build(
            "subagent_with_ask", session_type="sub", interactive_sub=True,
            agent_definition=sub_def, workspace_path="/tmp",
        )
    }
    assert "ask_user" not in names_flag and "read_file" in names_flag

    interactive_sub = AgentSession(
        session_id="sub-int", session_type="sub", parent_id="main-1", runtime_scope="interactive",
    )
    names_from_session = {
        t.name
        for t in assembler.build(
            "subagent_with_ask", session_type="sub",
            agent_definition=sub_def, workspace_path="/tmp", session=interactive_sub,
        )
    }
    assert "ask_user" not in names_from_session

    wf_node = AgentSession(
        session_id="sub-wf", session_type="sub", runtime_scope="workflow",
        workflow_id="wf1", task_id="t1",
    )
    wf_node.node_id = "n1"
    cron_s = AgentSession(session_id="sub-cron", session_type="sub", runtime_scope="interactive")
    cron_s._checkpoint_kind = "cron"
    for non_interactive_sub, is_wf in ((wf_node, True), (cron_s, False)):
        names = {
            t.name
            for t in assembler.build(
                "subagent_with_ask", session_type="sub", is_workflow_node=is_wf,
                agent_definition=sub_def, workspace_path="/tmp", session=non_interactive_sub,
            )
        }
        assert "ask_user" in names


def test_bridged_tools_allows_ask_user_only_for_interactive_main():
    registry = SimpleNamespace(
        get_tool_group_id=lambda name: {
            "read_file": "coding",
            "ask_user": "coding",
            "send_message": "session_main",
        }.get(name, "__ungrouped__")
    )
    tools = [SimpleNamespace(name=n, description="d") for n in ("send_message", "read_file", "ask_user")]

    main_s = AgentSession(session_id="m", session_type="main", runtime_scope="interactive")
    sub_s = AgentSession(session_id="s", session_type="sub", parent_id="m", runtime_scope="interactive")
    wf_main = AgentSession(session_id="wm", session_type="main", runtime_scope="workflow")
    cron_s = AgentSession(session_id="c", session_type="sub", runtime_scope="interactive")
    cron_s._checkpoint_kind = "cron"

    assert [t.name for t in bridged_tools(tools, registry, session=main_s)] == ["send_message", "ask_user"]
    for other in (None, sub_s, wf_main, cron_s):
        assert [t.name for t in bridged_tools(tools, registry, session=other)] == ["send_message"]


def test_ask_user_scope_and_validation(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    ask_tool = next(t for t in create_coding_tools_direct() if t.name == "ask_user")

    async def scenario():
        sub = AgentSession(session_id="sub1", session_type="sub", parent_id="m1", runtime_scope="interactive")
        _bind_context(sub)
        raw = await _ask_user("继续吗？", options=[{"label": "是"}, {"label": "否"}])
        assert failure_identity(raw) == ("permission_denied", "interactive_sub_forbidden")
        msg = normalize_core_tool_result(ask_tool, ToolMessage(content=raw, tool_call_id="c1", name="ask_user"))
        assert msg.status == "error"

        wf_node = AgentSession(session_id="wf1", session_type="sub", runtime_scope="workflow", workflow_id="w")
        cron_s = AgentSession(session_id="cr1", session_type="sub", runtime_scope="interactive")
        cron_s._checkpoint_kind = "cron"
        for non_main in (wf_node, cron_s):
            _bind_context(non_main)
            res = json.loads(await _ask_user("老问题"))
            assert res == {"needs_user_input": True, "question": "老问题", "session_id": non_main.session_id}

        main = _make_main_session("m-val")
        _bind_context(main)
        for bad_opts in (None, [], [{"label": "只有一个"}], [{"label": f"o{i}"} for i in range(5)], [{"label": ""}, {"label": "B"}]):
            err = await _ask_user("选哪个？", options=bad_opts)
            assert failure_identity(err) == ("invalid_argument", "invalid_options")

    asyncio.run(scenario())


def test_ask_user_five_wait_exits_and_supersede(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(config, "USER_INPUT_WAIT_SECONDS", 0.2)
    events = _capture_events(monkeypatch)
    ask_tool = next(t for t in create_coding_tools_direct() if t.name == "ask_user")

    async def scenario():
        mgr = SessionManager()
        session = _make_main_session("m-exits")
        mgr.register_main(session)
        _bind_context(session)

        # 1. 用户回答（多选 + 自由文字）
        task = asyncio.create_task(
            _ask_user(
                "选数据库？",
                options=[{"label": "SQLite"}, {"label": "Postgres"}, {"label": "DuckDB"}],
                multi_select=True,
            )
        )
        await asyncio.sleep(0.02)
        assert session.pending_input is not None and session.pending_input["status"] == "waiting"
        req_id = session.pending_input["request_id"]
        assert session.get_summary()["status"] == "awaiting_input"
        assert session.status == "running"

        # 已有 waiting 时重复提问 -> 拒绝
        dup = await _ask_user("第二个问题？", options=[{"label": "A"}, {"label": "B"}])
        assert failure_identity(dup) == ("already_exists", "pending_input_waiting")

        reply = await mgr.user_input_manager.submit_input(
            session, req_id, {"selected": [1, 2], "text": "优先 Postgres"},
        )
        assert reply == {"ok": True, "status": "answered"}
        assert json.loads(await task) == {"answer": {"selected": ["Postgres", "DuckDB"], "text": "优先 Postgres"}}
        assert session.pending_input is None
        assert any(ch == "events" and e["type"] == "user_input_request" for ch, e in events)
        assert any(
            ch == "events" and e["type"] == "user_input_resolved" and e["status"] == "answered"
            for ch, e in events
        )

        # 2. 用户跳过（不算失败）
        task = asyncio.create_task(_ask_user("要加日志吗？", options=[{"label": "要"}, {"label": "不要"}]))
        await asyncio.sleep(0.02)
        req_id = session.pending_input["request_id"]
        assert await mgr.user_input_manager.submit_input(session, req_id, {"skip": True}) == {
            "ok": True, "status": "skipped",
        }
        raw_skip = await task
        assert json.loads(raw_skip) == {"skipped": True}
        assert result_outcome(raw_skip) is None
        assert normalize_core_tool_result(
            ask_tool, ToolMessage(content=raw_skip, tool_call_id="c2", name="ask_user"),
        ).status == "success"

        # 3. DF 中止（原生 _abort_requested 与 CLI termination_requested）
        task = asyncio.create_task(_ask_user("继续部署？", options=[{"label": "是"}, {"label": "否"}]))
        await asyncio.sleep(0.02)
        session._abort_requested = True
        raw_cancel = await task
        assert failure_identity(raw_cancel) == ("cancelled", "session_aborted")
        assert result_outcome(raw_cancel) == "cancelled"
        assert session.pending_input is None
        session._abort_requested = False

        cli_s = _make_main_session("m-cli-term", runtime_kind="cli_codex")
        mgr.register_main(cli_s)
        _bind_context(cli_s)
        task_cli = asyncio.create_task(_ask_user("CLI 确认？", options=[{"label": "好"}, {"label": "不"}]))
        await asyncio.sleep(0.02)
        cli_s._termination_requested = True
        assert failure_identity(await task_cli) == ("cancelled", "session_aborted")
        assert cli_s.pending_input is None

        # 4. 到时 -> deferred，卡片保留，不算失败
        _bind_context(session)
        raw_deferred = await _ask_user("超时问题？", options=[{"label": "A"}, {"label": "B"}])
        assert json.loads(raw_deferred) == {"status": "deferred", "message": DEFERRED_TOOL_MESSAGE}
        assert result_outcome(raw_deferred) is None
        assert session.pending_input is not None and session.pending_input["status"] == "deferred"
        old_deferred_id = session.pending_input["request_id"]

        # 已有 deferred 时再提问 -> 新请求顶替旧请求（old -> superseded）
        events.clear()
        task_new = asyncio.create_task(_ask_user("新问题？", options=[{"label": "X"}, {"label": "Y"}]))
        await asyncio.sleep(0.02)
        assert session.pending_input["question"] == "新问题？"
        assert any(
            ch == "events"
            and e["type"] == "user_input_resolved"
            and e["request_id"] == old_deferred_id
            and e["status"] == "superseded"
            for ch, e in events
        )
        # 5a. 本轮已结束（invocation_active 为假）-> deferred
        session._invocation_active = False
        assert json.loads(await task_new)["status"] == "deferred"
        assert session.pending_input is not None and session.pending_input["status"] == "deferred"

    asyncio.run(scenario())


def test_cli_wait_timeout_calculation_and_bridge_disconnect(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(config, "USER_INPUT_WAIT_SECONDS", 600)

    class DummyRuntime:
        async def run_turn(self, content: str) -> str:
            return ""

        async def close(self) -> None:
            return None

    async def dummy_probe(provider, model):
        return {"ok": True}

    reg = SessionRuntimeRegistry(owner_is_running=lambda _pid: True)
    reg.register_plugin(
        "p-cli",
        [
            SessionRuntimeDeclaration(
                kind="cli_undeclared",
                label="Undeclared",
                capabilities=frozenset({PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE, SESSION_RESUME}),
                usage_accounting="subscription",
                cli="undeclared",
                execution=DelegatedSessionRuntime(create=DummyRuntime, probe=dummy_probe),
            ),
            SessionRuntimeDeclaration(
                kind="cli_short",
                label="Short",
                capabilities=frozenset({PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE, SESSION_RESUME}),
                usage_accounting="subscription",
                cli="short",
                execution=DelegatedSessionRuntime(create=DummyRuntime, probe=dummy_probe),
                bridge_tool_timeout_seconds=120,
            ),
            SessionRuntimeDeclaration(
                kind="cli_long",
                label="Long",
                capabilities=frozenset({PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE, SESSION_RESUME}),
                usage_accounting="subscription",
                cli="long",
                execution=DelegatedSessionRuntime(create=DummyRuntime, probe=dummy_probe),
                bridge_tool_timeout_seconds=660,
            ),
        ],
    )

    def make_cli(kind: str) -> AgentSession:
        s = _make_main_session(f"s-{kind}", runtime_kind=kind)
        s._delegate_host = SimpleNamespace(_runtime_registry=reg)
        return s

    assert resolve_wait_timeout(_make_main_session("native-1")) == 600.0
    assert resolve_wait_timeout(make_cli("cli_undeclared")) == 50.0
    assert resolve_wait_timeout(make_cli("cli_short")) == 110.0
    assert resolve_wait_timeout(make_cli("cli_long")) == 600.0

    # 5b. 桥接入口监听 request.is_disconnected()，断开取消工具协程 -> deferred
    monkeypatch.setattr(config, "USER_INPUT_WAIT_SECONDS", 5.0)
    monkeypatch.setattr("src.config.CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    _capture_events(monkeypatch)

    async def scenario():
        mgr = SessionManager()
        cli_session = _make_main_session("cli-disc", runtime_kind="cli_long")
        cli_session._delegate_host = SimpleNamespace(
            _runtime_registry=reg, check_provider=lambda: None,
        )
        ask_tool = next(t for t in create_coding_tools_direct() if t.name == "ask_user")
        cli_session.attach_delegate_runtime(
            SimpleNamespace(kind="cli_long"),
            host=cli_session._delegate_host,
            tools=[ask_tool],
            kind="cli_long",
        )
        mgr.register_main(cli_session)
        token = session_tokens.issue(cli_session.session_id)
        disconnected = False

        class FakeRequest:
            client = SimpleNamespace(host="127.0.0.1")
            headers = {"authorization": f"Bearer {token}"}
            app = SimpleNamespace(state=SimpleNamespace(session_manager=mgr))

            async def is_disconnected(self) -> bool:
                return disconnected

        try:
            call_task = asyncio.create_task(
                call_bridged_tool(
                    BridgeCallRequest(
                        name="ask_user",
                        arguments={"question": "断开会怎样？", "options": [{"label": "A"}, {"label": "B"}]},
                        call_id="bridge-call-1",
                    ),
                    FakeRequest(),
                )
            )
            await asyncio.sleep(0.05)
            assert cli_session.pending_input is not None and cli_session.pending_input["status"] == "waiting"
            disconnected = True
            bridge_res = await asyncio.wait_for(call_task, timeout=1.0)
            assert bridge_res["is_error"] is True
            assert cli_session.pending_input is not None and cli_session.pending_input["status"] == "deferred"
        finally:
            session_tokens.revoke(cli_session.session_id)

    asyncio.run(scenario())


def test_caller_leaving_while_the_question_is_saved_defers_it(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    _capture_events(monkeypatch)

    async def scenario():
        session = _make_main_session("slow-save")
        _bind_context(session)
        saving = asyncio.Event()
        save = session.async_save

        async def slow_first_save(**kwargs):
            if not saving.is_set():
                saving.set()
                await asyncio.Event().wait()
            await save(**kwargs)

        monkeypatch.setattr(session, "async_save", slow_first_save)
        task = asyncio.create_task(_ask_user("断开会怎样？", options=[{"label": "A"}, {"label": "B"}]))
        await asyncio.wait_for(saving.wait(), timeout=5.0)
        assert session.pending_input["status"] == "waiting"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert session.pending_input["status"] == "deferred"

    asyncio.run(scenario())


def test_answered_but_disconnected_falls_back_to_deferred_delivery(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(config, "USER_INPUT_WAIT_SECONDS", 5.0)
    _capture_events(monkeypatch)

    async def scenario():
        mgr = SessionManager()
        cli_session = _make_main_session("cli-race", runtime_kind="cli_codex")
        delivered: list[tuple[str, dict]] = []

        async def fake_enqueue(content: str, **kwargs):
            delivered.append((content, kwargs))
            return None

        cli_session.enqueue = fake_enqueue
        mgr.register_main(cli_session)
        _bind_context(cli_session, call_id="race-call-1")

        task = asyncio.create_task(_ask_user("竞态问题？", options=[{"label": "甲"}, {"label": "乙"}]))
        await asyncio.sleep(0.02)
        req_id = cli_session.pending_input["request_id"]
        await mgr.user_input_manager.submit_input(cli_session, req_id, {"selected": [0]})
        assert json.loads(await task) == {"answer": {"selected": ["甲"], "text": ""}}

        assert await mgr.user_input_manager.fallback_deliver_for_call("race-call-1") is True
        await asyncio.sleep(0.02)
        assert delivered == [("[回答「竞态问题？」] 甲", {"priority": 0, "source": "human", "wait_reply": False})]
        assert await mgr.user_input_manager.fallback_deliver_for_call("race-call-1") is False

    asyncio.run(scenario())


def test_restart_converts_waiting_to_deferred_and_preserves_flags(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", False)

    session = _make_main_session("m-restart")
    session.pending_input = {**_deferred_question("req-wait-1", "重启还在吗？"), "status": "waiting"}
    session.awaiting_reply = True
    session.save()

    restarted_mgr = SessionManager()
    restarted_mgr.load_sessions()
    loaded = restarted_mgr.get_session("m-restart")
    assert loaded is not None
    assert loaded.pending_input is not None
    assert loaded.pending_input["request_id"] == "req-wait-1"
    assert loaded.pending_input["status"] == "deferred"
    assert loaded.awaiting_reply is True
    on_disk = json.loads((sessions_dir / "m-restart.json").read_text(encoding="utf-8"))
    assert on_disk["pending_input"]["status"] == "deferred"


def test_deferred_card_delivery_native_and_cli(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    _capture_events(monkeypatch)

    async def scenario():
        mgr = SessionManager()
        native = _make_main_session("m-native-def", runtime_kind="native")
        native.compiled_graph = object()
        native.status = "streaming"
        native.pending_input = {
            **_deferred_question("def-n1", "上线哪个环境？"),
            "options": [{"label": "预发", "description": ""}, {"label": "生产", "description": ""}],
        }
        native.awaiting_reply = True
        follow_up_calls: list[tuple[str, dict]] = []

        async def fake_apply_follow_up(command: str, data: dict) -> dict:
            follow_up_calls.append((command, dict(data)))
            return {"outcome": "queue", "follow_up_id": "fu_1", "message_id": "msg_1"}

        native.apply_follow_up_command = fake_apply_follow_up
        mgr.send_message_to_session = AsyncMock(side_effect=AssertionError("不能走 REST send_message_to_session"))
        mgr.register_main(native)

        res = await mgr.user_input_manager.submit_input(native, "def-n1", {"selected": [0], "text": "先看日志"})
        assert res == {"ok": True, "status": "answered"}
        assert native.pending_input is None and native.awaiting_reply is False
        await asyncio.sleep(0.02)
        assert follow_up_calls == [("message", {"content": "[回答「上线哪个环境？」] 预发；先看日志"})]

        cli = _make_main_session("m-cli-def", runtime_kind="cli_codex")
        cli.pending_input = {
            "request_id": "def-c1",
            "kind": "offer",
            "status": "deferred",
            "created_at": "2026-12-10T00:00:00+00:00",
            "title": "重构支付模块",
            "agent_type": "main",
            "workspace": "worktree",
        }
        cli_enqueued: list[tuple[str, dict]] = []

        async def fake_cli_enqueue(content: str, **kwargs):
            cli_enqueued.append((content, kwargs))
            return None

        cli.enqueue = fake_cli_enqueue
        mgr.register_main(cli)

        assert await mgr.user_input_manager.submit_input(cli, "def-c1", {"choice": "new"}) == {
            "ok": True, "status": "answered",
        }
        assert cli.pending_input is None
        await asyncio.sleep(0.02)
        assert cli_enqueued == [
            ("[回答「重构支付模块」] 新会话", {"priority": 0, "source": "human", "wait_reply": False})
        ]

        cli.pending_input = _deferred_question("def-c2", "跳过测试？")
        assert await mgr.user_input_manager.submit_input(cli, "def-c2", {"skip": True}) == {
            "ok": True, "status": "skipped",
        }
        assert cli.pending_input is None
        await asyncio.sleep(0.02)
        assert len(cli_enqueued) == 1

    asyncio.run(scenario())


def test_composer_human_message_prefixes_deferred_and_clears_awaiting_reply_but_agent_source_does_not(
    monkeypatch, tmp_path,
):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    events = _capture_events(monkeypatch)

    async def scenario():
        mgr = SessionManager()
        # 落点 1：原生主会话 apply_follow_up_command
        native = _make_main_session("m-fu-human", runtime_kind="native")
        native.compiled_graph = object()
        native._invocation_active = True
        native.status = "streaming"
        native.pending_input = _deferred_question("fu-def-1", "选哪种格式？")
        native.awaiting_reply = True
        mgr.register_main(native)

        outcome = await native.apply_follow_up_command("message", {"content": "用 YAML 吧", "client_ref": "ref-1"})
        assert outcome["outcome"] == "queue"
        assert native.pending_input is None and native.awaiting_reply is False
        assert native.follow_ups[-1]["content"] == "[回答「选哪种格式？」] 用 YAML 吧"
        assert any(
            ch == "events" and e["type"] == "user_input_resolved" and e["request_id"] == "fu-def-1"
            for ch, e in events
        )

        # 落点 3：enqueue(source="agent:...") 不清除 awaiting_reply、不了结 deferred
        cli = _make_main_session("m-cli-agent-src", runtime_kind="cli_codex")
        cli.attach_delegate_runtime(
            object(),
            host=SimpleNamespace(check_provider=lambda: None, check_available=lambda: None),
            tools=[],
            kind="cli_codex",
        )
        cli.pending_input = _deferred_question("cli-def-1", "还要继续吗？")
        cli.awaiting_reply = True
        mgr.register_main(cli)

        monkeypatch.setattr("src.session_runtime.activation.prepare_turn_entry", AsyncMock(return_value=cli))
        await cli.enqueue("子会话已完成", priority=1, source="agent:sub-9", wait_reply=False)
        assert cli.inbox.get_nowait().content == "子会话已完成"
        assert cli.pending_input is not None and cli.pending_input["request_id"] == "cli-def-1"
        assert cli.awaiting_reply is True

        # enqueue(source="human") 了结 deferred 并清除 awaiting_reply
        await cli.enqueue("继续", priority=0, source="human", wait_reply=False)
        assert cli.inbox.get_nowait().content == "[回答「还要继续吗？」] 继续"
        assert cli.pending_input is None and cli.awaiting_reply is False

        # 落点 2：send_message（WS _process_session_message 与 REST send_message_to_session）
        cli.pending_input = _deferred_question("cli-def-2", "发版版本号？")
        cli.awaiting_reply = True
        seen_invoke: list[str] = []

        async def fake_invoke(content, *args, **kwargs):
            seen_invoke.append(content)
            return "ok"

        cli.compiled_graph = object()
        cli._invoke_graph = fake_invoke
        await cli.send_message("就用 v2", source="human")
        assert seen_invoke == ["[回答「发版版本号？」] 就用 v2"]
        assert cli.pending_input is None and cli.awaiting_reply is False

    asyncio.run(scenario())


def test_input_api_errors_and_detail_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    _capture_events(monkeypatch)

    mgr = SessionManager()
    session = _make_main_session("m-api")
    session.pending_input = _deferred_question("req-q1", "单选测试？")
    session.awaiting_reply = True
    session.enqueue = AsyncMock(return_value=None)
    session.apply_follow_up_command = AsyncMock(return_value={"outcome": "started"})
    session.compiled_graph = object()
    mgr.register_main(session)

    app = FastAPI()
    app.include_router(api_router)
    app.state.session_manager = mgr
    app.state.user_input_manager = mgr.user_input_manager

    snapshot = _build_session_snapshot(session)
    assert snapshot["pending_input"]["request_id"] == "req-q1"
    assert snapshot["awaiting_reply"] is True

    with TestClient(app) as client:
        detail = client.get("/api/sessions/m-api")
        assert detail.status_code == 200
        assert detail.json()["pending_input"]["request_id"] == "req-q1"
        assert detail.json()["awaiting_reply"] is True

        assert client.post("/api/sessions/missing/input/req-q1", json={"selected": [0]}).json()["detail"]["code"] == "request_not_found"
        r404 = client.post("/api/sessions/m-api/input/unknown-req", json={"selected": [0]})
        assert r404.status_code == 404 and r404.json()["detail"]["code"] == "request_not_found"

        for bad_payload in ({}, {"selected": [], "text": "  "}, {"selected": [5]}, {"selected": [0, 1]}, {"selected": ["0"]}, {"skip": "yes"}):
            r422 = client.post("/api/sessions/m-api/input/req-q1", json=bad_payload)
            assert r422.status_code == 422 and r422.json()["detail"]["code"] == "invalid_answer"

        r200 = client.post("/api/sessions/m-api/input/req-q1", json={"selected": [1]})
        assert r200.status_code == 200 and r200.json() == {"ok": True, "status": "answered"}

        r409 = client.post("/api/sessions/m-api/input/req-q1", json={"selected": [0]})
        assert r409.status_code == 409 and r409.json()["detail"]["code"] == "request_closed"

        session.pending_input = {
            "request_id": "req-o1", "kind": "offer", "status": "deferred",
            "created_at": "2026-12-10T00:00:00+00:00", "title": "新功能",
            "agent_type": None, "workspace": "shared",
        }
        for bad_offer in ({}, {"choice": "other"}, {"text": "  "}, {"choice": "new", "text": "冲突"}):
            r422_o = client.post("/api/sessions/m-api/input/req-o1", json=bad_offer)
            assert r422_o.status_code == 422 and r422_o.json()["detail"]["code"] == "invalid_answer"
        r200_o = client.post("/api/sessions/m-api/input/req-o1", json={"text": "先列方案"})
        assert r200_o.status_code == 200 and r200_o.json() == {"ok": True, "status": "answered"}


def test_summary_derived_awaiting_input_and_check_sub_progress(monkeypatch, tmp_path):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", False)

    s = _make_main_session("m-sum")
    s.pending_input = _deferred_question("req-sum", "敏感大字段问题？")
    live_summary = s.get_summary()
    assert live_summary["status"] == "awaiting_input"
    assert live_summary["status_label"] == "等待回答"
    assert "pending_input" not in live_summary
    assert s.status == "running"

    meta_summary = SessionMetadata.from_data(s.to_dict()).to_summary()
    assert meta_summary["status"] == "awaiting_input"
    assert meta_summary["status_label"] == "等待回答"
    assert "pending_input" not in meta_summary

    s.pending_input = None
    s.awaiting_reply = True
    assert s.get_summary()["status"] == "awaiting_input"
    assert SessionMetadata.from_data(s.to_dict()).to_summary()["status"] == "awaiting_input"

    s.save()
    cold_mgr = SessionManager()
    cold_mgr.load_sessions(hot_runtime_scope="catalog")
    assert "m-sum" not in cold_mgr.sessions
    cold_item = next(x for x in cold_mgr.get_session_summaries() if x["session_id"] == "m-sum")
    assert cold_item["status"] == "awaiting_input"
    assert cold_item["status_label"] == "等待回答"
    assert "pending_input" not in cold_item

    async def scenario():
        mgr = SessionManager()
        origin = _make_main_session("origin-1")
        child = _make_main_session("child-1")
        child.origin_session_id = "origin-1"
        child.origin_depth = 1
        child._invocation_active = False
        child.pending_input = _deferred_question("req-c", "子任务提问？")
        mgr.register_main(origin)
        mgr.register_main(child)

        prog = await mgr.check_sub_progress(
            session_id="child-1", wait_for="terminal_or_attention",
            timeout_seconds=0.1, caller_session_id="origin-1",
        )
        assert prog["success"] is True
        assert prog["wait_outcome"] == "attention_required"
        assert prog["attention_required"] is True
        assert prog["terminal"] is False
        assert prog["sessions"][0]["status"] == "awaiting_input"
        assert prog["sessions"][0]["status_label"] == "等待回答"

    asyncio.run(scenario())


def test_deferred_turn_notification_native_and_cli_even_when_reply_empty(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr("src.config.CLI_SESSIONS_DIR", tmp_path / "cli-sessions")

    async def scenario():
        mgr = SessionManager()
        routed: list[tuple[str, str, str, str]] = []

        async def fake_route(from_session_id: str, to_session_id: str, content: str, *, kind: str = "message"):
            routed.append((from_session_id, to_session_id, content, kind))
            return {"success": True}

        mgr.route_message = fake_route

        native_child = _make_main_session("child-n", title="修复鉴权")
        native_child.origin_session_id = "origin-0"
        native_child._turn_deferred_input_question = "要保留旧 token 吗？"
        mgr.register_main(native_child)

        await native_child._route_unreported_native_text(
            "", reported_to_parent=False, reported_to_origin=False, source="agent:origin-0",
        )
        assert routed == [("child-n", "origin-0", "要保留旧 token 吗？", "awaiting_input")]

        routed.clear()
        native_child._turn_deferred_input_question = None
        await native_child._route_unreported_native_text(
            "   ", reported_to_parent=False, reported_to_origin=False, source="agent:origin-0",
        )
        assert len(routed) == 1
        assert routed[0][0] == "child-n"
        assert routed[0][1] == "origin-0"
        assert routed[0][3] == "failure"
        assert "本轮结束但没有输出" in routed[0][2]
        routed.clear()

        cli_child = _make_main_session("child-c", runtime_kind="cli_codex", title="重构缓存")
        cli_child.origin_session_id = "origin-0"
        cli_child._turn_deferred_input_question = "是否切换 Redis？"
        mgr.register_main(cli_child)
        host = SessionHost(cli_child, append_prompt="", workspace_path=str(tmp_path), session_manager=mgr)

        await host._route_unreported_text("", source="agent:origin-0")
        assert routed == [("child-c", "origin-0", "是否切换 Redis？", "awaiting_input")]

    asyncio.run(scenario())


def test_start_session_offer_and_argument_validation(monkeypatch, tmp_path):
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(config, "USER_INPUT_WAIT_SECONDS", 0.2)
    _capture_events(monkeypatch)

    async def scenario():
        mgr = SessionManager()
        session = _make_main_session("m-offer")
        mgr.register_main(session)
        _bind_context(session)
        start_tool = next(t for t in create_session_tools(mgr) if t.name == "start_session")

        # 1. offer 只需 title，选 "new"
        t1 = asyncio.create_task(
            start_tool.ainvoke({
                "initiation": "offer", "title": "拆分计费服务",
                "agent_type": "main", "workspace": "worktree",
            })
        )
        await asyncio.sleep(0.02)
        assert session.pending_input is not None and session.pending_input["kind"] == "offer"
        assert session.pending_input["title"] == "拆分计费服务"
        assert session.pending_input["agent_type"] == "main"
        assert session.pending_input["workspace"] == "worktree"
        await mgr.user_input_manager.submit_input(session, session.pending_input["request_id"], {"choice": "new"})
        assert json.loads(await t1) == {"answer": {"choice": "new"}}

        # 2. offer 选 "here"
        t2 = asyncio.create_task(start_tool.ainvoke({"initiation": "offer", "title": "小改动"}))
        await asyncio.sleep(0.02)
        await mgr.user_input_manager.submit_input(session, session.pending_input["request_id"], {"choice": "here"})
        assert json.loads(await t2) == {"answer": {"choice": "here"}}

        # 3. offer 打字作答
        t3 = asyncio.create_task(start_tool.ainvoke({"initiation": "offer", "title": "补文档"}))
        await asyncio.sleep(0.02)
        await mgr.user_input_manager.submit_input(session, session.pending_input["request_id"], {"text": "先列提纲"})
        assert json.loads(await t3) == {"answer": {"text": "先列提纲"}}

        # 4. offer 超时转 deferred
        assert json.loads(await start_tool.ainvoke({"initiation": "offer", "title": "超时选择卡"})) == {
            "status": "deferred", "message": DEFERRED_TOOL_MESSAGE,
        }
        assert session.pending_input is not None and session.pending_input["status"] == "deferred"
        session.pending_input = None

        # 5. 参数校验与建议接口
        assert "10 分钟" not in DEFERRED_TOOL_MESSAGE
        assert failure_identity(await start_tool.ainvoke({"initiation": "offer"})) == ("invalid_argument", "invalid_title")
        assert failure_identity(
            await start_tool.ainvoke({"initiation": "own_initiative", "title": "只有标题"})
        ) == ("invalid_argument", "missing_required_fields")
        assert failure_identity(
            await start_tool.ainvoke({"proposal_id": "prop-missing"})
        ) == ("not_found", "proposal_not_found")

        # 6. 非交互主会话调用 offer / own_initiative / proposal_id -> 拒绝
        wf_main = AgentSession(session_id="wf-main-1", session_type="main", runtime_scope="workflow")
        mgr.register_runtime_session(wf_main)
        _bind_context(wf_main)
        assert failure_identity(
            await start_tool.ainvoke({"initiation": "offer", "title": "t"})
        ) == ("permission_denied", "interactive_main_required")
        assert failure_identity(
            await start_tool.ainvoke({"initiation": "own_initiative", "title": "t", "prompt": "p"})
        ) == ("permission_denied", "interactive_main_required")
        assert failure_identity(
            await start_tool.ainvoke({"proposal_id": "prop-1"})
        ) == ("permission_denied", "interactive_main_required")

    asyncio.run(scenario())
