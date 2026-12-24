"""U4 失败回合旁路历史（failed_turns）与 retrying_failure_id 契约测试。"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from src import config
from src.agent import session as session_module
from src.agent import session_lifecycle
from src.agent.invocation_events import forward_stream_end
from src.agent.session import AgentSession
from src.cli_agent.session_factory import attach_session_runtime
from src.core.conversation_feed import build_conversation_snapshot
from src.extension_api import CliProviderError, TERMINAL_TAKEOVER, TURN_INTERRUPT
from src.session_runtime.availability import check_attachment
from src.web import api_session_routes
from src.web import event_bus as event_bus_module
from src.web import ws_handlers
from src.web.api_routes import router
from src.web.event_bus import EventBus
from tests._chat_stream_protocol_support import _EventGraph
from tests.conversation_feed_helpers import ScriptedAsyncModel
from tests.session_runtime_fixture import LocalAdapter, fixture_registry
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_session_checkpoint import install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel


def _make_native_session(session_id: str = "u4-main") -> AgentSession:
    session = AgentSession(
        session_type="main",
        agent_type="test",
        session_id=session_id,
    )

    async def no_save(*_args, **_kwargs):
        return None

    async def no_compress(*_args, **_kwargs):
        return None

    session.async_save = no_save
    session._check_and_compress_messages = no_compress
    return session


def _success_graph(session: AgentSession, user_text: str, reply_text: str) -> _EventGraph:
    final_messages = [
        *session.lc_messages,
        HumanMessage(content=user_text),
        AIMessage(content=reply_text),
    ]
    return _EventGraph([
        {
            "event": "on_chat_model_stream",
            "run_id": "model-run",
            "data": {"chunk": AIMessageChunk(content=reply_text)},
        },
        {
            "event": "on_chat_model_end",
            "run_id": "model-run",
            "data": {"output": final_messages[-1]},
        },
        {
            "event": "on_chain_end",
            "data": {"output": {"messages": final_messages}},
        },
    ])


def test_first_turn_failure_persists_in_failed_turns_after_next_success():
    async def scenario():
        session = _make_native_session()
        session.compiled_graph = _EventGraph(
            [],
            error=CliProviderError(
                "当前账号不能使用该模型",
                code="model_unavailable",
                status_code=404,
            ),
        )
        emitted: list[dict] = []

        async def capture(event: dict):
            emitted.append(deepcopy(event))

        with pytest.raises(CliProviderError):
            await session.send_message(
                "首轮提问",
                capture,
                attachments=[{"name": "a.txt", "absolute_path": "/tmp/a.txt"}],
            )

        assert len(session.failed_turns) == 1
        entry = session.failed_turns[0]
        assert set(entry.keys()) == {
            "failure_id",
            "after_message_id",
            "content",
            "attachments",
            "steers",
            "error",
            "failed_at",
        }
        assert entry["failure_id"] == session.failed_turn["failure_id"]
        assert entry["after_message_id"] is None
        assert entry["content"] == "首轮提问"
        assert entry["attachments"] == [{"name": "a.txt", "absolute_path": "/tmp/a.txt"}]
        assert entry["steers"] == []
        assert set(entry["error"].keys()) == {"code", "message", "occurred_at"}
        assert entry["error"]["code"] == "model_unavailable"
        assert isinstance(entry["failed_at"], str) and entry["failed_at"]
        assert session.record == []

        terminal_error = next(ev for ev in emitted if ev["type"] == "error")
        assert terminal_error["failed_turns"] == session.failed_turns

        # 再发一条新消息成功：failed_turn 清空，但 failed_turns 保留首轮失败输入
        session.compiled_graph = _success_graph(session, "第二轮新消息", "新回复")
        reply = await session.send_message("第二轮新消息", capture)
        assert reply == "新回复"
        assert session.failed_turn is None
        assert len(session.failed_turns) == 1
        assert session.failed_turns[0]["failure_id"] == entry["failure_id"]
        assert session.failed_turns[0]["after_message_id"] is None

    asyncio.run(scenario())


def test_middle_turn_failure_anchors_to_last_visible_message_id():
    async def scenario():
        session = _make_native_session()
        session.record = [
            {"id": "msg_00001", "type": "system_prompt", "content": "hidden"},
            {"id": "msg_00002", "type": "user", "content": "第一问"},
            {"id": "msg_00003", "type": "assistant", "content": "第一答"},
            {"id": "msg_00004", "type": "system_prompt", "content": "trailing hidden"},
        ]
        session.lc_messages = [
            HumanMessage(content="第一问"),
            AIMessage(content="第一答"),
        ]
        session._msg_counter = 4
        session.compiled_graph = _EventGraph([], error=RuntimeError("transient error"))

        with pytest.raises(RuntimeError):
            await session.send_message("中间轮失败输入")

        assert len(session.failed_turns) == 1
        assert session.failed_turns[0]["after_message_id"] == "msg_00003"
        assert session.failed_turns[0]["content"] == "中间轮失败输入"

    asyncio.run(scenario())


def test_retry_failure_replaces_entry_in_place_without_growing_list():
    async def scenario():
        session = _make_native_session()
        session.failed_turns = [
            {
                "failure_id": "older-1",
                "after_message_id": None,
                "content": "更早失败",
                "attachments": [],
                "steers": [],
                "error": None,
                "failed_at": "2026-12-14T00:00:00+00:00",
            },
        ]
        session.compiled_graph = _EventGraph([], error=RuntimeError("first fail"))
        with pytest.raises(RuntimeError):
            await session.send_message("待重试输入")

        assert len(session.failed_turns) == 2
        first_failure_id = session.failed_turn["failure_id"]
        assert session.failed_turns[1]["failure_id"] == first_failure_id

        # 立即重试再次失败：应在原索引 1 原位替换，长度仍为 2，failure_id 更新
        session.compiled_graph = _EventGraph([], error=RuntimeError("second fail"))
        with pytest.raises(RuntimeError):
            await session.retry_failed_turn(first_failure_id)

        assert len(session.failed_turns) == 2
        assert session.failed_turns[0]["failure_id"] == "older-1"
        second_failure_id = session.failed_turn["failure_id"]
        assert second_failure_id != first_failure_id
        assert session.failed_turns[1]["failure_id"] == second_failure_id
        assert session.failed_turns[1]["content"] == "待重试输入"
        assert session._retrying_failure_id is None

    asyncio.run(scenario())


def test_retry_success_removes_entry_while_pre_output_abort_keeps_entry():
    async def scenario():
        # 1. 重试成功 -> 移除对应条目
        session = _make_native_session()
        session.failed_turns = [
            {
                "failure_id": "keep-older",
                "after_message_id": None,
                "content": "旧失败",
                "attachments": [],
                "steers": [],
                "error": None,
                "failed_at": "2026-12-14T00:00:00+00:00",
            },
        ]
        session.compiled_graph = _EventGraph([], error=RuntimeError("fail once"))
        with pytest.raises(RuntimeError):
            await session.send_message("会重试成功的消息")

        retry_id = session.failed_turn["failure_id"]
        assert [item["failure_id"] for item in session.failed_turns] == ["keep-older", retry_id]

        session.compiled_graph = _success_graph(session, "会重试成功的消息", "重试成功")
        reply = await session.retry_failed_turn(retry_id)
        assert reply == "重试成功"
        assert session.failed_turn is None
        assert [item["failure_id"] for item in session.failed_turns] == ["keep-older"]
        assert session._retrying_failure_id is None

        # 2. 重试轮尚未产出就被停止（record 回退到 checkpoint）-> 保留条目，只清 failed_turn
        session2 = _make_native_session("u4-abort")
        session2.compiled_graph = _EventGraph([], error=RuntimeError("fail first"))
        with pytest.raises(RuntimeError):
            await session2.send_message("重试时立即停止")
        abort_retry_id = session2.failed_turn["failure_id"]
        assert len(session2.failed_turns) == 1

        class AbortBeforeOutputGraph:
            async def astream_events(self, *_args, **_kwargs):
                session2._abort_requested = True
                yield {
                    "event": "on_chat_model_start",
                    "run_id": "abort-run",
                    "data": {},
                }

        session2.compiled_graph = AbortBeforeOutputGraph()
        await session2.retry_failed_turn(abort_retry_id)
        assert session2.record == []
        assert session2.failed_turn is None
        assert len(session2.failed_turns) == 1
        assert session2.failed_turns[0]["failure_id"] == abort_retry_id
        assert session2._retrying_failure_id is None

    asyncio.run(scenario())


def test_stream_start_and_snapshot_carry_retrying_failure_id_during_active_stream():
    async def scenario():
        session = _make_native_session("u4-stream")
        bus = EventBus()
        session.compiled_graph = _EventGraph([], error=RuntimeError("initial fail"))
        with pytest.raises(RuntimeError):
            await session.send_message("需要重试")
        failure_id = session.failed_turn["failure_id"]

        captured_events: list[dict] = []
        mid_stream_snapshot: dict | None = None
        final_messages = [
            HumanMessage(content="需要重试"),
            AIMessage(content="重试完成"),
        ]

        class InspectMidStreamGraph:
            async def astream_events(self, *_args, **_kwargs):
                nonlocal mid_stream_snapshot
                mid_stream_snapshot = build_conversation_snapshot(session, sequencer=bus)
                yield {
                    "event": "on_chat_model_stream",
                    "run_id": "m1",
                    "data": {"chunk": AIMessageChunk(content="重试完成")},
                }
                yield {
                    "event": "on_chat_model_end",
                    "run_id": "m1",
                    "data": {"output": final_messages[-1]},
                }
                yield {
                    "event": "on_chain_end",
                    "data": {"output": {"messages": final_messages}},
                }

        orig_emit_chat = bus.emit_chat

        async def record_emit_chat(event: dict):
            payload = deepcopy(event)
            await orig_emit_chat(payload)
            captured_events.append(payload)

        async def no_emit_event(_event: dict):
            return None

        async def callback(event: dict):
            event = dict(event)
            event["session_id"] = session.session_id
            if event.get("type") == "stream_end":
                await forward_stream_end(bus, session.session_id, session, event)
                return
            await record_emit_chat(event)

        bus.emit_chat = record_emit_chat
        bus.emit_event = no_emit_event
        session.compiled_graph = InspectMidStreamGraph()
        await session.retry_failed_turn(failure_id, event_callback=callback)
        bus.emit_chat = orig_emit_chat

        stream_start = next(ev for ev in captured_events if ev["type"] == "stream_start")
        assert stream_start["retrying_failure_id"] == failure_id

        assert mid_stream_snapshot is not None
        assert mid_stream_snapshot["active_stream"] is not None
        assert mid_stream_snapshot["retrying_failure_id"] == failure_id
        assert len(mid_stream_snapshot["failed_turns"]) == 1
        assert mid_stream_snapshot["failed_turns"][0]["failure_id"] == failure_id

        chain_end = next(ev for ev in captured_events if ev["type"] == "chain_end")
        assert chain_end["failed_turns"] == []

        after_snapshot = build_conversation_snapshot(session, sequencer=bus)
        assert after_snapshot["active_stream"] is None
        assert after_snapshot["retrying_failure_id"] is None
        assert after_snapshot["failed_turns"] == []

    asyncio.run(scenario())


def test_forward_stream_end_during_retry_prunes_completed_and_keeps_unwritten_or_cancelled(monkeypatch):
    async def scenario():
        bus = EventBus()
        captured_chat: list[dict] = []
        orig_emit_chat = bus.emit_chat

        async def record_chat(event: dict):
            payload = deepcopy(event)
            await orig_emit_chat(payload)
            captured_chat.append(payload)

        async def noop_event(_event: dict):
            return None

        monkeypatch.setattr(bus, "emit_chat", record_chat)
        monkeypatch.setattr(bus, "emit_event", noop_event)
        monkeypatch.setattr(event_bus_module, "event_bus", bus)
        monkeypatch.setattr(ws_handlers, "event_bus", bus)

        # 1. 真实时序：stream_end 在 _invoke_graph_once_stream 返回前当场调用 forward_stream_end
        session = _make_native_session("u4-early-stream-end")
        session.failed_turns = [
            {
                "failure_id": "older-keep",
                "after_message_id": None,
                "content": "旧失败",
                "attachments": [],
                "steers": [],
                "error": None,
                "failed_at": "2026-12-14T00:00:00+00:00",
            },
        ]
        session.compiled_graph = _EventGraph([], error=RuntimeError("first fail"))
        with pytest.raises(RuntimeError):
            await session.send_message("重试这条")
        failure_id = session.failed_turn["failure_id"]
        assert [item["failure_id"] for item in session.failed_turns] == ["older-keep", failure_id]

        # 直接以 ws_handlers 回调调用 _invoke_graph_with_recovery，模拟 stream_end 在返回前立即触发 forward_stream_end
        retrying_id_at_stream_end: list[str | None] = []
        ws_callback = ws_handlers._make_stream_callback(session.session_id, session)

        async def spy_callback(event: dict):
            if event.get("type") == "stream_end":
                retrying_id_at_stream_end.append(session._retrying_failure_id)
            await ws_callback(event)

        session.compiled_graph = _success_graph(session, "重试这条", "重试成功")
        await session._invoke_graph_with_recovery(
            content="重试这条",
            event_callback=spy_callback,
            max_rounds=1,
            retry_attempt_count=2,
        )
        assert retrying_id_at_stream_end == [failure_id]
        chain_end = next(ev for ev in captured_chat if ev["type"] == "chain_end")
        assert [item["failure_id"] for item in chain_end["failed_turns"]] == ["older-keep"]
        assert [item["failure_id"] for item in session.failed_turns] == ["older-keep"]
        assert session._retrying_failure_id is None
        assert session._retry_record_baseline is None

        # 2. 未产出即停止的重试轮：chain_end 中仍保留该条
        captured_chat.clear()
        session2 = _make_native_session("u4-abort-chain-end")
        session2.compiled_graph = _EventGraph([], error=RuntimeError("fail once"))
        with pytest.raises(RuntimeError):
            await session2.send_message("停止前重试")
        abort_id = session2.failed_turn["failure_id"]

        class AbortBeforeOutputGraph:
            async def astream_events(self, *_args, **_kwargs):
                session2._abort_requested = True
                yield {"event": "on_chat_model_start", "run_id": "abort-run", "data": {}}

        session2.compiled_graph = AbortBeforeOutputGraph()
        await session2.retry_failed_turn(
            abort_id,
            event_callback=ws_handlers._make_stream_callback(session2.session_id, session2),
        )
        abort_chain_end = next(ev for ev in captured_chat if ev["type"] == "chain_end")
        assert abort_chain_end["outcome"] == "cancelled"
        assert [item["failure_id"] for item in abort_chain_end["failed_turns"]] == [abort_id]
        assert session2.failed_turn is None

        # 3. forward_stream_end 保护条件：outcome 非 completed 或 record 未增长时保持现状
        captured_chat.clear()
        session3 = _make_native_session("u4-guard")
        session3.failed_turns = [
            {
                "failure_id": "keep-id",
                "after_message_id": None,
                "content": "原输入",
                "attachments": [],
                "steers": [],
                "error": None,
                "failed_at": "2026-12-14T00:00:00+00:00",
            },
        ]
        session3._retrying_failure_id = "keep-id"
        session3._retry_record_baseline = 0
        await forward_stream_end(bus, session3.session_id, session3, {"outcome": "completed"})
        assert [item["failure_id"] for item in captured_chat[-1]["failed_turns"]] == ["keep-id"]

        session3.record = [{"id": "msg_00001", "type": "user", "content": "原输入"}]
        for blocked_outcome in ("cancelled", "failed"):
            captured_chat.clear()
            await forward_stream_end(bus, session3.session_id, session3, {"outcome": blocked_outcome})
            assert [item["failure_id"] for item in captured_chat[-1]["failed_turns"]] == ["keep-id"]

    asyncio.run(scenario())


def test_snapshot_detail_chain_end_terminal_error_and_compress_carry_failed_turns(monkeypatch, tmp_path):
    async def scenario():
        bus = EventBus()
        captured_chat: list[dict] = []
        orig_emit_chat = bus.emit_chat

        async def record_chat(event: dict):
            payload = deepcopy(event)
            await orig_emit_chat(payload)
            captured_chat.append(payload)

        async def noop_event(_event: dict):
            return None

        monkeypatch.setattr(bus, "emit_chat", record_chat)
        monkeypatch.setattr(bus, "emit_event", noop_event)
        monkeypatch.setattr(event_bus_module, "event_bus", bus)
        monkeypatch.setattr(api_session_routes, "event_bus", bus)
        monkeypatch.setattr(ws_handlers, "event_bus", bus)
        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
        monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", False)
        for mod in (session_module, session_lifecycle):
            monkeypatch.setattr(mod, "SESSIONS_DIR", tmp_path)

        model = ScriptedModel(responses=[AIMessage(content="ok")])
        manager = prepare_manager(monkeypatch, model, [])
        session = _make_native_session("u4-delivery")
        session.record = [
            {"id": "msg_00001", "type": "user", "content": "hi"},
            {"id": "msg_00002", "type": "assistant", "content": "hello"},
        ]
        session.lc_messages = [HumanMessage(content="hi"), AIMessage(content="hello")]
        session._msg_counter = 2
        session.compiled_graph = _EventGraph([], error=RuntimeError("boom"))
        manager.sessions[session.session_id] = session

        callback = ws_handlers._make_stream_callback(session.session_id, session)
        with pytest.raises(RuntimeError):
            await session.send_message("会失败的消息", event_callback=callback)

        terminal_error = next(ev for ev in captured_chat if ev["type"] == "error" and ev.get("terminal"))
        chain_end = next(ev for ev in captured_chat if ev["type"] == "chain_end")
        assert len(session.failed_turns) == 1
        assert terminal_error["failed_turns"] == session.failed_turns
        assert chain_end["failed_turns"] == session.failed_turns

        snapshot = build_conversation_snapshot(session, sequencer=bus)
        assert snapshot["failed_turns"] == session.failed_turns
        assert snapshot["retrying_failure_id"] is None

        app = FastAPI()
        app.include_router(router)
        app.state.session_manager = manager

        async def fake_compress():
            return {"success": True, "message": "压缩完成"}

        session.compress = fake_compress

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
            detail_resp = await http.get(f"/api/sessions/{session.session_id}")
            assert detail_resp.status_code == 200
            detail = detail_resp.json()
            assert detail["failed_turns"] == session.failed_turns
            assert detail["retrying_failure_id"] is None

            # 模拟活动重试中详情页读取 retrying_failure_id
            session._retrying_failure_id = session.failed_turns[0]["failure_id"]
            detail_retrying = (await http.get(f"/api/sessions/{session.session_id}")).json()
            assert detail_retrying["retrying_failure_id"] == session.failed_turns[0]["failure_id"]
            session._retrying_failure_id = None

            captured_chat.clear()
            compress_resp = await http.post(f"/api/sessions/{session.session_id}/compress")
            assert compress_resp.status_code == 200

        compress_chain_end = next(ev for ev in captured_chat if ev["type"] == "chain_end")
        assert compress_chain_end["failed_turns"] == session.failed_turns

    asyncio.run(scenario())


def test_to_dict_from_dict_roundtrip_legacy_and_malformed_entries():
    session = AgentSession(session_type="main", agent_type="test", session_id="u4-serde")
    session.failed_turns = [
        {
            "failure_id": "f-1",
            "after_message_id": None,
            "content": "首轮失败",
            "attachments": [{"name": "a.txt", "absolute_path": "/tmp/a.txt"}],
            "steers": [
                {"message_id": "msg_00005", "content": "补一句", "attachments": []},
            ],
            "error": {
                "code": "service_unavailable",
                "message": "服务暂不可用",
                "occurred_at": "2026-12-14T01:00:00+00:00",
            },
            "failed_at": "2026-12-14T01:00:00+00:00",
        },
        {
            "failure_id": "f-2",
            "after_message_id": "msg_00002",
            "content": "中间失败",
            "attachments": [],
            "steers": [],
            "error": None,
            "failed_at": "2026-12-14T02:00:00+00:00",
        },
    ]
    session._retrying_failure_id = "f-2"

    data = session.to_dict()
    assert "failed_turns" in data
    assert "_retrying_failure_id" not in data
    assert "retrying_failure_id" not in data

    restored = AgentSession.from_dict(data)
    assert restored.failed_turns == session.failed_turns
    assert restored._retrying_failure_id is None

    # 旧数据无 failed_turns 字段 -> []
    legacy_data = deepcopy(data)
    legacy_data.pop("failed_turns", None)
    legacy_restored = AgentSession.from_dict(legacy_data)
    assert legacy_restored.failed_turns == []

    # 坏条目丢弃，其余字段按类型兜底
    corrupted_data = deepcopy(legacy_data)
    corrupted_data["failed_turns"] = [
        "not-a-dict",
        {"failure_id": "", "content": "empty id"},
        {"failure_id": 123, "content": "numeric id"},
        {"failure_id": "missing-content"},
        {"failure_id": "non-str-content", "content": ["bad"]},
        {
            "failure_id": "good-with-fallbacks",
            "after_message_id": 42,
            "content": "保留这条",
            "attachments": "bad-attachments",
            "steers": [
                "bad-steer",
                {"message_id": 99, "content": "有效插话", "attachments": "bad"},
                {"message_id": "msg_10", "content": 123},
            ],
            "error": {"code": "rate_limited", "message": 999, "occurred_at": None, "extra": "ignored"},
            "failed_at": 12345,
        },
    ]
    cleaned = AgentSession.from_dict(corrupted_data)
    assert cleaned.failed_turns == [
        {
            "failure_id": "good-with-fallbacks",
            "after_message_id": None,
            "content": "保留这条",
            "attachments": [],
            "steers": [
                {"message_id": None, "content": "有效插话", "attachments": []},
            ],
            "error": {"code": "rate_limited", "message": None, "occurred_at": None},
            "failed_at": "",
        },
    ]


def test_rewind_prunes_crossed_anchors_and_fork_drops_failed_turns(monkeypatch, tmp_path):
    async def scenario():
        bus = EventBus()
        monkeypatch.setattr(event_bus_module, "event_bus", bus)
        monkeypatch.setattr(ws_handlers, "event_bus", bus)
        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
        monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", False)
        for mod in (session_module, session_lifecycle):
            monkeypatch.setattr(mod, "SESSIONS_DIR", tmp_path)
        monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
        monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_op)

        model = ScriptedModel(responses=[AIMessage(content="reply")])
        manager = prepare_manager(monkeypatch, model, [])
        monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **kwargs: model)

        session = AgentSession(
            session_id="u4-history",
            task_description="历史测试",
            agent_type="test",
            session_type="main",
            runtime_scope="interactive",
            workspace_path=str(tmp_path),
        )
        session.record = [
            {"id": "msg_00001", "type": "user", "content": "第一问"},
            {"id": "msg_00002", "type": "assistant", "content": "第一答"},
            {"id": "msg_00003", "type": "user", "content": "第二问"},
            {"id": "msg_00004", "type": "assistant", "content": "第二答"},
        ]
        session._msg_counter = 4
        session._restore_lc_from_record()
        session.failed_turns = [
            {
                "failure_id": "before-first",
                "after_message_id": None,
                "content": "首轮前失败",
                "attachments": [],
                "steers": [],
                "error": None,
                "failed_at": "2026-12-14T00:00:00+00:00",
            },
            {
                "failure_id": "after-first",
                "after_message_id": "msg_00002",
                "content": "第一答后失败",
                "attachments": [],
                "steers": [],
                "error": None,
                "failed_at": "2026-12-14T00:01:00+00:00",
            },
            {
                "failure_id": "after-second",
                "after_message_id": "msg_00004",
                "content": "第二答后失败",
                "attachments": [],
                "steers": [],
                "error": None,
                "failed_at": "2026-12-14T00:02:00+00:00",
            },
        ]
        session._checkpoint_manager = manager
        manager.sessions[session.session_id] = session
        session.save()

        # 1. 分叉新会话不带入 failed_turns，原会话不受影响
        fork_result = await manager.fork_main_history("u4-history", "msg_00004", through_answer=True)
        assert fork_result["success"] is True
        forked = manager.get_session(fork_result["session_id"])
        assert forked is not None
        assert forked.failed_turns == []
        assert len(session.failed_turns) == 3

        # 2. 回退到第二轮（保留 msg_00001, msg_00002）：删除 after-second，保留 before-first 和 after-first
        await session.rewind_history("msg_00003")
        assert [item["failure_id"] for item in session.failed_turns] == ["before-first", "after-first"]

        # 3. 回退到最开头（msg_00001，record 为空）：连同 after_message_id=None 一并删除
        await session.rewind_history("msg_00001")
        assert session.failed_turns == []

    asyncio.run(scenario())


def test_failed_turns_capped_at_20_dropping_oldest():
    async def scenario():
        session = _make_native_session("u4-cap")
        session.compiled_graph = _EventGraph([], error=RuntimeError("fail"))
        for idx in range(25):
            with pytest.raises(RuntimeError):
                await session.send_message(f"失败消息-{idx}")

        assert len(session.failed_turns) == 20
        assert [item["content"] for item in session.failed_turns] == [
            f"失败消息-{idx}" for idx in range(5, 25)
        ]

    asyncio.run(scenario())


def test_checkpoint_sub_and_workflow_sessions_do_not_populate_failed_turns(monkeypatch, tmp_path):
    async def scenario():
        # Sub session
        sub = AgentSession(session_type="sub", parent_id="main-1", agent_type="test")
        sub.compiled_graph = _EventGraph([], error=RuntimeError("sub fail"))

        async def no_save(*_args, **_kwargs):
            return None

        async def no_compress(*_args, **_kwargs):
            return None

        sub.async_save = no_save
        sub._check_and_compress_messages = no_compress
        with pytest.raises(RuntimeError):
            await sub.send_message("sub input")
        assert sub.failed_turns == []

        # Workflow main session
        wf = AgentSession(session_type="main", agent_type="test", runtime_scope="workflow")
        wf.compiled_graph = _EventGraph([], error=RuntimeError("wf fail"))
        wf.async_save = no_save
        wf._check_and_compress_messages = no_compress
        with pytest.raises(RuntimeError):
            await wf.send_message("wf input")
        assert wf.failed_turns == []

        # Checkpointed interactive main session
        from src.core.model_step_retry import ModelStepRetryPolicy, override_model_retry_runtime
        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True)
        monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
        async with native_saver("sqlite", tmp_path) as saver:
            install_saver(monkeypatch, saver)
            cp = AgentSession(session_type="main", agent_type="test", session_id="u4-cp")
            cp.setup_graph(ScriptedAsyncModel(steps=[RuntimeError("cp fail")]), [])
            cp._check_and_compress_messages = no_compress
            with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
                with pytest.raises(RuntimeError):
                    await cp.send_message("cp input")
            assert cp.failed_turns == []

    asyncio.run(scenario())


def test_cli_runtime_first_turn_failure_does_not_trigger_missing_external_id_check(monkeypatch, tmp_path):
    async def scenario():
        monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
        monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
        monkeypatch.setattr(config, "CLI_AGENT_IDLE_UNLOAD_SECONDS", 0)
        monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", True)

        binary = tmp_path / "fixture-cli"
        binary.touch(mode=0o700)
        provider = {
            "provider_type": "cli_agent",
            "cli": "fixture",
            "models": ["fixture-model"],
            "cli_path": str(binary),
        }
        monkeypatch.setattr(
            "src.core.model_manager.get_model_manager",
            lambda: SimpleNamespace(get_provider=lambda key: provider if key == "fixture" else None),
        )

        class FailFirstTurnAdapter(LocalAdapter):
            async def run_turn(self, content):
                # 尚未获得 external_session_id 就失败（如 modelNotFound）
                raise CliProviderError(
                    "The model is not supported",
                    code="model_unavailable",
                    status_code=404,
                )

        registry = fixture_registry(
            adapter=FailFirstTurnAdapter,
            capabilities={TERMINAL_TAKEOVER, TURN_INTERRUPT},
            takeover=lambda external_id, cwd, _provider: {"external_id": external_id, "cwd": cwd},
        )
        session = AgentSession(
            session_type="main",
            agent_type="main",
            workspace_path=str(tmp_path),
            system_prompt="CLI PROMPT",
        )
        manager = SimpleNamespace(
            _extension_manager=SimpleNamespace(session_runtime_registry=registry),
        )
        await attach_session_runtime(
            manager,
            session,
            agent_def=SimpleNamespace(description="BRIEF", max_turns=5),
            runtime_kind="cli_fixture",
            model_id="fixture:fixture-model",
            model_params={},
            tools=[],
        )

        with pytest.raises(CliProviderError):
            await session.send_message("首轮 CLI 请求")

        assert session.record == []
        assert session.external_session_id is None
        assert len(session.failed_turns) == 1
        assert session.failed_turns[0]["after_message_id"] is None
        assert session.failed_turns[0]["content"] == "首轮 CLI 请求"

        # 关键校验：availability.check_attachment 不会误判“会话已有对话记录，但缺少外部会话 ID”
        entry, resolved_provider, model_name, workspace = check_attachment(session, registry)
        assert entry.declaration.kind == "cli_fixture"
        assert resolved_provider["cli"] == "fixture"
        assert model_name == "fixture-model"
        assert workspace == tmp_path.resolve()

    asyncio.run(scenario())


def test_rewind_failure_restores_failed_turns_and_system_prompt_prefix_prunes_none_anchor(monkeypatch, tmp_path):
    async def scenario():
        bus = EventBus()
        monkeypatch.setattr(event_bus_module, "event_bus", bus)
        monkeypatch.setattr(ws_handlers, "event_bus", bus)
        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
        monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", False)
        for mod in (session_module, session_lifecycle):
            monkeypatch.setattr(mod, "SESSIONS_DIR", tmp_path)

        session = AgentSession(
            session_id="u4-rewind-rollback",
            task_description="回退回滚测试",
            agent_type="test",
            session_type="main",
            runtime_scope="interactive",
            workspace_path=str(tmp_path),
        )
        session.record = [
            {"id": "msg_00001", "type": "system_prompt", "content": "sys"},
            {"id": "msg_00002", "type": "user", "content": "第一问"},
            {"id": "msg_00003", "type": "assistant", "content": "第一答"},
        ]
        session._msg_counter = 3
        session._restore_lc_from_record()
        original_failed_turns = [
            {
                "failure_id": "f-before",
                "after_message_id": None,
                "content": "首轮前失败",
                "attachments": [],
                "steers": [],
                "error": None,
                "failed_at": "2026-12-14T00:00:00+00:00",
            },
            {
                "failure_id": "f-after",
                "after_message_id": "msg_00003",
                "content": "第一答后失败",
                "attachments": [],
                "steers": [],
                "error": None,
                "failed_at": "2026-12-14T00:01:00+00:00",
            },
        ]
        session.failed_turns = deepcopy(original_failed_turns)
        session.save()

        # 模拟持久化失败：事务回滚应恢复 failed_turns
        real_save = session.save

        def fail_save():
            raise OSError("disk full")

        session.save = fail_save
        with pytest.raises(Exception):
            await session.rewind_history("msg_00002")
        assert session.failed_turns == original_failed_turns

        # 恢复正常保存后回退到 msg_00002（仅剩不可见的 system_prompt）：所有 failed_turns（含 None 锚点）都被删除
        session.save = real_save
        await session.rewind_history("msg_00002")
        assert session.failed_turns == []

    asyncio.run(scenario())


def test_cli_runtime_retry_stream_start_carries_retrying_failure_id(monkeypatch, tmp_path):
    async def scenario():
        monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path / "sessions")
        monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
        monkeypatch.setattr(config, "CLI_AGENT_IDLE_UNLOAD_SECONDS", 0)
        monkeypatch.setattr(config, "CLI_AGENT_SESSIONS_ENABLED", True)

        binary = tmp_path / "fixture-cli"
        binary.touch(mode=0o700)
        provider = {
            "provider_type": "cli_agent",
            "cli": "fixture",
            "models": ["fixture-model"],
            "cli_path": str(binary),
        }
        monkeypatch.setattr(
            "src.core.model_manager.get_model_manager",
            lambda: SimpleNamespace(get_provider=lambda key: provider if key == "fixture" else None),
        )

        attempts = {"count": 0}

        class FailOnceThenSucceedAdapter(LocalAdapter):
            async def run_turn(self, content):
                attempts["count"] += 1
                if attempts["count"] == 1:
                    raise RuntimeError("temporary cli failure")
                await self.host.remember_external_session_id("ext-cli-1")
                await self.host.append_projection({"type": "assistant", "content": "CLI 回复"})
                return "CLI 回复"

        registry = fixture_registry(
            adapter=FailOnceThenSucceedAdapter,
            capabilities={TERMINAL_TAKEOVER, TURN_INTERRUPT},
            takeover=lambda external_id, cwd, _provider: {"external_id": external_id, "cwd": cwd},
        )
        session = AgentSession(
            session_type="main",
            agent_type="main",
            workspace_path=str(tmp_path),
            system_prompt="CLI PROMPT",
        )
        manager = SimpleNamespace(
            _extension_manager=SimpleNamespace(session_runtime_registry=registry),
        )
        await attach_session_runtime(
            manager,
            session,
            agent_def=SimpleNamespace(description="BRIEF", max_turns=5),
            runtime_kind="cli_fixture",
            model_id="fixture:fixture-model",
            model_params={},
            tools=[],
        )

        with pytest.raises(RuntimeError):
            await session.send_message("CLI 首轮")
        failure_id = session.failed_turn["failure_id"]
        assert len(session.failed_turns) == 1

        retry_events: list[dict] = []

        async def collect(ev: dict):
            retry_events.append(deepcopy(ev))

        reply = await session.retry_failed_turn(failure_id, event_callback=collect)
        assert reply == "CLI 回复"
        stream_start = next(ev for ev in retry_events if ev["type"] == "stream_start")
        assert stream_start["retrying_failure_id"] == failure_id
        assert session.failed_turns == []
        assert session._retrying_failure_id is None

    asyncio.run(scenario())
