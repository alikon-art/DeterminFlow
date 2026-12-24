"""失败标记 turn_failures：记录条件、三处下发、恢复删除、放弃保留、回退与分叉。"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timedelta
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from openai import ContentFilterFinishReasonError

from src import config
from src.agent import session as session_module
from src.agent import session_lifecycle
from src.agent.input_receipt import InputNotReceivedError
from src.agent.invocation_events import forward_stream_end
from src.agent.session import AgentSession
from src.agent.session_history import stored_message_high_water
from src.agent.session_state import parse_turn_failures
from src.core.conversation_feed import ConversationSequencer, build_conversation_snapshot
from src.core.model_step_retry import ModelStepRetryPolicy, override_model_retry_runtime
from src.core.tool_resolution import pending_tool_resolution
from src.web import event_bus as event_bus_module
from src.web import ws_handlers
from src.web.event_bus import EventBus
from tests._chat_stream_protocol_support import _EventGraph
from tests.conversation_feed_helpers import (
    ScriptedAsyncModel,
    SessionDriver,
    install_sqlite_checkpoint,
    isolate_sessions_dir,
    sqlite_checkpoint_saver,
)
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_session_checkpoint import install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel

MARKER_KEYS = {"failure_id", "message_id", "error", "tool_started", "failed_at"}


@pytest.fixture(autouse=True)
def _cleanup_persistence():
    persistence = session_module._persistence_manager
    previous = persistence._sessions.copy()
    yield
    for sid, sess in list(persistence._sessions.items()):
        if previous.get(sid) is not sess:
            persistence.unregister(sid)


class _CaptureBus:
    def __init__(self):
        self.chat: list[dict] = []
        self.events: list[dict] = []

    async def emit_chat(self, event: dict) -> None:
        self.chat.append(deepcopy(event))

    async def emit_event(self, event: dict) -> None:
        self.events.append(deepcopy(event))


async def _feed_call(driver, call) -> tuple[list[dict[str, Any]], BaseException | None]:
    """Run one session call; return its events up to chain_end and its error."""
    start = len(driver.events)
    error: BaseException | None = None
    with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
        try:
            await call()
        except Exception as exc:  # the caller asserts the expected failure
            error = exc
    events = driver.events[start:]
    assert events[-1]["type"] == "chain_end"
    return events, error


def _one(events: list[dict[str, Any]], event_type: str) -> dict[str, Any]:
    matches = [event for event in events if event.get("type") == event_type]
    assert len(matches) == 1, [event.get("type") for event in events]
    return matches[0]


def _user_id(messages: list[dict[str, Any]], content: str) -> str:
    return next(m["id"] for m in messages if m.get("type") == "user" and m.get("content") == content)


def _assert_marker_shape(marker: dict[str, Any]) -> None:
    assert set(marker) == MARKER_KEYS
    assert re.fullmatch(r"[0-9a-f]{32}", marker["failure_id"])
    failed_at = datetime.fromisoformat(marker["failed_at"])
    assert failed_at.utcoffset() == timedelta(0)


async def _checkpointed(monkeypatch, tmp_path: Path, steps: list[Any], *, tools=None):
    model = ScriptedAsyncModel(steps=steps)
    isolate_sessions_dir(monkeypatch, tmp_path)
    session = AgentSession(session_type="main", agent_type="test")
    session.setup_graph(model, list(tools or []))
    return SessionDriver(session), session.session_id, model


# ============ 检查点会话：三处下发、没有 failed_turns ============


def test_checkpoint_failure_marks_kept_message_in_error_chain_end_and_snapshot(monkeypatch, tmp_path):
    async def scenario():
        async with sqlite_checkpoint_saver(tmp_path) as saver:
            install_sqlite_checkpoint(monkeypatch, saver)
            driver, sid, _model = await _checkpointed(monkeypatch, tmp_path, [RuntimeError("boom")])
            events, error = await _feed_call(driver, lambda: driver.invoke("will fail"))
            assert isinstance(error, RuntimeError)

            types = [event["type"] for event in events]
            assert types.index("error") < types.index("stream_end") < types.index("chain_end")
            terminal = _one(events, "error")
            chain_end = _one(events, "chain_end")
            message_id = _user_id(terminal["messages"], "will fail")

            [marker] = terminal["turn_failures"]
            _assert_marker_shape(marker)
            assert marker["message_id"] == message_id
            assert marker["tool_started"] is False
            assert terminal["code"] == "session_failed"
            assert marker["error"] == {"code": terminal["code"], "message": terminal["message"]}
            assert "failed_turns" not in terminal and "failed_turn" not in terminal
            assert "turn_failures" not in _one(events, "stream_end")
            assert chain_end["turn_failures"] == [marker]
            assert chain_end["failed_turns"] == []

            snapshot = driver.snapshot()
            assert snapshot["turn_failures"] == [marker]
            assert snapshot["failed_turns"] == []
            assert _user_id(snapshot["messages"], "will fail") == message_id

            loaded = AgentSession.load(sid)
            assert loaded.turn_failures == [marker]
            assert loaded.failed_turns == []

    asyncio.run(scenario())


def test_failure_after_kept_tool_step_reports_tool_started(monkeypatch, tmp_path):
    async def scenario():
        async with sqlite_checkpoint_saver(tmp_path) as saver:
            install_sqlite_checkpoint(monkeypatch, saver)

            async def lookup(page: int) -> str:
                return f"page {page}"

            tool = StructuredTool.from_function(coroutine=lookup, name="lookup", description="Lookup")
            steps = [
                AIMessage(content="查询中", tool_calls=[{"id": "call-1", "name": "lookup", "args": {"page": 1}}]),
                RuntimeError("second model call fails"),
            ]
            driver, sid, _model = await _checkpointed(monkeypatch, tmp_path, steps, tools=[tool])
            events, error = await _feed_call(driver, lambda: driver.invoke("查第一页"))
            assert isinstance(error, RuntimeError)
            terminal = _one(events, "error")
            [marker] = terminal["turn_failures"]
            assert marker["tool_started"] is True
            assert marker["message_id"] == _user_id(terminal["messages"], "查第一页")
            assert [m["type"] for m in terminal["messages"]] == ["user", "assistant", "tool"]

    asyncio.run(scenario())


# ============ 未开检查点的交互主会话：只有 failed_turns ============


def test_interactive_main_without_checkpoint_keeps_only_failed_turns(monkeypatch):
    async def scenario():
        session = AgentSession(session_type="main", agent_type="test", session_id="aic070-main")
        session.async_save = no_op
        session._check_and_compress_messages = no_op
        session.compiled_graph = _EventGraph([], error=RuntimeError("provider down"))
        emitted: list[dict] = []

        async def capture(event: dict):
            emitted.append(deepcopy(event))

        with pytest.raises(RuntimeError):
            await session.send_message("第一问", capture)

        assert len(session.failed_turns) == 1
        assert session.turn_failures == []
        terminal = next(event for event in emitted if event["type"] == "error")
        assert terminal["failed_turns"] == session.failed_turns
        assert "turn_failures" not in terminal

        snapshot = build_conversation_snapshot(session, sequencer=ConversationSequencer())
        assert snapshot["turn_failures"] == []
        assert len(snapshot["failed_turns"]) == 1

        bus = _CaptureBus()
        await forward_stream_end(bus, session.session_id, session, {"type": "stream_end", "outcome": "failed"})
        chain_end = next(event for event in bus.chat if event["type"] == "chain_end")
        assert chain_end["turn_failures"] == []
        assert len(chain_end["failed_turns"]) == 1

    asyncio.run(scenario())


def test_checkpointed_interactive_main_failure_is_marked_by_the_outer_scope(monkeypatch, tmp_path):
    async def scenario():
        monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
        async with native_saver("sqlite", tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = AgentSession(session_type="main", agent_type="test", session_id="cp-main")
            session.setup_graph(ScriptedAsyncModel(steps=[RuntimeError("cp fail")]), [])
            session._check_and_compress_messages = no_op
            emitted: list[dict] = []

            async def capture(event: dict):
                emitted.append(deepcopy(event))

            with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
                with pytest.raises(RuntimeError):
                    await session.send_message("检查点主会话", capture)

            assert session.failed_turns == []
            [marker] = session.turn_failures
            _assert_marker_shape(marker)
            assert marker["message_id"] == _user_id(session.record, "检查点主会话")
            terminals = [event for event in emitted if event["type"] == "error"]
            assert len(terminals) == 1
            assert terminals[0]["turn_failures"] == [marker]
            assert "failed_turns" not in terminals[0]

            assert build_conversation_snapshot(session, sequencer=ConversationSequencer())["turn_failures"] == [marker]
            bus = _CaptureBus()
            await forward_stream_end(bus, session.session_id, session, {"type": "stream_end", "outcome": "failed"})
            chain_end = next(event for event in bus.chat if event["type"] == "chain_end")
            assert chain_end["turn_failures"] == [marker]

    asyncio.run(scenario())


# ============ 内容过滤 ============


def test_content_filter_interrupt_records_no_marker(monkeypatch, tmp_path):
    async def scenario():
        async with sqlite_checkpoint_saver(tmp_path) as saver:
            install_sqlite_checkpoint(monkeypatch, saver)
            driver, sid, _model = await _checkpointed(
                monkeypatch, tmp_path, [ContentFilterFinishReasonError()],
            )
            events, error = await _feed_call(driver, lambda: driver.invoke("被过滤"))
            assert error is None
            assert not [event for event in events if event["type"] == "error"]
            assert _one(events, "stream_end")["outcome"] == "failed"
            assert _one(events, "chain_end")["turn_failures"] == []
            assert driver.snapshot()["turn_failures"] == []

    asyncio.run(scenario())


# ============ 恢复、放弃与替换 ============


def test_resume_success_drops_marker_before_chain_end_and_snapshot(monkeypatch, tmp_path):
    async def scenario():
        async with sqlite_checkpoint_saver(tmp_path) as saver:
            install_sqlite_checkpoint(monkeypatch, saver)
            driver, sid, _model = await _checkpointed(
                monkeypatch, tmp_path, [RuntimeError("boom"), AIMessage(content="恢复后的回答")],
            )
            failed, error = await _feed_call(driver, lambda: driver.invoke("will fail"))
            assert isinstance(error, RuntimeError)
            [marker] = _one(failed, "error")["turn_failures"]

            resumed, error = await _feed_call(
                driver, lambda: driver.resume_checkpoint(),
            )
            assert error is None
            chain_end = _one(resumed, "chain_end")
            assert chain_end["outcome"] == "completed"
            assert chain_end["turn_failures"] == []
            assert _user_id(chain_end["messages"], "will fail") == marker["message_id"]
            assert driver.snapshot()["turn_failures"] == []
            assert AgentSession.load(sid).turn_failures == []

    asyncio.run(scenario())


def test_resume_interrupted_by_content_filter_keeps_the_marker(monkeypatch, tmp_path):
    async def scenario():
        async with sqlite_checkpoint_saver(tmp_path) as saver:
            install_sqlite_checkpoint(monkeypatch, saver)
            driver, sid, _model = await _checkpointed(
                monkeypatch, tmp_path, [RuntimeError("boom"), ContentFilterFinishReasonError()],
            )
            failed, error = await _feed_call(driver, lambda: driver.invoke("will fail"))
            assert isinstance(error, RuntimeError)
            [marker] = _one(failed, "error")["turn_failures"]

            resumed, error = await _feed_call(
                driver, lambda: driver.resume_checkpoint(),
            )
            assert error is None
            assert _one(resumed, "stream_end")["outcome"] == "failed"
            assert _one(resumed, "chain_end")["turn_failures"] == [marker]
            assert AgentSession.load(sid).turn_failures == [marker]

    asyncio.run(scenario())


def test_abandon_keeps_markers_and_resume_failure_replaces_only_its_own(monkeypatch, tmp_path):
    async def scenario():
        async with sqlite_checkpoint_saver(tmp_path) as saver:
            install_sqlite_checkpoint(monkeypatch, saver)
            steps = [
                RuntimeError("first turn fails"),
                AIMessage(content="第二轮成功"),
                RuntimeError("third turn fails"),
                RuntimeError("resume fails again"),
                AIMessage(content="第三轮恢复成功"),
            ]
            driver, sid, _model = await _checkpointed(monkeypatch, tmp_path, steps)

            events, error = await _feed_call(driver, lambda: driver.invoke("第一问"))
            assert isinstance(error, RuntimeError)
            [first] = _one(events, "error")["turn_failures"]
            assert first["message_id"] == _user_id(_one(events, "error")["messages"], "第一问")

            # Abandoning the unfinished turn keeps the marker; so does a later success.
            await driver.session.abandon_checkpoint()
            assert driver.snapshot()["turn_failures"] == [first]
            events, error = await _feed_call(driver, lambda: driver.invoke("第二问"))
            assert error is None
            assert _one(events, "chain_end")["turn_failures"] == [first]

            # A middle-turn failure adds its own marker on its own message.
            events, error = await _feed_call(driver, lambda: driver.invoke("第三问"))
            assert isinstance(error, RuntimeError)
            first_after, third = _one(events, "error")["turn_failures"]
            assert first_after == first
            third_message = _user_id(_one(events, "error")["messages"], "第三问")
            assert third["message_id"] == third_message != first["message_id"]

            # Resuming the same checkpoint and failing again replaces that marker only.
            events, error = await _feed_call(
                driver, lambda: driver.resume_checkpoint(),
            )
            assert isinstance(error, RuntimeError)
            first_again, replaced = _one(events, "error")["turn_failures"]
            assert first_again == first
            assert replaced["message_id"] == third_message
            assert replaced["failure_id"] != third["failure_id"]
            assert _one(events, "chain_end")["turn_failures"] == [first, replaced]

            # Resume success removes only the resumed turn's marker.
            events, error = await _feed_call(
                driver, lambda: driver.resume_checkpoint(),
            )
            assert error is None
            assert _one(events, "chain_end")["turn_failures"] == [first]
            assert AgentSession.load(sid).turn_failures == [first]

    asyncio.run(scenario())


def test_resume_of_an_already_completed_native_turn_drops_marker_before_returning(monkeypatch, tmp_path):
    """The early return of resume_checkpoint (native turn already complete) also clears the marker."""

    async def scenario():
        async with sqlite_checkpoint_saver(tmp_path) as saver:
            install_sqlite_checkpoint(monkeypatch, saver)
            driver, sid, model = await _checkpointed(monkeypatch, tmp_path, [RuntimeError("boom")])
            _events, error = await _feed_call(driver, lambda: driver.invoke("will fail"))
            assert isinstance(error, RuntimeError)
            assert len(AgentSession.load(sid).turn_failures) == 1

            import src.agent.checkpoint_turns as checkpoint_turns

            real_projection = AgentSession.refresh_checkpoint_projection
            real_complete = checkpoint_turns.native_turn_complete

            async def completed_projection(self, *args, **kwargs):
                snapshot = await real_projection(self, *args, **kwargs)
                if not getattr(self, "_checkpoint_resuming", False) or snapshot is None:
                    return snapshot
                self.status = "completed"
                return SimpleNamespace(next=(), values=snapshot.values, tasks=(), config=snapshot.config)

            def complete(session, snapshot):
                if getattr(session, "_checkpoint_resuming", False):
                    return True
                return real_complete(session, snapshot)

            monkeypatch.setattr(AgentSession, "refresh_checkpoint_projection", completed_projection)
            monkeypatch.setattr(checkpoint_turns, "native_turn_complete", complete)

            events, error = await _feed_call(
                driver, lambda: driver.resume_checkpoint(),
            )
            assert error is None
            assert model.position == 1  # no further model call
            assert _one(events, "chain_end")["turn_failures"] == []
            assert AgentSession.load(sid).turn_failures == []

    asyncio.run(scenario())


def test_resume_entering_a_new_tool_wait_keeps_the_marker(monkeypatch, tmp_path):
    async def scenario():
        async with sqlite_checkpoint_saver(tmp_path) as saver:
            install_sqlite_checkpoint(monkeypatch, saver)

            async def ext_action(call_id: str):
                return pending_tool_resolution(tool_call_id=call_id, name="ext_action", metadata={"call": call_id})

            tool = StructuredTool.from_function(
                coroutine=ext_action, name="ext_action", description="External deferred action",
            )
            driver, sid, _model = await _checkpointed(monkeypatch, tmp_path, [
                RuntimeError("boom"),
                AIMessage(content="需要外部执行", tool_calls=[
                    {"id": "call-ext-2", "name": "ext_action", "args": {"call_id": "call-ext-2"}},
                ]),
            ], tools=[tool])
            failed, error = await _feed_call(driver, lambda: driver.invoke("创建第1话"))
            assert isinstance(error, RuntimeError)
            [marker] = _one(failed, "error")["turn_failures"]

            events, error = await _feed_call(
                driver, lambda: driver.resume_checkpoint(),
            )
            assert error is None
            assert _one(events, "stream_end")["outcome"] == "pending"
            chain_end = _one(events, "chain_end")
            assert chain_end["outcome"] == "pending"
            assert chain_end["turn_failures"] == [marker]
            loaded = AgentSession.load(sid)
            assert loaded.turn_failures == [marker]
            assert set(loaded.pending_tool_resolutions) == {"call-ext-2"}

    asyncio.run(scenario())


# ============ 回退与分叉 ============


def _rewind_session(tmp_path: Path, session_id: str) -> AgentSession:
    session = AgentSession(
        session_id=session_id,
        task_description="失败标记回退",
        agent_type="test",
        session_type="main",
        runtime_scope="interactive",
        workspace_path=str(tmp_path),
    )
    session.record = [
        {"id": "msg_00001", "type": "system_prompt", "content": "sys"},
        {"id": "msg_00002", "type": "user", "content": "第一问"},
        {"id": "msg_00003", "type": "assistant", "content": "第一答"},
        {"id": "msg_00004", "type": "user", "content": "第二问"},
        {"id": "msg_00005", "type": "assistant", "content": "第二答"},
        {"id": "msg_00006", "type": "user", "content": "第三问"},
    ]
    session._msg_counter = 6
    session._restore_lc_from_record()
    session.turn_failures = [
        {"failure_id": "a" * 32, "message_id": "msg_00002", "error": None, "tool_started": False,
         "failed_at": "2026-12-19T00:00:00+00:00"},
        {"failure_id": "b" * 32, "message_id": "msg_00004", "error": {"code": "session_failed", "message": "x"},
         "tool_started": True, "failed_at": "2026-12-19T00:01:00+00:00"},
    ]
    return session


def _isolate_history(monkeypatch, tmp_path: Path) -> None:
    bus = EventBus()
    monkeypatch.setattr(event_bus_module, "event_bus", bus)
    monkeypatch.setattr(ws_handlers, "event_bus", bus)
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", False)
    for mod in (session_module, session_lifecycle):
        monkeypatch.setattr(mod, "SESSIONS_DIR", tmp_path)


def test_rewind_drops_markers_of_removed_messages_and_restores_on_save_failure(monkeypatch, tmp_path):
    async def scenario():
        _isolate_history(monkeypatch, tmp_path)
        session = _rewind_session(tmp_path, "marker-rewind")
        original = deepcopy(session.turn_failures)
        session.save()

        real_save = session.save

        def fail_save():
            raise OSError("disk full")

        session.save = fail_save
        with pytest.raises(Exception):
            await session.rewind_history("msg_00004")
        assert session.turn_failures == original

        session.save = real_save
        # Rewinding the third question keeps both earlier messages and their markers.
        await session.rewind_history("msg_00006")
        assert session.turn_failures == original
        # Rewinding the middle turn removes its marker; the first turn's stays.
        await session.rewind_history("msg_00004")
        assert session.turn_failures == original[:1]
        assert AgentSession.load("marker-rewind").turn_failures == original[:1]
        await session.rewind_history("msg_00002")
        assert session.turn_failures == []

    asyncio.run(scenario())


def test_fork_starts_with_no_markers(monkeypatch, tmp_path):
    async def scenario():
        _isolate_history(monkeypatch, tmp_path)
        monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
        monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_op)
        model = ScriptedModel(responses=[AIMessage(content="reply")])
        manager = prepare_manager(monkeypatch, model, [])
        monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **kwargs: model)

        session = _rewind_session(tmp_path, "marker-fork")
        session.record = session.record[:5]
        session._checkpoint_manager = manager
        manager.sessions[session.session_id] = session
        session.save()

        result = await manager.fork_main_history("marker-fork", "msg_00005", through_answer=True)
        forked = manager.get_session(result["session_id"])
        assert forked.turn_failures == []
        assert len(session.turn_failures) == 2

    asyncio.run(scenario())


# ============ 记录函数的规则 ============


def _sub_session(record: list[dict]) -> AgentSession:
    session = AgentSession(session_type="sub", parent_id="parent", agent_type="test", session_id="marker-unit")
    session.async_save = no_op
    session.record = record
    session.last_error = {"code": "session_failed", "message": "会话运行失败，请稍后再试", "occurred_at": "t"}
    return session


def _user(message_id: str, turn: str, state: str = "received") -> dict:
    return {"id": message_id, "type": "user", "content": message_id,
            "input_receipt": {"state": state, "turn_id": turn}}


def test_marker_uses_the_turn_input_not_a_later_steer_and_replaces_same_message():
    async def scenario():
        record = [
            _user("msg_00001", "t1"),
            {"id": "msg_00002", "type": "user", "content": "追加", "input_kind": "steer", "follow_up_id": "f"},
        ]
        session = _sub_session(record)
        session.turn_failures = [{"failure_id": "c" * 32, "message_id": "msg_00009", "error": None,
                                  "tool_started": False, "failed_at": "2026-12-19T00:00:00+00:00"}]
        session._invocation_input_entry = record[0]
        await session._record_turn_failure(RuntimeError("x"))
        other, first = session.turn_failures
        assert other["message_id"] == "msg_00009"
        assert first["message_id"] == "msg_00001"
        assert first["error"] == {"code": "session_failed", "message": "会话运行失败，请稍后再试"}

        await session._record_turn_failure(RuntimeError("again"))
        other_again, replaced = session.turn_failures
        assert other_again == other
        assert replaced["message_id"] == "msg_00001"
        assert replaced["failure_id"] != first["failure_id"]

        session.last_error = None
        await session._record_turn_failure(RuntimeError("no safe code"))
        assert session.turn_failures[-1]["error"] is None

    asyncio.run(scenario())


def test_resume_call_finds_the_message_by_checkpoint_turn_id():
    async def scenario():
        record = [_user("msg_00001", "t1"), {"id": "msg_00002", "type": "assistant", "content": "a"},
                  _user("msg_00003", "t2")]
        session = _sub_session(record)
        session._invocation_input_entry = None
        session._resumed_checkpoint_turn_id = "t1"
        await session._record_turn_failure(RuntimeError("x"))
        assert [item["message_id"] for item in session.turn_failures] == ["msg_00001"]

        session._resumed_checkpoint_turn_id = "missing"
        await session._clear_resumed_turn_failure()
        assert len(session.turn_failures) == 1
        session._resumed_checkpoint_turn_id = "t1"
        await session._clear_resumed_turn_failure()
        assert session.turn_failures == []

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["abort", "input_not_received", "unreceived", "removed", "no_input"])
def test_excluded_failures_record_nothing(case):
    async def scenario():
        record = [_user("msg_00001", "t1", "not_received" if case == "unreceived" else "received")]
        session = _sub_session(record)
        session._invocation_input_entry = record[0]
        error: BaseException = RuntimeError("x")
        if case == "abort":
            session._abort_requested = True
        elif case == "input_not_received":
            error = InputNotReceivedError("msg_00001")
        elif case == "removed":
            session.record = []
        elif case == "no_input":
            session._invocation_input_entry = None
        await session._record_turn_failure(error)
        assert session.turn_failures == []

    asyncio.run(scenario())


def test_markers_are_capped_at_twenty_keeping_the_latest():
    async def scenario():
        record = [_user(f"msg_{index:05d}", f"t{index}") for index in range(1, 26)]
        session = _sub_session(record)
        for entry in record:
            session._invocation_input_entry = entry
            await session._record_turn_failure(RuntimeError("x"))
        assert [item["message_id"] for item in session.turn_failures] == [
            f"msg_{index:05d}" for index in range(6, 26)
        ]

    asyncio.run(scenario())


def test_markers_persist_and_malformed_entries_are_dropped():
    good = {"failure_id": "d" * 32, "message_id": "msg_00007", "error": {"code": "session_failed", "message": "m"},
            "tool_started": True, "failed_at": "2026-12-19T00:00:00+00:00"}
    parsed = parse_turn_failures([
        good,
        {"failure_id": "", "message_id": "msg_00001"},
        {"failure_id": "e" * 32},
        "not a dict",
        {"failure_id": "f" * 32, "message_id": "msg_00002", "error": {"message": "no code"}, "tool_started": "yes"},
    ])
    assert parsed == [
        good,
        {"failure_id": "f" * 32, "message_id": "msg_00002", "error": None, "tool_started": False, "failed_at": ""},
    ]
    assert parse_turn_failures(None) == []

    session = AgentSession(session_type="sub", parent_id="p", agent_type="test", session_id="marker-persist")
    assert "turn_failures" not in session.to_dict()
    session.turn_failures = [good]
    data = session.to_dict()
    assert data["turn_failures"] == [good]
    assert AgentSession.from_dict(data).turn_failures == [good]
    assert stored_message_high_water({"turn_failures": [good], "record": []}) == 7
