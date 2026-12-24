"""会话序号器在 stream_start 记录回合开始时间，并让快照带上服务端时间。"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from src.core.conversation_feed import ConversationSequencer, build_conversation_snapshot
from src.web import ws_handlers
from src.web.event_bus import EventBus

_SERVER_TIME_TEXT = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
_TURN_START = datetime(2026, 12, 14, 6, 1, 2, 345000, tzinfo=timezone.utc)
_TURN_START_TEXT = "2026-12-14T06:01:02.345Z"
_CLIENT_STARTED_AT = "1999-01-01T00:00:00.000Z"
_CLIENT_SERVER_TIME = "1998-01-01T00:00:00.000Z"


class _Clock:
    def __init__(self, moment: datetime) -> None:
        self.moment = moment


def _freeze_server_clock(monkeypatch, moment: datetime) -> _Clock:
    clock = _Clock(moment)

    class _FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = clock.moment
            if tz is None:
                return current
            return current.astimezone(tz)

    monkeypatch.setattr("src.core.conversation_feed.datetime", _FrozenDateTime)
    return clock


def _advance(clock: _Clock, seconds: int) -> str:
    clock.moment = clock.moment + timedelta(seconds=seconds)
    return (
        clock.moment.strftime("%Y-%m-%dT%H:%M:%S.")
        + f"{clock.moment.microsecond // 1000:03d}Z"
    )


class _CaptureConnection:
    def __init__(self) -> None:
        self.events: list[dict] = []

    def enqueue(self, message: str, _event_type: str) -> bool:
        self.events.append(json.loads(message))
        return True


def _bind_session(bus: EventBus, session_id: str) -> _CaptureConnection:
    conn = _CaptureConnection()
    bus._connections = {1: conn}
    bus._session_subscribers[session_id] = {1}
    return conn


def _session(session_id: str, *, status: str) -> SimpleNamespace:
    return SimpleNamespace(
        session_id=session_id,
        record=[],
        status=status,
        token_usage={},
    )


def test_stream_start_overwrites_client_times_with_server_utc(monkeypatch):
    """stream_start 把 started_at 和 server_time 写成服务端当前 UTC，并写回事件。"""
    _freeze_server_clock(monkeypatch, _TURN_START)
    sequencer = ConversationSequencer()
    event = {
        "type": "stream_start",
        "session_id": "session-1",
        "started_at": _CLIENT_STARTED_AT,
        "server_time": _CLIENT_SERVER_TIME,
    }

    sequencer.apply(event)

    assert event["started_at"] == _TURN_START_TEXT
    assert event["server_time"] == _TURN_START_TEXT
    assert _SERVER_TIME_TEXT.fullmatch(event["started_at"])
    assert _SERVER_TIME_TEXT.fullmatch(event["server_time"])
    active = sequencer.get_active_stream("session-1")
    assert active is not None
    assert active["started_at"] == _TURN_START_TEXT


def test_stream_start_wire_event_carries_started_at_and_server_time(monkeypatch):
    """下发的 stream_start 带 started_at 与 server_time；下一次 stream_start 重新取样。"""
    clock = _freeze_server_clock(monkeypatch, _TURN_START)

    async def scenario():
        bus = EventBus()
        conn = _bind_session(bus, "session-1")
        await bus.emit_chat({
            "type": "stream_start",
            "session_id": "session-1",
            "started_at": _CLIENT_STARTED_AT,
            "server_time": _CLIENT_SERVER_TIME,
        })
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "部分输出",
        })
        restarted_at = _advance(clock, 2)
        await bus.emit_chat({
            "type": "stream_start",
            "session_id": "session-1",
        })
        return conn.events, bus.get_active_stream("session-1"), restarted_at

    events, active, restarted_at = asyncio.run(scenario())
    start, token, restarted = events

    assert start["type"] == "stream_start"
    assert start["started_at"] == _TURN_START_TEXT
    assert start["server_time"] == _TURN_START_TEXT
    assert start["started_at"] != _CLIENT_STARTED_AT
    assert start["server_time"] != _CLIENT_SERVER_TIME
    assert "started_at" not in token
    assert "server_time" not in token
    assert restarted["started_at"] == restarted_at
    assert restarted["server_time"] == restarted_at
    assert active is not None
    assert active["started_at"] == restarted_at


def test_mid_turn_and_reconnect_snapshots_keep_started_at(monkeypatch):
    """回合中途订阅和重连快照的 active_stream.started_at 与 stream_start 当时一致。"""
    clock = _freeze_server_clock(monkeypatch, _TURN_START)

    async def scenario():
        bus = EventBus()
        conn = _bind_session(bus, "session-1")
        await bus.emit_chat({
            "type": "stream_start",
            "session_id": "session-1",
            "started_at": _CLIENT_STARTED_AT,
        })
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "已输出",
        })
        mid_time = _advance(clock, 2)
        session = _session("session-1", status="streaming")
        mid_turn = build_conversation_snapshot(session, sequencer=bus)
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "继续",
        })
        reconnect_time = _advance(clock, 2)
        reconnect = ws_handlers._build_session_snapshot(session, bus=bus)
        return conn.events[0], mid_turn, reconnect, mid_time, reconnect_time

    start, mid_turn, reconnect, mid_time, reconnect_time = asyncio.run(scenario())

    assert start["started_at"] == _TURN_START_TEXT
    assert mid_turn["active_stream"]["started_at"] == start["started_at"]
    assert mid_turn["active_stream"]["segments"] == [{"type": "text", "content": "已输出"}]
    assert mid_turn["server_time"] == mid_time
    assert mid_turn["server_time"] != mid_turn["active_stream"]["started_at"]
    assert "started_at" not in mid_turn
    assert "server_time" not in mid_turn["active_stream"]

    assert reconnect["active_stream"]["started_at"] == start["started_at"]
    assert reconnect["active_stream"]["segments"] == [
        {"type": "text", "content": "已输出继续"},
    ]
    assert reconnect["server_time"] == reconnect_time
    assert reconnect["server_time"] != reconnect["active_stream"]["started_at"]


def test_idle_snapshot_has_server_time_without_active_stream(monkeypatch):
    """没有进行中回合时，快照不带 active_stream，顶层仍有 server_time。"""
    clock = _freeze_server_clock(monkeypatch, _TURN_START)
    sequencer = ConversationSequencer()

    idle = build_conversation_snapshot(
        _session("idle", status="completed"),
        sequencer=sequencer,
    )
    assert idle["active_stream"] is None
    assert idle["server_time"] == _TURN_START_TEXT
    assert _SERVER_TIME_TEXT.fullmatch(idle["server_time"])
    assert "started_at" not in idle

    sequencer.apply({"type": "stream_start", "session_id": "done"})
    sequencer.apply({"type": "chain_end", "session_id": "done"})
    ended_time = _advance(clock, 3)
    ended = build_conversation_snapshot(
        _session("done", status="completed"),
        sequencer=sequencer,
    )
    assert sequencer.get_active_stream("done") is None
    assert ended["active_stream"] is None
    assert ended["server_time"] == ended_time
    assert _SERVER_TIME_TEXT.fullmatch(ended["server_time"])
