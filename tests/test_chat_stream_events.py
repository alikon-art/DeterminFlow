import asyncio
from types import SimpleNamespace

from src.agent.session import AgentSession
from src.web import ws_handlers
from src.web.event_bus import EventBus
from tests._chat_stream_protocol_support import _CaptureConnection, _EventGraph


def test_workflow_sub_session_emits_stream_deltas():
    received: list[dict] = []

    async def callback(event: dict):
        received.append(event)

    session = SimpleNamespace(
        _current_event_callback=callback,
        session_type="sub",
        workflow_id="workflow-1",
    )

    asyncio.run(AgentSession._emit_event(session, {
        "type": "token",
        "content": "partial",
    }))

    assert received == [{"type": "token", "content": "partial"}]


def test_chat_event_fans_out_to_session_and_global_subscribers():
    async def scenario():
        bus = EventBus()
        global_conn = _CaptureConnection()
        session_conn_a = _CaptureConnection()
        session_conn_b = _CaptureConnection()
        bus._connections = {
            1: global_conn,
            2: session_conn_a,
            3: session_conn_b,
        }
        bus._channel_subscribers["chat"] = {1}
        bus._session_subscribers["session-1"] = {1, 2, 3}

        # This used to be discarded for workflow sub-sessions.
        bus._is_workflow_sub_session = lambda _session_id: True
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "hello",
        })

        return global_conn, session_conn_a, session_conn_b

    global_conn, session_conn_a, session_conn_b = asyncio.run(scenario())
    for conn in (global_conn, session_conn_a, session_conn_b):
        assert len(conn.events) == 1
        assert conn.events[0]["content"] == "hello"


def test_roundtable_subscriber_does_not_receive_unrelated_agent_tokens():
    async def scenario():
        bus = EventBus()
        global_conn = _CaptureConnection()
        session_conn = _CaptureConnection()
        roundtable_conn = _CaptureConnection()
        bus._connections = {1: global_conn, 2: session_conn, 3: roundtable_conn}
        bus._channel_subscribers["chat"] = {1}
        bus._session_subscribers["session-1"] = {2}
        bus._roundtable_subscribers["roundtable-1"] = {3}

        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "agent token",
        })
        await bus.emit_chat({
            "type": "rt_token",
            "roundtable_id": "roundtable-1",
            "content": "roundtable token",
        })
        return global_conn, session_conn, roundtable_conn

    global_conn, session_conn, roundtable_conn = asyncio.run(scenario())
    assert [event["content"] for event in global_conn.events] == [
        "agent token", "roundtable token",
    ]
    assert [event["content"] for event in session_conn.events] == ["agent token"]
    assert [event["content"] for event in roundtable_conn.events] == ["roundtable token"]


def test_chat_stream_snapshot_tracks_mid_generation_draft_and_revision():
    async def scenario():
        bus = EventBus()
        await bus.emit_chat({"type": "stream_start", "session_id": "session-1"})
        await bus.emit_chat({
            "type": "reasoning_token",
            "session_id": "session-1",
            "content": "think",
        })
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "answer",
        })
        await bus.emit_chat({
            "type": "tool_call_delta",
            "session_id": "session-1",
            "index": 0,
            "id": "call-1",
            "name": "search",
            "args_delta": '{"q":"x"}',
        })
        return bus.get_session_revision("session-1"), bus.get_active_stream("session-1")

    revision, active = asyncio.run(scenario())

    assert revision == 4
    assert active is not None
    assert active["revision"] == revision
    assert active["generation_id"]
    assert active["segments"] == [
        {"type": "reasoning", "content": "think"},
        {"type": "text", "content": "answer"},
        {
            "type": "tool",
            "tool": {
                "id": "call-1",
                "run_id": "call-1",
                "index": 0,
                "name": "search",
                "args": '{"q":"x"}',
                "status": "building",
            },
        },
    ]


def test_snapshot_excludes_incrementally_persisted_active_generation_messages():
    async def scenario():
        bus = EventBus()
        await bus.emit_chat({
            "type": "stream_start",
            "session_id": "session-1",
            "baseline_record_length": 3,
        })
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "draft answer",
        })
        session = SimpleNamespace(
            session_id="session-1",
            record=[
                {"type": "user", "content": "old question"},
                {"type": "assistant", "content": "old answer"},
                {"type": "user", "content": "new question"},
                {"type": "assistant", "content": "draft answer"},
            ],
            status="streaming",
            token_usage={},
        )
        return ws_handlers._build_session_snapshot(session, bus=bus)

    snapshot = asyncio.run(scenario())

    assert snapshot["messages"] == [
        {"type": "user", "content": "old question"},
        {"type": "assistant", "content": "old answer"},
        {"type": "user", "content": "new question"},
    ]
    assert snapshot["active_stream"]["segments"] == [
        {"type": "text", "content": "draft answer"},
    ]


def test_terminal_snapshot_and_session_restore_keep_user_safe_error():
    session = AgentSession(
        session_type="main",
        task_description="test",
        session_id="failed-session",
    )
    session.status = "error"
    session.record = [{"type": "assistant", "content": "earlier reply"}]
    session.last_error = {
        "code": "quota_exhausted",
        "message": "公益模型额度已用完，请稍后再试",
        "occurred_at": "2026-08-09T12:00:00+00:00",
    }

    snapshot = ws_handlers._build_session_snapshot(session, bus=EventBus())
    restored = AgentSession.from_dict(session.to_dict())

    assert snapshot["last_error"] == session.last_error
    assert restored.last_error == session.last_error


def test_recoverable_main_snapshot_and_restore_keep_failed_turn():
    session = AgentSession(
        session_type="main",
        task_description="test",
        session_id="recoverable-session",
    )
    session.last_error = {
        "code": "service_unavailable",
        "message": "模型服务暂时不可用，请稍后再试",
        "occurred_at": "2026-08-15T12:00:00+00:00",
    }
    session.failed_turn = {
        "failure_id": "failure-1",
        "content": "retry me",
        "attachments": [{"name": "a.txt", "absolute_path": "/tmp/a.txt"}],
        "source": "human",
        "source_name": "",
        "max_rounds": None,
        "retryable": True,
        "retry_block_reason": None,
        "tool_started": False,
        "attempt_count": 1,
        "model_id": "provider:model",
        "error": dict(session.last_error),
    }

    snapshot = ws_handlers._build_session_snapshot(session, bus=EventBus())
    restored = AgentSession.from_dict(session.to_dict())

    assert snapshot["status"] == "running"
    assert snapshot["last_error"] == session.last_error
    assert snapshot["failed_turn"] == session.failed_turn
    assert restored.failed_turn == session.failed_turn


def test_chain_end_clears_active_draft_and_keeps_monotonic_revision():
    async def scenario():
        bus = EventBus()
        conn = _CaptureConnection()
        bus._connections = {1: conn}
        bus._session_subscribers["session-1"] = {1}

        await bus.emit_chat({"type": "stream_start", "session_id": "session-1"})
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "draft",
        })
        await bus.emit_chat({
            "type": "chain_end",
            "session_id": "session-1",
            "messages": [{"type": "assistant", "content": "final"}],
        })
        return bus, conn.events

    bus, events = asyncio.run(scenario())

    assert [event["revision"] for event in events] == [1, 2, 3]
    assert len({event["generation_id"] for event in events}) == 1
    assert bus.get_active_stream("session-1") is None


def test_extra_chat_events_do_not_create_revision_gaps():
    async def scenario():
        bus = EventBus()
        conn = _CaptureConnection()
        bus._connections = {1: conn}
        bus._session_subscribers["session-1"] = {1}

        await bus.emit_chat({"type": "stream_start", "session_id": "session-1"})
        await bus.emit_chat({
            "type": "wf_variable_update",
            "session_id": "session-1",
            "key": "topic",
            "value": "new value",
        })
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "answer",
        })
        return bus, conn.events

    bus, events = asyncio.run(scenario())

    assert events[0]["revision"] == 1
    assert "revision" not in events[1]
    assert events[2]["revision"] == 2
    assert bus.get_active_stream("session-1")["revision"] == 2


def test_nonterminal_command_error_keeps_active_generation_recoverable():
    async def scenario():
        bus = EventBus()
        await bus.emit_chat({"type": "stream_start", "session_id": "session-1"})
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": "before error",
        })
        await bus.emit_chat({
            "type": "error",
            "session_id": "session-1",
            "message": "会话正在处理中",
            "terminal": False,
        })
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-1",
            "content": " after error",
        })
        return bus

    bus = asyncio.run(scenario())

    assert bus.get_session_revision("session-1") == 3
    assert bus.get_active_stream("session-1")["segments"] == [
        {"type": "text", "content": "before error after error"},
    ]


def test_send_message_uses_registered_default_stream_callback():
    received: list[dict] = []

    async def callback(event: dict):
        received.append(event)

    async def invoke_graph(
        content,
        event_callback,
        max_rounds,
        source,
        source_name,
        attachments,
    ):
        assert content == "repair JSON"
        assert max_rounds == 1
        assert source == "workflow_json_retry"
        assert attachments is None
        await event_callback({"type": "stream_start"})
        await event_callback({"type": "token", "content": "{}"})
        return "{}"

    async def scenario():
        session = AgentSession(session_type="sub", agent_type="test")
        session.compiled_graph = object()
        session._default_event_callback = callback
        session._invoke_graph = invoke_graph
        return await AgentSession.send_message(
            session,
            "repair JSON",
            max_rounds=1,
            source="workflow_json_retry",
        )

    assert asyncio.run(scenario()) == "{}"
    assert [event["type"] for event in received] == ["stream_start", "token", "stream_end"]
    assert received[-1]["outcome"] == "completed"


def test_message_attachment_metadata_is_validated_against_absolute_path_content():
    path = "/private/tmp/workspaces/session/attachments/report final.md"
    assert ws_handlers._validate_message_attachments(
        [{"name": "report final.md", "absolute_path": path}],
        f"检查 {path}",
    ) == [{"name": "report final.md", "absolute_path": path}]

    invalid_cases = [
        ([{"name": "report.md", "absolute_path": "relative/report.md"}], "relative/report.md"),
        ([{"name": "report.md", "absolute_path": "/tmp/report.md"}], "正文没有该路径"),
        ({"name": "report.md", "absolute_path": "/tmp/report.md"}, "/tmp/report.md"),
    ]
    for attachments, content in invalid_cases:
        try:
            ws_handlers._validate_message_attachments(attachments, content)
        except ValueError:
            continue
        raise AssertionError("invalid attachment metadata should be rejected")


def test_sent_attachment_metadata_is_ui_only_and_persisted_in_history():
    async def scenario():
        session = AgentSession(session_type="sub", agent_type="test")
        session.compiled_graph = _EventGraph([])

        async def no_save():
            return None

        async def no_compress(*_args, **_kwargs):
            return None

        session.async_save = no_save
        session._check_and_compress_messages = no_compress
        path = "/Users/me/Documents/report final.md"
        await session.send_message(
            f"检查 {path}",
            max_rounds=1,
            attachments=[{"name": "report final.md", "absolute_path": path}],
        )
        return session

    session = asyncio.run(scenario())
    assert session.record[0]["attachments"] == [
        {
            "name": "report final.md",
            "absolute_path": "/Users/me/Documents/report final.md",
        },
    ]
    assert "attachments" not in session.lc_messages[0].additional_kwargs
