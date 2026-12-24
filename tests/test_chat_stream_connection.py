import asyncio
from types import SimpleNamespace

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from openai import BadRequestError

from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.web import ws_handlers
from src.web.event_bus import EventBus, _WsConnection
from tests._chat_stream_protocol_support import _EventGraph


def test_session_snapshot_always_contains_empty_messages_and_active_stream():
    async def scenario():
        bus = EventBus()
        await bus.emit_chat({"type": "stream_start", "session_id": "session-empty"})
        await bus.emit_chat({
            "type": "token",
            "session_id": "session-empty",
            "content": "joining now",
        })
        session = SimpleNamespace(
            session_id="session-empty",
            record=[],
            status="streaming",
            token_usage={},
        )
        return ws_handlers._build_session_snapshot(session, bus=bus)

    snapshot = asyncio.run(scenario())

    assert snapshot["type"] == "snapshot"
    assert snapshot["session_id"] == "session-empty"
    assert snapshot["messages"] == []
    assert snapshot["status"] == "streaming"
    assert snapshot["revision"] == 2
    assert snapshot["active_stream"]["segments"] == [
        {"type": "text", "content": "joining now"},
    ]


def test_missing_session_snapshot_discards_stale_recovery_state():
    async def scenario():
        bus = EventBus()
        await bus.emit_chat({"type": "stream_start", "session_id": "deleted-session"})
        manager = SimpleNamespace(
            get_session=lambda _session_id: None,
            get_main_session=lambda: None,
        )
        snapshot = ws_handlers._resolve_session_snapshot(
            manager,
            "deleted-session",
            bus=bus,
        )
        return bus, snapshot

    bus, snapshot = asyncio.run(scenario())

    assert snapshot["status"] == "error"
    assert snapshot["active_stream"] is None
    assert snapshot["revision"] == 0
    assert bus.get_active_stream("deleted-session") is None


def test_terminal_event_is_not_dropped_when_connection_queue_is_full():
    class _UnusedWebSocket:
        pass

    conn = _WsConnection(_UnusedWebSocket())
    conn.queue = asyncio.Queue(maxsize=1)

    assert conn.enqueue('{"type":"token"}', "token") is True
    assert conn.enqueue('{"type":"chain_end"}', "chain_end") is True
    assert conn.pending_count == 2


def test_resync_snapshot_is_not_dropped_when_connection_queue_is_full():
    class _UnusedWebSocket:
        pass

    conn = _WsConnection(_UnusedWebSocket())
    conn.queue = asyncio.Queue(maxsize=1)

    assert conn.enqueue('{"type":"token"}', "token") is True
    assert conn.enqueue('{"type":"snapshot"}', "snapshot") is True
    assert conn.pending_count == 2


def test_roundtable_final_turn_is_not_dropped_when_connection_queue_is_full():
    class _UnusedWebSocket:
        pass

    conn = _WsConnection(_UnusedWebSocket())
    conn.queue = asyncio.Queue(maxsize=1)

    assert conn.enqueue('{"type":"rt_token"}', "rt_token") is True
    assert conn.enqueue('{"type":"rt_turn_end"}', "rt_turn_end") is True
    assert conn.pending_count == 2


def test_overflow_is_bounded_and_marks_connection_for_reconnect(monkeypatch):
    monkeypatch.setattr("src.web.event_bus._WS_OVERFLOW_SIZE", 1)

    class _UnusedWebSocket:
        pass

    conn = _WsConnection(_UnusedWebSocket())
    conn.queue = asyncio.Queue(maxsize=1)

    assert conn.enqueue('{"type":"token"}', "token") is True
    assert conn.enqueue('{"type":"chain_end"}', "chain_end") is True
    assert conn.enqueue('{"type":"token"}', "token") is False
    assert conn.pending_count == 2
    assert conn.unhealthy is True


def test_last_nonterminal_event_drop_marks_connection_for_snapshot_reconnect():
    class _UnusedWebSocket:
        pass

    conn = _WsConnection(_UnusedWebSocket())
    conn.queue = asyncio.Queue(maxsize=1)

    assert conn.enqueue('{"type":"rt_token"}', "rt_token") is True
    assert conn.enqueue('{"type":"rt_paused"}', "rt_paused") is False
    assert conn.unhealthy is True


def test_dropping_an_already_closed_connection_does_not_leak_task_errors():
    async def scenario():
        task_errors: list[dict] = []

        class _AlreadyClosedWebSocket:
            async def close(self, code: int):
                assert code == 1013
                raise RuntimeError("close message has already been sent")

        loop = asyncio.get_running_loop()
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, context: task_errors.append(context))
        try:
            bus = EventBus()
            ws = _AlreadyClosedWebSocket()
            bus._connections[id(ws)] = _WsConnection(ws)
            bus._drop_connection(id(ws))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
        finally:
            loop.set_exception_handler(previous_handler)

        return task_errors

    assert asyncio.run(scenario()) == []


def test_kill_cancels_pre_stream_invocation_and_restores_history_checkpoint():
    async def scenario():
        session = AgentSession(
            session_id="pre-stream-kill",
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
        task = asyncio.create_task(session.send_message("must rollback"))
        await entered_compression.wait()

        manager = SessionManager()
        manager.sessions[session.session_id] = session
        result = await manager.kill_session(session.session_id)
        try:
            await task
        except asyncio.CancelledError:
            pass
        return session, result

    session, result = asyncio.run(scenario())
    assert result["success"] is True
    assert session.invocation_active is False
    assert session.status == "error"
    assert session.record == []
    assert session.lc_messages == []


def test_kill_cancels_manual_compression_and_restores_history_checkpoint():
    async def scenario():
        session = AgentSession(
            session_id="manual-compression-kill",
            session_type="sub",
            agent_type="test",
        )
        original_record = [{"id": "msg_00001", "type": "user", "content": "old"}]
        session.record = list(original_record)
        session.lc_messages = [HumanMessage(content="old")]
        session.context = {"messages": [{"role": "user", "content": "old"}]}
        entered_compression = asyncio.Event()
        never_finish = asyncio.Event()

        async def no_save():
            return None

        async def block_after_mutation(*_args, **_kwargs):
            session.record.append({
                "id": "compression-divider",
                "type": "compression_divider",
                "content": "new",
            })
            session.lc_messages.append(HumanMessage(content="new"))
            session.context["messages"].append({"role": "user", "content": "new"})
            entered_compression.set()
            await never_finish.wait()

        session.async_save = no_save
        session._check_and_compress_messages = block_after_mutation
        task = asyncio.create_task(session.compress())
        await entered_compression.wait()

        manager = SessionManager()
        manager.sessions[session.session_id] = session
        result = await manager.kill_session(session.session_id)
        try:
            await task
        except asyncio.CancelledError:
            pass
        return session, result, original_record

    session, result, original_record = asyncio.run(scenario())
    assert result["success"] is True
    assert session.invocation_active is False
    assert session.status == "error"
    assert session.record == original_record
    assert [message.content for message in session.lc_messages] == ["old"]
    assert session.context == {"messages": [{"role": "user", "content": "old"}]}


def test_abort_during_pre_stream_compression_closes_without_starting_graph():
    async def run_one(session_type: str):
        graph = _EventGraph([])
        session = AgentSession(
            session_id=f"pre-stream-abort-{session_type}",
            session_type=session_type,
            agent_type="test",
        )
        session.compiled_graph = graph
        entered_compression = asyncio.Event()
        release_compression = asyncio.Event()
        emitted: list[dict] = []

        async def no_save(*, force=False, strict=False):
            return None

        async def block_compression(*_args, **_kwargs):
            entered_compression.set()
            await release_compression.wait()

        async def capture(event: dict):
            emitted.append(event)

        session.async_save = no_save
        session._check_and_compress_messages = block_compression
        task = asyncio.create_task(
            session.send_message("must not reach graph", capture, max_rounds=1)
        )
        await entered_compression.wait()
        abort_result = await session.abort()
        release_compression.set()
        await task
        return session, graph, emitted, abort_result

    async def scenario():
        return [
            await run_one("main"),
            await run_one("sub"),
        ]

    results = asyncio.run(scenario())
    for session, graph, emitted, abort_result in results:
        assert abort_result["success"] is True
        assert graph.called is False
        assert len(emitted) == 1
        assert emitted[0]["type"] == "stream_end"
        assert emitted[0]["outcome"] == "cancelled"
        assert session.record == []
        assert session.lc_messages == []
        expected_status = "running" if session.session_type == "main" else "completed"
        assert session.status == expected_status


def test_terminal_errors_emit_authoritative_history_after_rollback():
    async def scenario(error: Exception):
        partial_chunk = SimpleNamespace(content="partial", additional_kwargs={})
        graph = _EventGraph([
            {
                "event": "on_chat_model_stream",
                "data": {"chunk": partial_chunk},
            },
        ], error=error)
        session = AgentSession(session_type="main", agent_type="test")
        session.compiled_graph = graph
        session.record = [
            {"id": "system", "type": "system_prompt", "content": "hidden"},
            {"id": "old-user", "type": "user", "content": "old question"},
            {"id": "old-answer", "type": "assistant", "content": "old answer"},
        ]
        session._msg_counter = 3
        session.lc_messages = [
            HumanMessage(content="old question"),
            AIMessage(content="old answer"),
        ]
        emitted: list[dict] = []
        record_when_error_emitted: list[list[dict]] = []

        async def no_save(*_args, **_kwargs):
            return None

        async def no_compress(*_args, **_kwargs):
            return None

        async def capture(event: dict):
            if event["type"] == "error":
                record_when_error_emitted.append(list(session.record))
            emitted.append(event)

        session.async_save = no_save
        session._check_and_compress_messages = no_compress
        try:
            await session.send_message("new question", capture, max_rounds=1)
        except type(error):
            pass
        return session, emitted, record_when_error_emitted

    bad_response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://example.test"),
    )
    errors = [
        (RuntimeError("provider failed"), True, None),
        (
            BadRequestError("bad request", response=bad_response, body=None),
            False,
            "permanent_error",
        ),
    ]
    expected_history = [
        {"id": "old-user", "type": "user", "content": "old question"},
        {"id": "old-answer", "type": "assistant", "content": "old answer"},
    ]
    for error, expected_retryable, expected_block_reason in errors:
        session, emitted, record_when_error_emitted = asyncio.run(scenario(error))
        terminal = next(event for event in emitted if event["type"] == "error")
        assert terminal["terminal"] is True
        assert terminal["messages"] == expected_history
        assert record_when_error_emitted == [[
            {"id": "system", "type": "system_prompt", "content": "hidden"},
            *expected_history,
        ]]
        assert session.record == [
            {"id": "system", "type": "system_prompt", "content": "hidden"},
            *expected_history,
        ]
        assert session.status == "running"
        assert session.failed_turn["content"] == "new question"
        assert session.failed_turn["retryable"] is expected_retryable
        assert session.failed_turn["retry_block_reason"] == expected_block_reason
        assert session.failed_turn["tool_started"] is False
        assert terminal["session_status"] == "running"
        assert terminal["failed_turn"] == session.failed_turn
