import asyncio

from langchain_core.messages import AIMessage, ToolMessage

from src.agent.session import AgentSession, _resolve_pending_tool_run_id
from src.core.tool_resolution import pending_tool_resolution
from src.web.event_bus import EventBus
from tests._chat_stream_protocol_support import _EventGraph


def test_reused_tool_index_starts_a_new_snapshot_segment():
    async def scenario():
        bus = EventBus()
        await bus.emit_chat({"type": "stream_start", "session_id": "session-1"})
        await bus.emit_chat({
            "type": "tool_call_delta",
            "session_id": "session-1",
            "index": 0,
            "id": "call-1",
            "name": "first",
            "args_delta": "{}",
        })
        await bus.emit_chat({
            "type": "tool_start",
            "session_id": "session-1",
            "index": 0,
            "run_id": "run-1",
            "name": "first",
            "args": {},
        })
        await bus.emit_chat({
            "type": "tool_end",
            "session_id": "session-1",
            "run_id": "run-1",
            "result": "done",
            "status": "failed",
        })
        await bus.emit_chat({
            "type": "tool_call_delta",
            "session_id": "session-1",
            "index": 0,
            "id": "call-2",
            "name": "second",
            "args_delta": '{"next":true}',
        })
        return bus.get_active_stream("session-1")

    active = asyncio.run(scenario())
    assert active is not None
    tool_segments = [
        segment["tool"]
        for segment in active["segments"]
        if segment["type"] == "tool"
    ]
    assert [tool["run_id"] for tool in tool_segments] == ["run-1", "call-2"]
    assert tool_segments[0]["status"] == "failed"
    assert tool_segments[1]["args"] == '{"next":true}'


def test_failed_tool_status_survives_chain_end_and_history_restore():
    async def scenario():
        session = AgentSession(session_type="sub", agent_type="test")
        await session._append_to_record(AIMessage(
            content="",
            tool_calls=[{"id": "call-failed", "name": "write", "args": {}}],
        ))
        await session._append_to_record(ToolMessage(
            content="partial result",
            tool_call_id="call-failed",
            status="error",
            additional_kwargs={"tool_status": "cancelled"},
        ))
        return session.record

    record = asyncio.run(scenario())
    assert record[-1]["status"] == "error"
    assert record[-1]["tool_status"] == "cancelled"

    restored = AgentSession(session_type="sub", agent_type="test")
    restored.record = record
    restored._restore_lc_from_record()
    tool_message = restored.lc_messages[-1]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.status == "error"
    assert tool_message.additional_kwargs["tool_status"] == "cancelled"


def test_anthropic_content_blocks_and_signature_survive_history_restore():
    blocks = [
        {"type": "thinking", "thinking": "分析过程", "signature": "sig-123"},
        {"type": "text", "text": "最终回答"},
        {
            "type": "tool_use",
            "id": "toolu-1",
            "name": "lookup",
            "input": {"query": "value"},
        },
    ]

    async def scenario():
        session = AgentSession(session_type="sub", agent_type="test")
        await session._append_to_record(AIMessage(
            content=blocks,
            response_metadata={"model_provider": "anthropic"},
            tool_calls=[{
                "id": "toolu-1",
                "name": "lookup",
                "args": {"query": "value"},
            }],
        ))
        await session._append_to_record(ToolMessage(
            content="result",
            tool_call_id="toolu-1",
        ))
        return session.record

    record = asyncio.run(scenario())
    assert record[0]["content"] == "最终回答"
    assert record[0]["reasoning_content"] == "分析过程"
    assert record[0]["content_blocks"][0]["signature"] == "sig-123"

    restored = AgentSession(session_type="sub", agent_type="test")
    restored.record = record
    restored._restore_lc_from_record()
    assistant = restored.lc_messages[0]
    assert isinstance(assistant, AIMessage)
    assert assistant.content == blocks
    assert assistant.tool_calls[0]["id"] == "toolu-1"


def test_standard_reasoning_content_block_is_displayable():
    from src.core.utils import message_content_reasoning

    assert message_content_reasoning([
        {"type": "reasoning", "reasoning": "标准思考块"},
    ]) == "标准思考块"


def test_parallel_tool_completion_resolves_by_call_id_not_finish_order():
    pending = {
        "call-a": {"name": "lookup"},
        "call-b": {"name": "lookup"},
    }
    by_call = {"call-a": "call-a", "call-b": "call-b"}
    by_node = {"node-a": "call-a", "node-b": "call-b"}

    second = _resolve_pending_tool_run_id(
        actual_tool_call_id="call-b",
        node_run_id="node-b",
        tool_name="lookup",
        pending_by_call_id=by_call,
        pending_by_node_run_id=by_node,
        pending_calls=pending,
    )
    pending.pop(second)
    first = _resolve_pending_tool_run_id(
        actual_tool_call_id="call-a",
        node_run_id="node-a",
        tool_name="lookup",
        pending_by_call_id=by_call,
        pending_by_node_run_id=by_node,
        pending_calls=pending,
    )

    assert (second, first) == ("call-b", "call-a")


def test_parallel_tool_start_resolves_model_slots_when_callbacks_are_reversed():
    async def scenario():
        model_output = AIMessage(
            content="",
            tool_calls=[
                {"id": "call-a", "name": "lookup", "args": {"query": "a"}},
                {"id": "call-b", "name": "lookup", "args": {"query": "b"}},
            ],
        )
        graph = _EventGraph([
            {
                "event": "on_chat_model_end",
                "run_id": "model-run",
                "data": {"output": model_output},
            },
            {
                "event": "on_tool_start",
                "run_id": "node-b",
                "name": "lookup",
                "data": {"input": {"query": "b"}},
            },
            {
                "event": "on_tool_start",
                "run_id": "node-a",
                "name": "lookup",
                "data": {"input": {"query": "a"}},
            },
            {
                "event": "on_tool_end",
                "run_id": "node-b",
                "name": "lookup",
                "data": {
                    "output": ToolMessage(
                        content="result-b",
                        tool_call_id="call-b",
                    ),
                },
            },
            {
                "event": "on_tool_end",
                "run_id": "node-a",
                "name": "lookup",
                "data": {
                    "output": ToolMessage(
                        content="result-a",
                        tool_call_id="call-a",
                    ),
                },
            },
        ])
        session = AgentSession(session_type="sub", agent_type="test")
        session.compiled_graph = graph
        emitted: list[dict] = []

        async def no_save():
            return None

        async def no_compress(*_args, **_kwargs):
            return None

        async def capture(event: dict):
            emitted.append(event)

        session.async_save = no_save
        session._check_and_compress_messages = no_compress
        await session.send_message("run tools", capture, max_rounds=2)
        return emitted, session.record

    emitted, record = asyncio.run(scenario())
    starts = [event for event in emitted if event["type"] == "tool_start"]
    ends = [event for event in emitted if event["type"] == "tool_end"]
    assert [
        (event["run_id"], event["index"], event["args"])
        for event in starts
    ] == [
        ("call-b", 1, {"query": "b"}),
        ("call-a", 0, {"query": "a"}),
    ]
    assert [
        (event["run_id"], event["result"])
        for event in ends
    ] == [("call-b", "result-b"), ("call-a", "result-a")]
    tool_records = [message for message in record if message["type"] == "tool"]
    assert [
        (message["tool_call_id"], message["content"])
        for message in tool_records
    ] == [("call-b", "result-b"), ("call-a", "result-a")]


def test_tool_error_terminates_matching_bubble_and_persists_failure():
    async def scenario():
        model_output = AIMessage(
            content="",
            tool_calls=[
                {"id": "call-failed", "name": "write", "args": {"path": "a.txt"}},
            ],
        )
        graph = _EventGraph([
            {
                "event": "on_chat_model_end",
                "run_id": "model-run",
                "data": {"output": model_output},
            },
            {
                "event": "on_tool_start",
                "run_id": "node-failed",
                "name": "write",
                "data": {"input": {"path": "a.txt"}},
            },
            {
                "event": "on_tool_error",
                "run_id": "node-failed",
                "name": "write",
                "data": {
                    "error": RuntimeError("disk unavailable"),
                    "tool_call_id": "call-failed",
                },
            },
        ])
        session = AgentSession(session_type="sub", agent_type="test")
        session.compiled_graph = graph
        emitted: list[dict] = []

        async def no_save():
            return None

        async def no_compress(*_args, **_kwargs):
            return None

        async def capture(event: dict):
            emitted.append(event)

        session.async_save = no_save
        session._check_and_compress_messages = no_compress
        await session.send_message("write", capture, max_rounds=2)
        return emitted, session.record, session.session_id

    emitted, record, session_id = asyncio.run(scenario())
    tool_end = next(event for event in emitted if event["type"] == "tool_end")
    assert tool_end == {
        "type": "tool_end",
        "session_id": session_id,
        "name": "write",
        "result": "disk unavailable",
        "run_id": "call-failed",
        "status": "failed",
    }
    tool_record = next(message for message in record if message["type"] == "tool")
    assert tool_record["tool_call_id"] == "call-failed"
    assert tool_record["status"] == "error"
    assert tool_record["tool_status"] == "failed"
    assert tool_record["content"] == "disk unavailable"


def test_pending_tool_is_persisted_without_terminal_tool_message():
    async def scenario():
        model_output = AIMessage(
            content="",
            tool_calls=[
                {"id": "call-pending", "name": "write", "args": {"value": 1}},
            ],
        )
        graph = _EventGraph([
            {
                "event": "on_chat_model_end",
                "run_id": "model-run",
                "data": {"output": model_output},
            },
            {
                "event": "on_tool_start",
                "run_id": "node-pending",
                "name": "write",
                "data": {"input": {"value": 1}},
            },
            {
                "event": "on_tool_end",
                "run_id": "node-pending",
                "name": "write",
                "data": {
                    "output": pending_tool_resolution(
                        tool_call_id="call-pending",
                        name="write",
                        metadata={"action_id": "action-1"},
                    ),
                },
            },
        ])
        session = AgentSession(session_type="sub", agent_type="test")
        session.compiled_graph = graph
        emitted: list[dict] = []

        async def no_save(*_args, **_kwargs):
            return None

        async def no_compress(*_args, **_kwargs):
            return None

        async def capture(event):
            emitted.append(event)

        session.async_save = no_save
        session._check_and_compress_messages = no_compress
        await session.send_message("write", capture, max_rounds=2)
        return session, emitted

    session, emitted = asyncio.run(scenario())
    assert session.status == "awaiting_tool_resolution"
    assert session.pending_tool_resolutions == {
        "call-pending": {
            "name": "write",
            "run_id": "call-pending",
            "metadata": {"action_id": "action-1"},
        }
    }
    assert [event["type"] for event in emitted if event["type"].startswith("tool_")] == [
        "tool_start",
        "tool_pending",
    ]
    assert not any(message["type"] == "tool" for message in session.record)

    restored = AgentSession.from_dict(session.to_dict())
    assert restored.status == "awaiting_tool_resolution"
    assert restored.pending_tool_resolutions == session.pending_tool_resolutions
    assert isinstance(restored.lc_messages[-1], AIMessage)
    assert restored.lc_messages[-1].tool_calls[0]["id"] == "call-pending"
