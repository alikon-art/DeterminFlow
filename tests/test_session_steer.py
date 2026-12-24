"""Native graph handoff, persistence and history boundaries for mid-turn input."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from openai import BadRequestError

from src.agent import checkpoint_turns
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.content_safety import ContentSafetyDiagnostic
from src.agent.session import AgentSession
from src.agent.session_history import history_cut
from src.compression.strategies.full import FullCompactStrategy
from src.compression.strategies.reactive import ReactiveCompactStrategy
from src.core.model_output_integrity import ModelOutputIntegrityError
from src.core.tool_errors import last_batch_repeated_invalid, repeats_invalid_call, tool_failure_content
from src.core.turn_inputs import is_steer_entry, is_steer_message
from src.web import ws_handlers
from src.web.event_bus import EventBus, _WsConnection
from tests.test_session_checkpoint import no_op, unregister_checkpoint_test_sessions
from tests.test_session_follow_ups import before_model_request, build, finish_queue, load_marked, runtime, send

pytestmark = pytest.mark.storage
BACKENDS = ["off", "sqlite"]


def call(call_id, name="write"):
    return {"id": call_id, "name": name, "args": {}}


@pytest.mark.parametrize("disable_streaming", [False, True])
def test_off_steer_settlement_keeps_one_model_reply_before_tail_sync(monkeypatch, tmp_path, disable_streaming):
    from src.agent.session_follow_ups import STEER_SETTLEMENT

    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, model = build([AIMessage(content="one answer")])
            model.disable_streaming = disable_streaming
            event_order = []
            reply_ids = []
            original_stream = session.compiled_graph.astream_events
            original_sync = session._sync_messages

            async def observe_stream(*args, **kwargs):
                async for event in original_stream(*args, **kwargs):
                    if event["event"] == "on_chat_model_end":
                        event_order.append("model_end")
                    if event["event"] == "on_custom_event" and event["name"] == STEER_SETTLEMENT:
                        event_order.append("steer_settlement")
                    yield event

            async def observe_sync(messages, *, skip_count, new_start_index, record_start_index, first_input):
                event_order.append("before_tail_sync")
                tail = session.record[record_start_index:]
                assert [row["content"] for row in tail] == ["first", "append", "one answer"]
                assert skip_count == len(tail)
                reply_ids.append(tail[-1]["id"])
                await original_sync(messages, skip_count=skip_count, new_start_index=new_start_index,
                                    record_start_index=record_start_index, first_input=first_input)

            async def capture(event):
                if event["type"] == "stream_start":
                    await send(session, "append", mode="steer", turn_id=event["turn_id"])

            monkeypatch.setattr(session.compiled_graph, "astream_events", observe_stream)
            monkeypatch.setattr(session, "_sync_messages", observe_sync)
            assert await session.send_message("first", capture) == "one answer"
            assert event_order == ["model_end", "steer_settlement", "before_tail_sync"]
            assert [row["id"] for row in session.record if row["type"] == "assistant"] == reply_ids

    asyncio.run(scenario())


def risk_error():
    return BadRequestError("Content Exists Risk", response=SimpleNamespace(
        status_code=400, headers={}, request=None), body=None)


@pytest.mark.parametrize("backend", BACKENDS)
def test_steers_follow_parallel_tool_results_and_keep_identity(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            async def write():
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            session, model = build([
                AIMessage(content="doing", tool_calls=[call("a"), call("b")]),
                AIMessage(content="done"),
            ], [tool])
            path = str(tmp_path / "input.txt")
            attachments = [{"name": "input.txt", "absolute_path": path}]
            receipts = []
            bus = EventBus()
            events = []
            next_request = asyncio.Event()
            original_finish = session._finish_tool_run

            async def slow_record(**kwargs):
                # The graph can already enter the next model node while the
                # consumer still has a previous tool callback to commit.
                await asyncio.wait_for(next_request.wait(), 2)
                await original_finish(**kwargs)

            session._finish_tool_run = slow_record

            async def before_request():
                if not model.position:
                    for ref in ("add-1", "add-2"):
                        receipts.append(await send(session, ref, mode="steer", turn_id=session.active_turn_id,
                                                   content=path, attachments=attachments))
                else:
                    next_request.set()

            before_model_request(monkeypatch, before_request)

            async def capture(event):
                await bus.emit_chat(event)
                events.append(event)
                if event["type"] == "steer_delivered":
                    assert bus.get_active_stream(session.session_id)["segments"][-1] == {
                        "type": "steer", "message": event["record_entry"],
                    }

            assert await session.send_message("start", capture, max_rounds=2) == "done"
            ids = [receipt["message_id"] for receipt in receipts]
            for record in (session.record, AgentSession.load(session.session_id).record):
                assert [entry["type"] for entry in record] == ["user", "assistant", "tool", "tool", "user", "user", "assistant"]
                assert [entry["id"] for entry in record if is_steer_entry(entry)] == ids
                assert all(entry["content"] == path and entry["attachments"] == attachments
                           for entry in record if is_steer_entry(entry))
            assert [message.id for message in model.received_messages[1] if is_steer_message(message)] == ids
            assert all(isinstance(message, ToolMessage) for message in model.received_messages[1][-4:-2])

            loaded = AgentSession.load(session.session_id)
            context_only = AgentSession.from_dict({**session.to_dict(), "record": []})
            for restored in (loaded, context_only):
                recovered = [message for message in restored.lc_messages if is_steer_message(message)]
                assert [message.id for message in recovered] == ids
                assert [message.additional_kwargs["follow_up_id"] for message in recovered] == [
                    receipt["follow_up_id"] for receipt in receipts]
                assert all(message.additional_kwargs["attachments"] == attachments for message in recovered)
            assert [event["type"] for event in events if event["type"] in {"tool_end", "steer_delivered"}] == [
                "tool_end", "tool_end", "steer_delivered", "steer_delivered"]
            assert not session.follow_ups_taken

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("missing", ["assistant", "tool"])
def test_record_tail_repairs_missing_entries_before_steer(monkeypatch, tmp_path, backend, missing):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            async def write():
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            session, _ = build([
                AIMessage(content="doing", tool_calls=[call("work")]), AIMessage(content="done"),
            ], [tool])

            async def before_request():
                if not session.follow_ups_taken:
                    await send(session, "add", mode="steer", turn_id=session.active_turn_id)

            before_model_request(monkeypatch, before_request)
            saved_ids = {}

            async def capture(event):
                if event["type"] == "steer_delivered":
                    saved_ids.update((entry["type"], entry["id"]) for entry in session.record if not is_steer_entry(entry))
                    session.record = [entry for entry in session.record if entry["type"] != missing]
                    session.record[-1]["display_detail"] = "keep this"

            assert await session.send_message("start", capture, max_rounds=2) == "done"
            assert [entry["type"] for entry in session.record] == ["user", "assistant", "tool", "user", "assistant"]
            assert [entry["content"] for entry in session.record if entry["type"] == "assistant"] == ["doing", "done"]
            assert session.record[3]["display_detail"] == "keep this"
            sibling = "assistant" if missing == "tool" else "tool"
            assert next(entry["id"] for entry in session.record if entry["type"] == sibling) == saved_ids[sibling]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("boundary", ["request_error", "invalid_output", "stop"])
def test_unsettled_steers_are_returned_before_the_first_input_is_rolled_back(monkeypatch, tmp_path, backend, boundary):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = build([AIMessage(content="" if boundary == "invalid_output" else "done")])
            bus = EventBus()
            events = []
            receipt = {}
            request_started = asyncio.Event()
            release = asyncio.Event()

            async def before_request():
                request_started.set()
                if boundary == "request_error":
                    raise RuntimeError("discard this request")
                if boundary == "stop":
                    await release.wait()

            before_model_request(monkeypatch, before_request)

            async def capture(event):
                await bus.emit_chat(event)
                events.append(event)
                if event["type"] == "stream_start":
                    await send(session, "existing")
                    receipt.update(await send(session, "add", mode="steer", turn_id=event["turn_id"]))
                if event["type"] == "steer_delivered":
                    assert (await send(session, "withdraw", command="follow_up_withdraw",
                                       follow_up_id=receipt["follow_up_id"]))["outcome"] == "follow_up_already_read"
                if event["type"] == "steer_returned":
                    active = bus.get_active_stream(session.session_id)
                    assert all(segment["type"] != "steer" for segment in active["segments"])

            if boundary == "stop":
                invocation = asyncio.create_task(session.send_message("first", capture))
                await asyncio.wait_for(request_started.wait(), 2)
                if backend == "off":
                    await session.abort()
                    release.set()
                    await asyncio.wait_for(invocation, 2)
                else:
                    await session.stop_checkpoint()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(invocation, 2)
            else:
                error = ModelOutputIntegrityError if boundary == "invalid_output" else RuntimeError
                with pytest.raises(error):
                    await session.send_message("first", capture)
            assert [item["content"] for item in session.follow_ups] == ["add", "existing"]
            assert all(item["mode"] == "queue" and item["turn_id"] is None for item in session.follow_ups)
            assert session.follow_ups_paused and not session.follow_ups_taken
            assert not any(is_steer_entry(entry) for entry in session.record)
            assert not any(is_steer_message(message) for message in session.lc_messages)
            returned = next(event for event in events if event["type"] == "steer_returned")
            assert (returned["message_id"], returned["follow_up_id"]) == (receipt["message_id"], receipt["follow_up_id"])
            assert "steers" not in (session.failed_turn or {})
            assert model.position == (0 if boundary in {"request_error", "stop"} else 1)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_settled_steer_does_not_requeue_after_side_effect(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            output = tmp_path / "effect.txt"

            async def write():
                if backend == "off":
                    saved = AgentSession.load(session.session_id)
                    assert not saved.follow_ups_taken and any(is_steer_entry(row) for row in saved.record)
                with output.open("a") as stream:
                    stream.write("once\n")
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            session, model = build([AIMessage(content="", tool_calls=[call("write")]), AIMessage(content="queued reply")], [tool])
            receipt = {}
            settle_save_entered = asyncio.Event()
            release_save = asyncio.Event()
            original_save = session.async_save

            async def save(*args, **kwargs):
                if (backend == "off" and kwargs.get("strict") and model.position == 1
                        and not session.follow_ups_taken and not settle_save_entered.is_set()):
                    settle_save_entered.set()
                    await release_save.wait()
                await original_save(*args, **kwargs)

            session.async_save = save

            async def before_request():
                if model.position == 1 and session.active_turn_id == initial_turn[0]:
                    raise RuntimeError("model failed after tool")

            before_model_request(monkeypatch, before_request)
            initial_turn = []

            async def capture(event):
                if event["type"] == "stream_start" and not initial_turn:
                    initial_turn.append(event["turn_id"])
                    await send(session, "next")
                    receipt.update(await send(session, "add", mode="steer", turn_id=event["turn_id"]))

                if event["type"] == "tool_start":
                    assert not session.follow_ups_taken

            from src.core.model_step_retry import ModelStepRetryPolicy, override_model_retry_runtime
            with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
                invocation = asyncio.create_task(session.send_message("first", capture, max_rounds=3))
                if backend == "off":
                    await asyncio.wait_for(settle_save_entered.wait(), 2)
                    assert not output.exists()
                    release_save.set()
                with pytest.raises(RuntimeError, match="model failed after tool"):
                    await asyncio.wait_for(invocation, 3)
            assert output.read_text() == "once\n"
            assert [item["content"] for item in session.follow_ups] == ["next"]
            assert session.follow_ups_paused and not session.follow_ups_taken

            cold = AgentSession.load(session.session_id)
            if backend == "off":
                assert not cold.record
                assert cold.failed_turn["retry_block_reason"] == "tool_started"
                assert cold.failed_turn["steers"] == [{"message_id": receipt["message_id"], "content": "add", "attachments": []}]
                assert (await send(session, "resume", command="follow_up_resume", version=session.follow_ups_version))["outcome"] == "resumed"
                await finish_queue(session)
            else:
                assert [row["id"] for row in cold.record if is_steer_entry(row)] == [receipt["message_id"]]
                assert (await send(session, "resume", command="follow_up_resume", version=session.follow_ups_version))["outcome"] == "follow_up_blocked"
            assert output.read_text() == "once\n"

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_checkpoint_discarded_tool_result_keeps_steer_in_node_output(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = build([AIMessage(content="", tool_calls=[call("never")])])

            async def capture(event):
                if event["type"] == "stream_start":
                    await send(session, "add", mode="steer", turn_id=event["turn_id"])

            await session.send_message("first", capture, max_rounds=1)
            assert model.position == 1
            assert [entry["type"] for entry in session.record] == ["user", "user", "assistant", "tool", "assistant"]
            assert is_steer_entry(session.record[1]) and session.record[-2]["tool_call_id"] == "never"
            assert not session.follow_ups_taken

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_cold_taken_without_model_output_returns_once(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = build()
            saved = []
            original = session._take_steers

            async def take_then_lose_process():
                result = await original()
                loaded = AgentSession.load(session.session_id)
                assert not any(is_steer_entry(row) for row in loaded.record)
                assert [item["message_id"] for item in loaded.follow_ups_taken] == [message.id for message in result]
                saved.append(loaded)
                raise RuntimeError("process ended before request")

            monkeypatch.setattr(session, "_take_steers", take_then_lose_process)
            # Prevent post-error cleanup to reproduce the abruptly stopped process.
            monkeypatch.setattr(session, "_finish_taken_follow_ups", no_op)
            monkeypatch.setattr(checkpoint_turns, "acknowledge_turn_result", no_op)

            async def capture(event):
                if event["type"] == "stream_start":
                    await send(session, "append", mode="steer", turn_id=event["turn_id"])

            with pytest.raises(RuntimeError, match="process ended before request"):
                await session.send_message("first", capture)
            assert model.position == 0 and len(saved) == 1
            cold = load_marked(session.session_id)
            taken = cold.follow_ups_taken[0]
            await cold.reconcile_follow_ups()
            await cold.reconcile_follow_ups()
            assert [item["message_id"] for item in cold.follow_ups] == [taken["message_id"]]
            assert cold.follow_ups_paused and not cold.follow_ups_taken and not cold._follow_up_reconciling

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_cold_checkpoint_committed_steer_survives_storage_outage_and_resync(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend) as saver:
            session, _ = build([AIMessage(content="done")])
            monkeypatch.setattr(session, "_settle_steers", no_op)
            monkeypatch.setattr(session, "_finish_taken_follow_ups", no_op)
            monkeypatch.setattr(checkpoint_turns, "acknowledge_turn_result", no_op)
            ids = []

            async def capture(event):
                if event["type"] == "stream_start":
                    await send(session, "next")
                    result = await send(session, "add", mode="steer", turn_id=event["turn_id"])
                    ids.append(result["message_id"])

            assert await session.send_message("first", capture) == "done"
            assert [item["message_id"] for item in session.follow_ups_taken] == ids
            # Simulate a disk image taken before the delivery record hit disk.
            session.record = [row for row in session.record if not is_steer_entry(row)]
            await session.async_save(force=True, strict=True)
            cold = load_marked(session.session_id)
            mgr = SimpleNamespace(get_session=lambda _: cold)
            with monkeypatch.context() as outage:
                async def unavailable(*_args, **_kwargs):
                    raise CheckpointUnavailableError()
                outage.setattr(saver, "aget_tuple", unavailable)
                await ws_handlers._refresh_snapshot_checkpoint(mgr, session.session_id)
                snapshot = ws_handlers._build_session_snapshot(cold, bus=EventBus())
                assert snapshot["follow_ups_blocked"] == "reconciling"
                assert [item["content"] for item in snapshot["follow_ups"]] == ["next"]
                assert (await send(cold, "resume", command="follow_up_resume",
                                   version=snapshot["follow_ups_version"]))["outcome"] == "follow_up_blocked"
                await cold.reconcile_follow_ups()
                assert cold.follow_ups_taken and cold._follow_up_dispatcher is None
                with pytest.raises(CheckpointUnavailableError):
                    await cold.delete_checkpoint()

            from src.agent import session as session_module
            persistence = session_module.SessionPersistenceManager()
            persistence._replay_pending_index = no_op
            persistence.register(cold)
            monkeypatch.setattr(session_module, "_PERSIST_INTERVAL", 0.002)
            persistence.start()
            try:
                async with asyncio.timeout(2):
                    while cold._follow_up_reconcile_task is not None or cold._follow_up_reconciling:
                        await asyncio.sleep(0.002)
            finally:
                await persistence.stop()
            assert cold.follow_ups_paused and not cold._follow_up_reconciling and not cold.follow_ups_taken
            assert [item["content"] for item in cold.follow_ups] == ["next"]
            assert [row["id"] for row in cold.record if is_steer_entry(row)] == ids
            assert [row["type"] for row in cold.record] == ["user", "user", "assistant"]
            assert (await cold._checkpoint_snapshot()).values["messages"][-1].content == "done"

    asyncio.run(scenario())


def test_safe_retry_replays_settled_steer_with_the_same_identity(monkeypatch, tmp_path):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, _ = build([AIMessage(content="first reply")])
            receipts = []

            async def capture(event):
                if event["type"] == "stream_start":
                    receipts.append(await send(session, "add", mode="steer", turn_id=event["turn_id"]))

            async def fail_after_model(*_args, **_kwargs):
                assert not session.follow_ups_taken
                raise RuntimeError("cannot finalize response")

            session._sync_messages = fail_after_model
            with pytest.raises(RuntimeError, match="cannot finalize response"):
                await session.send_message("first", capture)

            restored = AgentSession.load(session.session_id)
            assert restored.failed_turn["retryable"] and len(restored.failed_turn["steers"]) == 1
            _, model = build([AIMessage(content="retry reply")])
            restored.setup_graph(model, [])
            restored._check_and_compress_messages = no_op
            assert await restored.retry_failed_turn(restored.failed_turn["failure_id"]) == "retry reply"
            assert not restored.failed_turn and not restored.follow_ups
            replay = model.received_messages[0][-1]
            assert replay.id == receipts[0]["message_id"]
            assert replay.additional_kwargs["follow_up_id"] == receipts[0]["follow_up_id"]
            assert [row["content"] for row in restored.record] == ["first", "add", "retry reply"]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("failure", ["execution_limit", "content_safety"])
def test_settled_steer_follows_first_input_on_recoverable_paths(monkeypatch, tmp_path, backend, failure):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            from src.agent import session as session_module

            async def write():
                if failure == "content_safety":
                    await send(session, "blocked append", mode="steer", turn_id=session.active_turn_id)
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            session, model = build([AIMessage(content="doing", tool_calls=[call("work")])], [tool])
            if failure == "execution_limit":
                monkeypatch.setattr(session_module, "LANGGRAPH_RECURSION_LIMIT", 2)
            turns = []
            error = risk_error()

            async def before_request():
                if model.position:
                    raise error

            async def capture(event):
                if event["type"] == "stream_start":
                    turns.append(event["turn_id"])
                    await send(session, "next")
                    await send(session, "settled", mode="steer", turn_id=turns[-1])

            before_model_request(monkeypatch, before_request)
            assert await session.send_message("first", capture, max_rounds=5) == ""
            users = [row["content"] for row in session.record if row.get("type") == "user"]
            assert users == ["first", "settled"]
            assert [item["content"] for item in session.follow_ups] == {
                "execution_limit": ["next"],
                "content_safety": ["blocked append", "next"],
            }[failure]
            assert session.follow_ups_paused
            if failure == "content_safety":
                assert [message.content for message in session._safety_diagnostic_snapshot
                        if isinstance(message, HumanMessage)] == ["first", "settled", "blocked append"]

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("committed", [False, True])
def test_abort_reconciles_before_abandoning_native_thread(monkeypatch, tmp_path, backend, committed):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            def user_inputs(rows):
                return [row["content"] for row in rows if row["type"] == "user"]

            async def write():
                return "saved"

            tool = StructuredTool.from_function(coroutine=write, name="write", description="Fake write")
            response = AIMessage(content="doing", tool_calls=[call("work")]) if committed else AIMessage(content="late")
            session, model = build([response], [tool])
            # Simulate stop between a durable model node and JSON settlement.
            monkeypatch.setattr(session, "_settle_steers", no_op)
            callback_entered = asyncio.Event()
            release = asyncio.Event()

            async def before_request():
                if not committed or model.position == 1:
                    callback_entered.set()
                    await release.wait()
                    raise asyncio.CancelledError

            before_model_request(monkeypatch, before_request)

            async def capture(event):
                if event["type"] == "stream_start":
                    await send(session, "add", mode="steer", turn_id=event["turn_id"])

            task = asyncio.create_task(session.send_message("first", capture, max_rounds=3))
            await asyncio.wait_for(callback_entered.wait(), 2)
            await session.abort()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert session.session_checkpoint["abandoned"]
            assert not session.follow_ups_taken
            assert session.follow_ups_paused is (not committed)
            assert [item["content"] for item in session.follow_ups] == ([] if committed else ["add"])
            remaining = user_inputs(AgentSession.load(session.session_id).record)
            assert remaining in ([], ["first", "add"]) if committed else "add" not in remaining

    asyncio.run(scenario())


def test_history_consumers_keep_steer_with_its_turn():
    first = {"id": "msg_00001", "type": "user", "content": "好"}
    steer = {"id": "msg_00002", "type": "user", "content": "检查参数", "input_kind": "steer", "follow_up_id": "fu_a"}
    answer = {"id": "msg_00003", "type": "assistant", "content": "已检查"}
    next_turn = {"id": "msg_00004", "type": "user", "content": "下一轮"}
    session = AgentSession(agent_type="test")
    session.record = [first, steer, answer]
    assert history_cut([first, answer, steer, next_turn], answer["id"], through_answer=True) == (answer, 3)

    session._restore_lc_from_record()
    user, appended, reply = session.lc_messages
    invalid = AIMessage(content="", tool_calls=[call("bad")])
    result = ToolMessage(content=tool_failure_content("invalid_argument", "arguments_invalid", "invalid", "fix_arguments"),
                         tool_call_id="bad", status="error")
    transcript = [user, invalid, result, appended]
    assert repeats_invalid_call(transcript, [call("bad")])
    blocked = result.model_copy(update={
        "content": tool_failure_content("invalid_argument", "repeated_invalid_call", "blocked", "stop"),
    })
    assert last_batch_repeated_invalid([user, invalid, blocked, appended])
    following = HumanMessage(content="next")
    assert ReactiveCompactStrategy().discard_oldest_round([*transcript, reply, following]) == [following]
    assert FullCompactStrategy()._find_protected_tool_round_start(
        [user, appended, invalid, result], start_index=0,
    ) == 0
    assert session.checkpoint_recovery_info(SimpleNamespace(values={"messages": [user, invalid, appended]}))[
        "unknown_tool_calls"][0]["tool_call_id"] == "bad"

    async def check_inputs():
        session.record.append(next_turn)
        assert (await session.checkpoint_history())["inputs"] == [{"message_id": first["id"]}, {"message_id": next_turn["id"]}]
        target, prefix = await session._branch_fork_point(user_index=2)
        assert target == next_turn and prefix == [first, steer, answer]

    asyncio.run(check_inputs())


def test_safety_diagnostic_probes_all_current_inputs():
    class Probe:
        async def ainvoke(self, messages):
            if any(message.content == "blocked" for message in messages):
                raise risk_error()

    messages = [HumanMessage(content="older"), AIMessage(content="past"), HumanMessage(content="blocked"),
                HumanMessage(content="steer", additional_kwargs={"df_input_kind": "steer"})]
    result = asyncio.run(ContentSafetyDiagnostic(Probe(), messages).diagnose())
    assert result.triggered_by == "user_message"


def test_steer_events_are_revisioned_and_survive_backpressure(monkeypatch):
    async def scenario():
        from src.web import event_bus as module

        monkeypatch.setattr(module, "_WS_QUEUE_SIZE", 1)
        bus = EventBus()
        socket = object()
        connection = _WsConnection(socket)
        bus._connections[id(socket)] = connection
        bus._session_subscribers["room"] = {id(socket)}
        await bus.emit_chat({"type": "stream_start", "session_id": "room"})
        entry = {"id": "msg_00001", "type": "user", "input_kind": "steer"}
        await bus.emit_chat({"type": "steer_delivered", "session_id": "room", "record_entry": entry})
        await bus.emit_chat({"type": "steer_returned", "session_id": "room", "message_id": entry["id"]})
        assert bus.get_session_revision("room") == 3
        assert connection.pending_count == 3
        assert bus.get_active_stream("room")["segments"] == []

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", BACKENDS)
def test_serialization_during_steer_transitions_is_consistent(monkeypatch, tmp_path, backend):
    async def scenario():
        from threading import Event

        async with runtime(monkeypatch, tmp_path, backend):
            session, _ = build([AIMessage(content="done")])
            finished = Event()
            message_id = None

            def flush_loop():
                count = 0
                while not finished.is_set():
                    snapshot = deepcopy(session.to_dict())
                    pending = {item["message_id"] for item in snapshot["follow_ups"]}
                    taken = {item["message_id"] for item in snapshot["follow_ups_taken"]}
                    delivered = {entry["id"] for entry in snapshot["record"] if is_steer_entry(entry)}
                    assert not pending.intersection(taken | delivered)
                    if message_id is not None:
                        assert message_id in (pending | taken | delivered)
                    count += 1
                    finished.wait(0.001)
                return count

            async def capture(event):
                nonlocal message_id
                if event["type"] == "stream_start":
                    result = await send(session, "add", mode="steer", turn_id=event["turn_id"])
                    message_id = result["message_id"]

            flush = asyncio.create_task(asyncio.to_thread(flush_loop))
            try:
                await session.send_message("first", capture)
            finally:
                finished.set()
            assert await flush > 0
            on_disk = AgentSession.load(session.session_id)
            assert not on_disk.follow_ups and not on_disk.follow_ups_taken
            assert [entry["id"] for entry in on_disk.record if is_steer_entry(entry)] == [message_id]

    asyncio.run(scenario())
