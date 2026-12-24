"""U1-A queue lifecycle, crash receipts and WebSocket contracts."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import sys
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.errors import GraphRecursionError
from openai import BadRequestError

import src.config as config
import src.agent.session as session_module
from src.agent import turn_activity
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.session import AgentSession
from src.agent.session_lifecycle import SessionLifecycleMixin
from src.cli_agent.session_factory import session_runtime_info
from src.core import tool_execution
from src.core.tool_resolution import pending_tool_resolution
from src.session_runtime.errors import RuntimeUnavailableError
from src.web import ws_handlers
from src.web.event_bus import EventBus, _WsConnection
from tests.test_checkpoint_stop import eventually
from tests.test_checkpoint_stop_web import Bus, Socket
from tests.test_session_checkpoint import install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel

pytestmark = pytest.mark.storage


@asynccontextmanager
async def runtime(monkeypatch, tmp_path, backend):
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
    monkeypatch.setattr(turn_activity, "ensure_accepting_user_turns", lambda: None)
    if backend == "off":
        monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
        yield None
    else:
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            yield saver


def build(responses=(), tools=()):
    session = AgentSession(agent_type="test")
    model = ScriptedModel(responses=list(responses))
    session.setup_graph(model, list(tools))
    session._check_and_compress_messages = no_op
    return session, model


async def send(session, ref, *, mode="queue", turn_id=None, content=None, command="follow_up", **data):
    return await session.apply_follow_up_command(command, {
        "content": content or ref, "mode": mode, "turn_id": turn_id, "client_ref": ref, **data,
    })


async def finish_queue(session):
    task = session._follow_up_dispatcher
    if task:
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 3)


def before_model_request(monkeypatch, callback):
    """Enter after the node has taken this request's inputs."""
    original = tool_execution.run_managed_async
    async def observe(function, *args, operation, is_model=False, **kwargs):
        if is_model:
            await callback()
        return await original(function, *args, operation=operation, is_model=is_model, **kwargs)
    monkeypatch.setattr(tool_execution, "run_managed_async", observe)


def load_marked(session_id):
    cold = AgentSession.load(session_id)
    SessionLifecycleMixin._normalize_loaded_status(SimpleNamespace(), cold)
    return cold


@pytest.mark.parametrize("boundary", ["stop_empty", "fail_empty", "stop_nonempty"])
def test_interrupted_turn_only_pauses_pending_follow_ups(monkeypatch, tmp_path, boundary):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, _ = build([AIMessage(content="answer"), AIMessage(content="answer")])
            starts, changes = [], []
            queued = None
            interrupted = False

            async def capture(event):
                nonlocal queued
                if event["type"] == "stream_start":
                    starts.append(event)
                    if len(starts) == 1 and boundary == "stop_nonempty":
                        queued = await send(session, "pending")
                if event["type"] == "follow_ups":
                    changes.append(event)

            async def interrupt_first_request():
                nonlocal interrupted
                if interrupted:
                    return
                interrupted = True
                if boundary == "fail_empty":
                    raise RuntimeError("synthetic model failure")
                await session.abort()

            before_model_request(monkeypatch, interrupt_first_request)
            session._default_event_callback = capture
            if boundary == "fail_empty":
                from src.core.model_step_retry import ModelStepRetryPolicy, override_model_retry_runtime
                with override_model_retry_runtime(policy=ModelStepRetryPolicy(budget_seconds=0)):
                    with pytest.raises(RuntimeError, match="synthetic model failure"):
                        await session.send_message("first")
            else:
                await session.send_message("first")

            snapshot = session.follow_up_snapshot()
            if boundary == "stop_nonempty":
                assert queued["outcome"] == "queue"
                assert len(starts) == 1
                assert snapshot["follow_ups_paused"] is True
                assert [item["id"] for item in snapshot["follow_ups"]] == [queued["follow_up_id"]]
                result = await send(session, "withdraw", command="follow_up_withdraw", follow_up_id=queued["follow_up_id"])
                assert result["outcome"] == "withdrawn"
                assert changes[-1]["items"] == [] and changes[-1]["paused"] is False
                assert changes[-1]["version"] == snapshot["follow_ups_version"] + 1
                persisted = AgentSession.load(session.session_id)
                assert persisted.to_dict()["follow_ups_paused"] is False
            else:
                assert snapshot["follow_ups"] == [] and snapshot["follow_ups_paused"] is False
                assert snapshot["follow_ups_version"] == 0

            result = await send(session, "next", command="message")
            assert result["outcome"] == "started"
            await finish_queue(session)
            assert len(starts) == 2 and starts[-1]["client_ref"] == "next"
            assert session.record[-2]["id"] == result["message_id"]
            assert session.get_last_assistant_message() == "answer"

    asyncio.run(scenario())


def test_load_treats_legacy_empty_paused_queue_as_unpaused():
    data = AgentSession(agent_type="test").to_dict()
    data.update(follow_ups_paused=True, follow_ups_version=7)
    session = AgentSession.from_dict(data)
    assert session.to_dict()["follow_ups_paused"] is False
    assert session.follow_up_snapshot()["follow_ups_version"] == 7


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_unread_steers_go_to_head_and_dispatch_without_a_socket(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = build(AIMessage(content=f"answer {i}") for i in range(4))
            starts, receipts = [], {}

            async def capture(event):
                if event["type"] != "stream_start":
                    return
                starts.append(event)
                if len(starts) == 1:
                    receipts["queue"] = await send(session, "queue")

            async def during_first_request():
                if model.position == 0:
                    turn = session.active_turn_id
                    receipts["steer1"] = await send(session, "steer1", mode="steer", turn_id=turn)
                    receipts["steer2"] = await send(session, "steer2", mode="steer", turn_id=turn, content="steer1")

            before_model_request(monkeypatch, during_first_request)
            session._default_event_callback = capture
            assert await session.send_message("initial") == "answer 0"
            await finish_queue(session)
            users = [row for row in session.record if row["type"] == "user"]
            assert [row["content"] for row in users] == ["initial", "steer1", "steer1", "queue"]
            assert [event["client_ref"] for event in starts] == [None, "steer1", "steer2", "queue"]
            assert len({event["turn_id"] for event in starts}) == 4
            assert [event["user_message"]["id"] for event in starts] == [row["id"] for row in users]
            for index, key in enumerate(("steer1", "steer2", "queue"), 1):
                assert users[index]["id"] == receipts[key]["message_id"]
                assert model.received_messages[index][-1].id == receipts[key]["message_id"]
            from src.agent.session_history import history_cut
            assert history_cut(session.record, receipts["steer1"]["message_id"])[0] == users[1]
            assert not session.follow_ups and not session.follow_ups_paused
            assert session.active_turn_id is None and turn_activity.snapshot()["quiescent"]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_external_wait_converts_steer_and_blocks_commands(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            async def request_approval():
                turn = session.active_turn_id
                assert (await send(session, "later", mode="steer", turn_id=turn))["outcome"] == "steer"
                return pending_tool_resolution(tool_call_id="approval", name="approve", metadata={"kind": "test"})

            approve = StructuredTool.from_function(coroutine=request_approval, name="approve", description="Ask approval")
            session, model = build([
                AIMessage(content="", tool_calls=[{"id": "approval", "name": "approve", "args": {}}]),
                AIMessage(content="approved"), AIMessage(content="next reply"),
            ], [approve])
            turn_ids = []

            async def callback(event):
                if event["type"] == "stream_start":
                    turn_ids.append(event["turn_id"])

            session._default_event_callback = callback
            await session.send_message("approve first")
            assert [(item["mode"], item["turn_id"]) for item in session.follow_ups] == [("queue", None)]
            assert session.follow_up_snapshot()["follow_ups_blocked"] == "tool_resolution"
            assert (await send(session, "blocked"))["outcome"] == "follow_up_blocked"
            assert (await send(session, "blocked-resume", command="follow_up_resume",
                               version=session.follow_ups_version))["outcome"] == "follow_up_blocked"
            assert model.position == 1
            assert len(turn_ids) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["off", "sqlite"])
def test_stop_before_first_model_atomically_restores_queue_head(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = build([AIMessage(content="reply")])
            first_start = True

            async def callback(event):
                nonlocal first_start
                if event["type"] != "stream_start" or not first_start:
                    return
                first_start = False
                cold = AgentSession.load(session.session_id)
                assert cold.follow_ups[0]["state"] == "starting"
                assert cold.record[-1]["id"] == cold.follow_ups[0]["message_id"]
                withdrawal = await send(session, "racing-withdraw", command="follow_up_withdraw",
                                        follow_up_id=cold.follow_ups[0]["id"])
                assert withdrawal["outcome"] == "follow_up_already_read"
                await session.stop_checkpoint()

            session._default_event_callback = callback
            result = await send(session, "first")
            await finish_queue(session)
            assert model.position == 0
            cold = load_marked(session.session_id)
            assert (cold.follow_ups[0]["state"], cold.follow_ups[0]["message_id"]) == ("pending", result["message_id"])
            assert cold.follow_ups_paused and not cold.record
            version = session.follow_ups_version
            resumed = await send(session, "resume", command="follow_up_resume", version=version)
            assert resumed["outcome"] == "resumed"
            stale = await send(session, "resume-again", command="follow_up_resume", version=version)
            assert stale["outcome"] == "follow_up_invalid"
            await finish_queue(session)
            assert model.position == 1
            assert [row["id"] for row in session.record if row["type"] == "user"] == [result["message_id"]]
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_stop_after_native_input_commit_before_first_model(monkeypatch, tmp_path, backend):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, backend) as saver:
            session, model = build([AIMessage(content="must not run")])
            entered = asyncio.Event()
            previous = session._follow_up_first_model_started

            async def stop_before_request():
                assert await saver.aget_tuple(session._checkpoint_config()) is not None
                entered.set()
                await session.abort()
                await previous()

            monkeypatch.setattr(session, "_follow_up_first_model_started", stop_before_request)
            accepted = await send(session, "first")
            await finish_queue(session)
            cold = AgentSession.load(session.session_id)
            assert entered.is_set() and model.position == 0
            assert not cold.record and cold.session_checkpoint["abandoned"] is True
            assert cold.follow_ups_paused and len(cold.follow_ups) == 1
            assert cold.follow_ups[0]["message_id"] == accepted["message_id"]
    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["off-before", "off-after", "sqlite-unreceived", "sqlite-unknown", "sqlite-received"])
def test_cold_starting_reconciliation_uses_native_receipt(monkeypatch, tmp_path, case):
    async def scenario():
        backend, boundary = case.split("-")
        async with runtime(monkeypatch, tmp_path, backend) as saver:
            session, _ = build()
            session.follow_ups_paused = True
            result = await send(session, "starting")
            turn_id = "native-input"
            with session._follow_up_state_lock:
                session.follow_ups = [{**session.follow_ups[0], "state": "starting"}]
                if boundary != "before":
                    entry = {"id": result["message_id"], "type": "user", "content": "starting"}
                    if saver is not None:
                        entry["input_receipt"] = {"state": "preparing", "turn_id": turn_id}
                        session.session_checkpoint = {"thread_id": f"{session.session_id}:{turn_id}",
                                                      "turn_id": turn_id, "record_offset": 1, "message_offset": 1}
                    session.record.append(entry)
            if boundary == "received":
                checkpoint = empty_checkpoint()
                checkpoint["channel_values"]["__start__"] = {
                    "session_id": session.session_id, "metadata": {"checkpoint_turn_id": turn_id},
                }
                checkpoint["channel_versions"]["__start__"] = saver.get_next_version(None, None)
                native_config = session._checkpoint_config()
                native_config["configurable"]["checkpoint_ns"] = ""
                await saver.aput(native_config, checkpoint, {"source": "input", "step": -1, "parents": {}},
                                 checkpoint["channel_versions"])
            await session.async_save(force=True, strict=True)
            cold = load_marked(session.session_id)
            assert cold.follow_up_snapshot()["follow_ups_blocked"] == "reconciling"
            if boundary == "unknown":
                with monkeypatch.context() as outage:
                    async def unavailable(*_args):
                        raise CheckpointUnavailableError("fake storage unavailable")
                    outage.setattr(saver, "aget_tuple", unavailable)
                    await cold.reconcile_follow_ups()
                    assert cold.follow_ups[0]["state"] == "starting"
                    assert (await send(cold, "resume-unknown", command="follow_up_resume",
                                       version=cold.follow_ups_version))["outcome"] == "follow_up_blocked"
                    await cold.reconcile_follow_ups()
            await cold.reconcile_follow_ups()
            assert cold._follow_up_dispatcher is None
            reloaded = AgentSession.load(session.session_id)
            if boundary == "received":
                assert not cold.follow_ups_paused and not reloaded.follow_ups_paused and not reloaded.follow_ups
                assert reloaded.record[-1]["input_receipt"]["state"] == "received"
            else:
                assert cold.follow_ups_paused and reloaded.follow_ups_paused
                assert reloaded.follow_ups[0]["state"] == "pending"
                assert reloaded.follow_ups[0]["message_id"] == result["message_id"]
                assert not reloaded.record
    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["execution_limit", "content_safety", "exception"])
def test_incomplete_turn_pauses_queue_without_using_reply_text(monkeypatch, tmp_path, failure):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, _ = build()

            class FailedGraph:
                async def astream_events(self, *_args, **_kwargs):
                    yield {"event": "on_chat_model_start"}
                    if failure == "execution_limit":
                        raise GraphRecursionError("limit")
                    if failure == "content_safety":
                        raise BadRequestError("Content Exists Risk", response=SimpleNamespace(
                            status_code=400, headers={}, request=None), body=None)
                    raise RuntimeError("provider failed")

            session.compiled_graph = FailedGraph()

            async def callback(event):
                if event["type"] == "stream_start":
                    queued = await send(session, "next")
                    assert queued["outcome"] == "queue"

            if failure == "exception":
                with pytest.raises(RuntimeError, match="provider failed"):
                    await session.send_message("first", callback)
            else:
                assert await session.send_message("first", callback) == ""
            assert session.follow_ups[0]["content"] == "next"
            assert session.follow_ups_paused and session._follow_up_dispatcher is None
    asyncio.run(scenario())


def test_routing_and_inbox_contention_leave_admission_balanced(monkeypatch, tmp_path):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, model = build(AIMessage(content="ok") for _ in range(5))
            started, release = asyncio.Event(), asyncio.Event()
            starts = []

            async def callback(event):
                if event["type"] == "stream_start":
                    starts.append(event["user_message"]["content"])
                    if starts[-1] == "ordinary":
                        started.set()
                        await release.wait()

            session._default_event_callback = callback
            async with session._invocation_scope():
                absent = await send(session, "maintenance", mode="steer")
                assert absent["outcome"] == "queue"
                assert session.active_turn_id is None
                assert turn_activity.snapshot()["admitted_user_turns"] == 0
            await finish_queue(session)
            ordinary = asyncio.create_task(session.send_message("ordinary"))
            await asyncio.wait_for(started.wait(), 2)
            try:
                assert (await send(session, "unbound", mode="steer"))["outcome"] == "queue"
                session._close_follow_up_receipt()
                assert (await send(session, "closed", mode="steer", turn_id=session.active_turn_id))["outcome"] == "queue"
                assert (await send(session, "busy-message", command="message"))["outcome"] == "queue"
            finally:
                release.set()
            await ordinary
            await finish_queue(session)
            assert starts == ["maintenance", "ordinary", "unbound", "closed", "busy-message"]
            assert model.position == 5 and turn_activity.snapshot()["quiescent"]
    asyncio.run(scenario())


def test_inbox_waiter_keeps_priority_over_scheduled_queue(monkeypatch, tmp_path):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, model = build([AIMessage(content="inbox reply"), AIMessage(content="queue reply")])
            session.start_consumer()
            try:
                async with session._invocation_scope():
                    pending = await send(session, "queued")
                    inbox = asyncio.create_task(session.enqueue("agent report", priority=1, source="agent:test",
                                                                wait_reply=True))
                    await eventually(lambda: session._invoke_waiters == 1)
                    assert pending["outcome"] == "queue"
                    assert turn_activity.snapshot()["admitted_user_turns"] == 0
                assert await asyncio.wait_for(inbox, 2) == "inbox reply"
                await finish_queue(session)
                assert [row["content"] for row in session.record if row["type"] == "user"] == ["agent report", "queued"]
                assert model.position == 2 and turn_activity.snapshot()["quiescent"]
            finally:
                await session.stop_consumer()
    asyncio.run(scenario())


def test_failed_write_with_visible_rename_is_verified_before_reply(monkeypatch, tmp_path):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, _ = build()
            session.follow_ups_paused = True
            original = session.save
            attempts = []

            def uncertain_save():
                original()
                attempts.append(session.storage_revision)
                if len(attempts) == 1:
                    raise OSError("synthetic fsync failure after rename")

            monkeypatch.setattr(session, "save", uncertain_save)
            result = await send(session, "once")
            assert attempts == [attempts[0], attempts[0]]
            assert result["outcome"] == "queue"
            cold = AgentSession.load(session.session_id)
            assert cold.follow_up_snapshot()["follow_up_results"] == [result]
            assert len(cold.follow_ups) == 1
    asyncio.run(scenario())


def test_drain_refusal_returns_admission_and_pauses(monkeypatch, tmp_path):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, model = build([AIMessage(content="unused")])
            events = []
            async def capture(event):
                events.append(event)
            session._default_event_callback = capture
            async with session._invocation_scope():
                result = await send(session, "pending")
                def drain():
                    raise turn_activity.RuntimeDraining(15)
                monkeypatch.setattr(turn_activity, "ensure_accepting_user_turns", drain)
            await finish_queue(session)
            assert session.follow_ups[0]["message_id"] == result["message_id"]
            assert session.follow_ups_paused and model.position == 0
            assert any(event.get("code") == "runtime_draining" and event["terminal"] is False for event in events)
            assert turn_activity.snapshot()["quiescent"]
    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["saved_model", "checkpoint_preflight", "checkpoint_projection"])
def test_dispatch_preparation_failure_keeps_head_paused_and_notifies_ws(monkeypatch, tmp_path, failure):
    async def scenario():
        backend = "off" if failure == "saved_model" else "sqlite"
        async with runtime(monkeypatch, tmp_path, backend):
            session, model = build([AIMessage(content="after resume")])
            bus = Bus()
            monkeypatch.setattr(ws_handlers, "event_bus", bus)
            session._default_event_callback = bus.emit_chat
            manager = SimpleNamespace(get_session=lambda _session_id: session)
            socket = Socket({"session_id": session.session_id}, [
                {"type": "message", "content": "keep this", "client_ref": "ordinary"},
            ])
            attempts = []
            if failure == "saved_model":
                import src.session_runtime.activation as activation
                error = RuntimeUnavailableError("已保存模型暂不可用")
                target, name = activation, "check_saved_native_model"
            elif failure == "checkpoint_preflight":
                error = CheckpointUnavailableError("SQLite 暂不可用")
                target, name = sys.modules["src.agent.checkpoint_storage"], "require_checkpoint_available"
            else:
                error = CheckpointUnavailableError("原生历史投影暂不可用")
                target, name = session, "refresh_checkpoint_projection"

            with monkeypatch.context() as unavailable:
                original = getattr(target, name)

                def fail():
                    attempts.append((error.code, session._invoke_lock.locked(), session.follow_ups[0]["state"]))
                    raise error

                async def fail_storage():
                    fail()

                async def fail_projection(*, persist=True, allow_active=False):
                    if session._invoke_lock.locked() and not session.invocation_active:
                        assert persist is False
                        fail()
                    return await original(persist=persist, allow_active=allow_active)

                if failure == "saved_model":
                    unavailable.setattr(target, name, lambda _session: fail())
                else:
                    unavailable.setattr(target, name, fail_storage if failure == "checkpoint_preflight" else fail_projection)

                await ws_handlers.handle_chat_ws(socket, SimpleNamespace(session_manager=manager))
                await eventually(lambda: any(e["type"] == "follow_up_result" for e in bus.events))
                await finish_queue(session)
                receipt = next(e for e in bus.events if e["type"] == "follow_up_result")
                assert receipt["outcome"] == "started" and receipt["client_ref"] == "ordinary"
                notices = [e for e in bus.events if e["type"] == "error"]
                assert [(e["code"], e["message"], e["terminal"]) for e in notices] == [
                    (error.code, str(error), False)
                ]
                paused = next(e for e in bus.events if e["type"] == "follow_ups" and e["paused"])
                assert bus.events.index(receipt) < bus.events.index(paused) < bus.events.index(notices[0])
                restored = AgentSession.load(session.session_id)
                assert restored.follow_ups_paused and not restored.record
                assert [(item["id"], item["state"]) for item in restored.follow_ups] == [
                    (receipt["follow_up_id"], "pending")
                ]
                async with session._invocation_scope():
                    pass
                await finish_queue(session)
                assert attempts == [(error.code, True, "pending")] and model.position == 0
                assert turn_activity.snapshot()["quiescent"]

            result = await send(session, "resume", command="follow_up_resume", version=session.follow_ups_version)
            assert result["outcome"] == "resumed"
            await finish_queue(session)
            assert model.position == 1 and not session.follow_ups
            assert [row["id"] for row in session.record if row["type"] == "user"] == [receipt["message_id"]]
    asyncio.run(scenario())


def test_targeted_withdrawal_durable_result_window_and_flush(monkeypatch, tmp_path):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session, _ = build()
            session.follow_ups_paused = True
            bus = Bus()
            monkeypatch.setattr(ws_handlers, "event_bus", bus)
            sent = []
            bus.enqueue_to_ws = lambda ws, data: sent.append((ws, data))
            first, second = object(), object()
            attachment = {"name": "a.txt", "absolute_path": "/tmp/a.txt"}
            a = await send(session, "a", content="/tmp/a.txt", attachments=[attachment])
            b = await send(session, "b", content="/tmp/a.txt", attachments=[attachment])
            assert a["message_id"] != b["message_id"] and a == await send(session, "a")
            await asyncio.gather(
                ws_handlers._process_follow_up_command(first, session, session.session_id, "follow_up_withdraw",
                                                      {"client_ref": "undo-a", "follow_up_id": a["follow_up_id"]}),
                session.async_save(force=True, strict=True),
                asyncio.to_thread(session.to_dict),
            )
            await ws_handlers._process_follow_up_command(second, session, session.session_id, "follow_up_withdraw",
                                                         {"client_ref": "undo-again", "follow_up_id": a["follow_up_id"]})
            assert [ws for ws, event in sent if event["type"] == "follow_up_withdrawn"] == [first]
            cold = AgentSession.load(session.session_id)
            snapshot = ws_handlers._build_session_snapshot(cold, bus=bus)
            receipt = next(row for row in snapshot["follow_up_results"] if row["client_ref"] == "undo-a")
            assert receipt["content"] == "/tmp/a.txt" and receipt["attachments"] == [attachment]
            assert [item["id"] for item in cold.follow_ups] == [b["follow_up_id"]]
            # Only the bounded result window is pruned. Loading never resends entries.
            original = session.async_save
            session.async_save = no_op
            for i in range(51):
                await send(session, f"invalid-{i}", mode="invalid")
            session.async_save = original
            await session.async_save(force=True, strict=True)
            cold = load_marked(session.session_id)
            await cold.reconcile_follow_ups()
            assert len(cold.follow_up_results) == 50
            assert cold.follow_up_results[0]["client_ref"] == "invalid-1"
            assert len(cold.follow_ups) == 1 and cold._follow_up_dispatcher is None
    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["cli", "workflow", "cron", "sub", "roundtable"])
def test_ineligible_sessions_and_roundtable_connection(monkeypatch, tmp_path, kind):
    async def scenario():
        async with runtime(monkeypatch, tmp_path, "off"):
            session = AgentSession(agent_type="test")
            if kind == "cli":
                session.runtime_kind = "cli_claude"
            elif kind == "workflow":
                session.runtime_scope = "workflow"
            elif kind == "cron":
                session._checkpoint_kind = "cron"
            elif kind == "sub":
                session.session_type = "sub"
            bus = Bus()
            monkeypatch.setattr(ws_handlers, "event_bus", bus)
            data = {"type": "follow_up", "client_ref": "ref", "mode": "queue", "content": "hello"}
            if kind == "roundtable":
                ws = Socket({"roundtable_id": "room"}, [data])
                await ws_handlers.handle_chat_ws(ws, SimpleNamespace(session_manager=object()))
            else:
                await ws_handlers._process_follow_up_command(object(), session, session.session_id, "follow_up", data)
                assert session_runtime_info(session)["capabilities"]["queue"] is False
                assert session_runtime_info(session)["capabilities"]["steer"] is False
            assert bus.events[-1]["code"] == "follow_up_unavailable"
            assert bus.events[-1]["client_ref"] == "ref" and bus.events[-1]["terminal"] is False
    asyncio.run(scenario())


def test_queue_capability_setting_and_follow_up_message_id_high_water():
    from src.settings.catalog import list_settings_sections

    session = AgentSession(agent_type="test")
    assert session_runtime_info(session)["capabilities"]["queue"] is True
    assert session_runtime_info(session)["capabilities"]["steer"] is True
    assert any(section["id"] == "general" for section in list_settings_sections())
    legacy = session.to_dict()
    legacy.pop("message_id_high_water")
    legacy["follow_ups"] = [{"message_id": "msg_00080", "seq": 9}]
    legacy["follow_ups_taken"] = [{"message_id": "msg_00082", "seq": 11}]
    restored = AgentSession.from_dict(legacy)
    assert restored._next_message_id() == "msg_00083"
    assert restored.follow_ups_seq == 11


def test_follow_up_events_survive_backpressure_without_stream_revision(monkeypatch):
    async def scenario():
        from src.web import event_bus as event_module
        monkeypatch.setattr(event_module, "_WS_QUEUE_SIZE", 1)
        bus = EventBus()
        ws = object()
        connection = _WsConnection(ws)
        bus._connections[id(ws)] = connection
        bus._session_subscribers["room"] = {id(ws)}
        await bus.emit_chat({"type": "stream_start", "session_id": "room"})
        await bus.emit_chat({"type": "follow_ups", "session_id": "room", "version": 2})
        assert bus.get_session_revision("room") == 1
        assert connection.pending_count == 2
        for name in ("follow_up_result", "follow_up_withdrawn"):
            private = _WsConnection(ws)
            bus._connections[id(ws)] = private
            private.enqueue(json.dumps({"type": "token"}), "token")
            assert bus.enqueue_to_ws(ws, {"type": name, "session_id": "room"})
            assert private.pending_count == 2
    asyncio.run(scenario())
