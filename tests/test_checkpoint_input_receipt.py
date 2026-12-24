"""An unaccepted preparation input stays visible, but never enters history."""
from __future__ import annotations

import asyncio
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import src.config as config
from src.agent.session import AgentSession
from tests.test_session_checkpoint import build_session, install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel


# Exercise both histories and both failure paths for main and sub sessions.
# The later fatal case also verifies prior usage on each backend.
@pytest.mark.parametrize("backend,later,failure,session_type", [
    ("sqlite", False, "stop", "main"),
    ("sqlite", True, "fatal", "main"),
    ("sqlite", False, "fatal", "sub"),
    ("sqlite", True, "stop", "main"),
    ("sqlite", False, "stop", "sub"),
    ("sqlite", True, "fatal", "sub"),
])
def test_preparation_input_not_received_and_direct_resend_enters_model_once(monkeypatch, tmp_path, backend, later, failure, session_type):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="previous answer")])
            session.session_type = session_type
            if later:
                await session.send_message("previous input")
            prepared, release = asyncio.Event(), asyncio.Event()

            async def compression():
                prepared.set()
                await release.wait()
                # A fatal preparation attempt can already have consumed usage.
                session._llm_call_count += 1
                raise RuntimeError("private preparation detail")

            session._check_and_compress_messages = compression
            events = []

            async def callback(event):
                events.append(deepcopy(event))

            invocation = asyncio.create_task(session.send_message("resend this", callback))
            try:
                await asyncio.wait_for(prepared.wait(), 5)
                disk = AgentSession.load(session.session_id)
                entry = disk.record[-1]
                assert entry["content"] == "resend this" and entry["input_receipt"]["state"] == "preparing"
                message_id = entry["id"]
                if failure == "stop":
                    await session.stop_checkpoint()
                else:
                    release.set()
                outcome = (await asyncio.gather(invocation, return_exceptions=True))[0]
                if failure == "fatal":
                    assert getattr(outcome, "code", None) == "input_not_received"
                    assert session._llm_call_count == (2 if later else 1)
                entry = next(item for item in session.record if item["id"] == message_id)
                assert entry["input_receipt"]["state"] == "not_received"
                assert "branch_id" not in entry["input_receipt"]
                receipt = next(item for item in events if item["type"] == "input_receipt")
                assert receipt["code"] == "input_not_received" and receipt["message_id"] == message_id
                assert receipt["message"] == "本次输入未被接收，需要重新发送"
                assert "private preparation detail" not in str(receipt)
                assert [item["outcome"] for item in events if item["type"] == "stream_end"] == ["cancelled" if failure == "stop" else "failed"]
                assert not any(isinstance(item, HumanMessage) and item.content == "resend this" for item in session.lc_messages)
                assert not any(item.get("content") == "resend this" for item in session.context["messages"])
                cold = AgentSession.load(session.session_id)
                assert not any(isinstance(item, HumanMessage) and item.content == "resend this" for item in cold.lc_messages)
                status = await cold.checkpoint_status()
                assert status["input_receipts"][0]["message_id"] == message_id
                model = ScriptedModel(responses=[AIMessage(content="accepted now")])
                session.setup_graph(model, [])
                session._check_and_compress_messages = no_op
                assert await session.send_message("resend this") == "accepted now"
                assert sum(isinstance(item, HumanMessage) and item.content == "resend this" for item in model.received_messages[-1]) == 1
                entries = [item for item in session.record if item.get("type") == "user" and item["content"] == "resend this"]
                assert [item["input_receipt"]["state"] for item in entries] == ["not_received", "received"]
                assert entries[0]["id"] != entries[1]["id"]
            finally:
                release.set()
                if not invocation.done():
                    invocation.cancel()
                await asyncio.gather(invocation, return_exceptions=True)
    asyncio.run(scenario())


def test_all_record_and_context_restore_paths_exclude_unaccepted_inputs():
    receipt = lambda state, turn: {"state": state, "turn_id": turn, "branch_id": "main"}
    entries = [
        {"id": "msg_00001", "type": "user", "content": "legacy"},
        {"id": "msg_00002", "type": "user", "content": "unreceived", "input_receipt": receipt("not_received", "a")},
        {"id": "msg_00003", "type": "user", "content": "unconfirmed", "input_receipt": receipt("preparing", "b")},
        {"id": "msg_00004", "type": "user", "content": "accepted", "input_receipt": receipt("received", "c")},
        {"id": "msg_00005", "type": "user", "content": "invalid", "input_receipt": {"state": "received"}},
    ]
    for record in (True, False):
        payload = {"session_id": "receipt-filter", "agent_type": "test"}
        if record:
            payload["record"] = deepcopy(entries)
        else:
            payload["context"] = {"messages": [{**item, "role": "user"} for item in entries]}
        session = AgentSession.from_dict(payload)
        assert [item.content for item in session.lc_messages if isinstance(item, HumanMessage)] == ["legacy", "accepted"]
        session._sync_context_snapshot(force=True)
        assert [item["content"] for item in session.context["messages"] if item["role"] == "user"] == ["legacy", "accepted"]


def test_checkpoint_off_does_not_add_input_receipts(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="legacy")])
    assert asyncio.run(session.send_message("unchanged")) == "legacy"
    assert all("input_receipt" not in item for item in session.record)


# Existing usage and failure mode are independent of the native saver.
@pytest.mark.parametrize("backend,later,failure", [
    ("sqlite", False, "stop"),
    ("sqlite", True, "fatal"),
    ("sqlite", False, "fatal"),
    ("sqlite", True, "stop"),
])
def test_unreceived_preparation_preserves_actual_summary_metering(monkeypatch, tmp_path, backend, later, failure):
    from src.core.model_call_metering import wrap_llm_with_model_call_metering
    from tests.model_timeout_harness import RecordingMeter, bind_meter
    from tests.test_checkpoint_usage_metadata import HeaderModel

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="previous")])
            session.model_id = "demo:summary"
            if later:
                await session.send_message("previous input")
            prepared, release = asyncio.Event(), asyncio.Event()
            meter = RecordingMeter()
            provider = wrap_llm_with_model_call_metering(HeaderModel())

            async def compression():
                await provider.ainvoke([HumanMessage(content="fake summary request")])
                prepared.set()
                await release.wait()
                raise RuntimeError("private preparation failure")

            session._check_and_compress_messages = compression
            bind_meter(meter)
            invocation = asyncio.create_task(session.send_message("unreceived"))
            try:
                await asyncio.wait_for(prepared.wait(), 5)
                rows = deepcopy(session.get_token_usage_calls())
                totals = deepcopy(session.get_cumulative_token_usage())
                assert len(meter.reports) == 1
                assert len(rows) == (2 if later else 1)
                if failure == "stop":
                    await session.stop_checkpoint()
                else:
                    release.set()
                await asyncio.gather(invocation, return_exceptions=True)
                assert session.get_token_usage_calls() == rows
                assert session.get_cumulative_token_usage() == totals
                cold = AgentSession.load(session.session_id)
                await cold.refresh_checkpoint_projection()
                assert cold.get_token_usage_calls() == rows
                assert cold.get_cumulative_token_usage() == totals
                assert len(meter.reports) == 1  # Cold correction never reports usage again.
            finally:
                release.set()
                if not invocation.done():
                    invocation.cancel()
                await asyncio.gather(invocation, return_exceptions=True)
                bind_meter()
    asyncio.run(scenario())


# --- Merged from test_checkpoint_input_receipt_web.py ---
"""HTTP and all three existing stream adapters deliver safe receipt metadata."""

import asyncio
import importlib

import httpx
import pytest

from src.agent.session_manager import SessionManager
from src.web import ws_handlers
from tests.test_session_checkpoint import build_session, install_saver, native_saver


# Each adapter must forward cancellation and failure. The backend changes
# where the input receipt is prepared, not how the adapter forwards events.
@pytest.mark.parametrize("backend,lane,failure", [
    ("sqlite", "web", "stop"),
    ("sqlite", "web", "fatal"),
    ("sqlite", "lifecycle", "stop"),
    ("sqlite", "lifecycle", "fatal"),
    ("sqlite", "auto", "stop"),
    ("sqlite", "auto", "fatal"),
])
def test_preparation_receipt_reaches_existing_stream_adapters_once(monkeypatch, tmp_path, backend, lane, failure):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path)
            runtime = SessionManager()
            runtime.register_runtime_session(session)
            prepared, release, chat = asyncio.Event(), asyncio.Event(), []

            async def compression():
                prepared.set()
                await release.wait()
                raise RuntimeError("private compression detail")

            async def emit_chat(event):
                chat.append(dict(event))

            async def emit_event(event):
                pass

            session._check_and_compress_messages = compression
            bus = importlib.import_module("src.web.event_bus").event_bus
            monkeypatch.setattr(bus, "emit_chat", emit_chat)
            monkeypatch.setattr(bus, "emit_event", emit_event)
            callback = (ws_handlers._make_stream_callback(session.session_id, session) if lane == "web"
                        else runtime._make_event_callback(session.session_id) if lane == "lifecycle"
                        else runtime._make_main_auto_callback(session.session_id))
            invocation = asyncio.create_task(session.send_message("original", callback))
            try:
                await asyncio.wait_for(prepared.wait(), 5)
                if failure == "stop":
                    await session.stop_checkpoint()
                else:
                    release.set()
                await asyncio.gather(invocation, return_exceptions=True)
                receipts = [event for event in chat if event["type"] == "input_receipt"]
                assert len(receipts) == 1
                assert receipts[0]["message_id"] == session.record[-1]["id"]
                assert receipts[0]["code"] == "input_not_received"
                assert "private" not in str(chat)
                assert [event["outcome"] for event in chat if event["type"] == "stream_end"] == [
                    "cancelled" if failure == "stop" else "failed"]
                assert sum(event["type"] == "chain_end" for event in chat) == 1
            finally:
                release.set()
                if not invocation.done():
                    invocation.cancel()
                await asyncio.gather(invocation, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_http_fatal_preparation_and_cold_resume_return_original_message_id(monkeypatch, tmp_path, backend, caplog):
    from src import web_server

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path)
            runtime = SessionManager()
            runtime.register_runtime_session(session)

            async def fatal():
                raise RuntimeError("private compression detail")

            session._check_and_compress_messages = fatal
            app = web_server.create_app()
            app.state.session_manager = runtime
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post(f"/api/sessions/{session.session_id}/message", json={"message": "original"})
                assert response.status_code == 409
                message_id = response.json()["detail"]["message_id"]
                assert response.json()["detail"]["code"] == "input_not_received"
                assert message_id == session.record[-1]["id"]
                session.compiled_graph = None
                response = await client.post(f"/api/sessions/{session.session_id}/resume-checkpoint")
                assert response.status_code == 409 and response.json()["detail"]["message_id"] == message_id
                response = await client.get(f"/api/sessions/{session.session_id}/checkpoint-status")
                assert response.status_code == 200
                assert response.json()["input_receipts"][0]["message_id"] == message_id
                response = await client.get(f"/api/sessions/{session.session_id}")
                assert response.status_code == 200 and response.json()["input_receipts"][0]["message_id"] == message_id
            assert "private compression detail" not in caplog.text
    asyncio.run(scenario())


# --- Merged from test_checkpoint_input_receipt_workflow.py ---
"""A preparation rejection never schedules an automatic replacement Session."""

import asyncio

import pytest

from src.agent.session import AgentSession
from src.workflow.definition import WorkflowNode
from src.workflow.runtime_models import NodeExecutionState
from src.workflow.failure_policy import MANUAL_RETRY_TRIGGER, prepare_node_retry
from tests.test_checkpoint_stop import eventually
from tests.test_checkpoint_stop_workflow_cron import prepare_subsessions
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


# A zero budget and an available budget both block automatic replay, with
# stop, fatal failure and timeout each reaching the same receipt policy.
@pytest.mark.parametrize("backend,failure,retry_count", [
    ("sqlite", "stop", 3),
    ("sqlite", "stop", 0),
    ("sqlite", "fatal", 3),
    ("sqlite", "fatal", 0),
    ("sqlite", "timeout", 3),
])
def test_workflow_unreceived_input_blocks_auto_retry_and_skip_but_keeps_manual_retry(monkeypatch, tmp_path, backend, failure, retry_count):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            model = ScriptedModel(responses=[])
            runtime, events = prepare_subsessions(monkeypatch, tmp_path, model, [])
            created_sessions = []
            original_create = runtime.create_sub_session

            async def create(**arguments):
                result = await original_create(**arguments)
                created_sessions.append(result["session_id"])
                return result

            monkeypatch.setattr(runtime, "create_sub_session", create)
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = manager._engine._session_manager = runtime
            prepared, release = asyncio.Event(), asyncio.Event()

            async def compression(self):
                prepared.set()
                await release.wait()
                raise RuntimeError("private compression failure")

            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", compression)
            if failure == "timeout":
                monkeypatch.setattr("src.workflow.nodes.agent.WORKFLOW_NODE_TIMEOUT_SECONDS", .5)
            node = WorkflowNode(id="writer", label="writer", agent_type="test", first_message="original input",
                                auto_flow=True, enable_complete_node_task=False,
                                auto_retry_count=retry_count, fail_auto_skip=True)
            task = _save_task(manager, workflow_id="input-receipt", task_status="pending", node_status="pending", node=node)
            task.node_states = {"writer": NodeExecutionState(node_id="writer")}
            manager._save_task(task)
            task_id = task.task_id
            try:
                assert (await manager.run_task("input-receipt", task_id))["success"]
                await asyncio.wait_for(prepared.wait(), 5)
                session = next(item for item in runtime.sessions.values() if item.node_id == "writer")
                if failure == "stop":
                    await session.stop_checkpoint()
                elif failure == "fatal":
                    release.set()
                await eventually(lambda: manager._load_task("input-receipt", task_id).status == "failed")
                failed = manager._load_task("input-receipt", task_id)
                state = failed.node_states["writer"]
                assert state.error.startswith("input_not_received:")
                assert "message_id=msg_" in state.error and "private" not in state.error
                assert state.session_id == session.session_id
                assert state.attempt_count == 1 and state.automatic_retry_count == 0
                assert created_sessions == [session.session_id]
                assert model.position == 0 and not state.is_skipped
                assert session.record[-1]["input_receipt"]["state"] == "not_received"
                manual = prepare_node_retry(state, trigger=MANUAL_RETRY_TRIGGER)
                assert manual.status == "pending" and not manual.session_id
                assert sum(item["type"] == "stream_end" for item in events) == 1
            finally:
                release.set()
                await manager.shutdown_running_tasks()
                await manager.shutdown_task_recovery()
                for session in list(runtime.sessions.values()):
                    await session.stop_consumer()
    asyncio.run(scenario())
