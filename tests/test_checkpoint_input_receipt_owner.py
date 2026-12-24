"""A Controller replica cannot reject input still preparing at its Task owner."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage, HumanMessage

import src.agent.session_lifecycle as lifecycle_module
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.web import ws_handlers
from src.web.api_routes import router as session_router
from src.workflow.executor_protocol import ExecutorIdentity
from src.workflow.executor_client import ExecutorUnavailable
from tests.test_checkpoint_stop_web import Bus
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("later", [False, True])
def test_hot_owner_reads_leave_preparing_input_until_native_acceptance(monkeypatch, tmp_path, backend, later):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="previous answer")])
            session.session_type = "main"
            if later:
                await session.send_message("previous input")
            model = ScriptedModel(responses=[AIMessage(content="accepted answer")])
            session.setup_graph(model, [])
            runtime = SessionManager()
            runtime.register_runtime_session(session)
            preparing, release = asyncio.Event(), asyncio.Event()

            async def compression():
                preparing.set()
                await release.wait()

            session._check_and_compress_messages = compression
            invocation = asyncio.create_task(session.send_message("current input"))
            try:
                await asyncio.wait_for(preparing.wait(), 5)
                native_before = await saver.aget_tuple(session._checkpoint_config())
                before = deepcopy((session.record, session.lc_messages, session.context))
                assert session.invocation_active and not session._checkpoint_receipt_external_read
                assert session.record[-1]["input_receipt"]["state"] == "preparing"

                async def must_not_interpret_active_receipts(**_kwargs):
                    pytest.fail("ordinary reads must return before active receipt interpretation")

                with monkeypatch.context() as read_patch:
                    read_patch.setattr(session, "refresh_input_receipts", must_not_interpret_active_receipts)
                    assert await session.refresh_checkpoint_projection(persist=False) is None
                    assert await session.refresh_checkpoint_projection() is None
                    app = FastAPI()
                    app.include_router(session_router)
                    app.state.session_manager = runtime
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
                        response = await http.get(f"/api/sessions/{session.session_id}")
                        assert response.status_code == 200
                        assert response.json()["input_receipts"][0]["state"] == "preparing"
                    await ws_handlers._refresh_snapshot_checkpoint(runtime, session.session_id)
                    async with runtime.session_runtime(session.session_id) as hot:
                        assert hot is session
                assert (session.record, session.lc_messages, session.context) == before
                native_after = await saver.aget_tuple(session._checkpoint_config())
                assert (native_after.config if native_after else None) == (native_before.config if native_before else None)
                assert AgentSession.load(session.session_id).record[-1]["input_receipt"]["state"] == "preparing"
                assert model.position == 0
                release.set()
                assert await invocation == "accepted answer"
                user = next(item for item in session.record if item.get("content") == "current input")
                assert user["input_receipt"]["state"] == "received"
                assert sum(isinstance(item, HumanMessage) and item.content == "current input"
                           for item in model.received_messages[-1]) == 1
                assert AgentSession.load(session.session_id).record[-2]["input_receipt"]["state"] == "received"
            finally:
                release.set()
                if not invocation.done():
                    invocation.cancel()
                await asyncio.gather(invocation, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_controller_routes_receipt_reads_and_preserves_live_executor_preparation(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            owner_runtime = SessionManager()
            owner = _manager(tmp_path, monkeypatch)
            owner._session_manager = owner_runtime
            identity = ExecutorIdentity("workflow-executor-1", "original-epoch")
            owner.set_local_executor_identity(identity)
            task = _save_task(owner, task_status="running", node_status="running")
            session = build_session(monkeypatch, tmp_path)
            session.runtime_scope = "workflow"
            session.workflow_id, session.task_id, session.node_id = task.workflow_id, task.task_id, "writer"
            task.executor_id, task.executor_epoch = identity.executor_id, identity.epoch
            task.node_states["writer"].session_id = session.session_id
            owner._save_task(task)
            owner_runtime.register_runtime_session(session)
            preparing, release = asyncio.Event(), asyncio.Event()

            async def compression():
                preparing.set()
                await release.wait()

            session._check_and_compress_messages = compression
            invocation = asyncio.create_task(session.send_message("owned preparation", checkpoint_recipient={"kind": "workflow"}))
            calls = []

            async def call(operation, **arguments):
                calls.append((operation, arguments))
                return await getattr(owner, operation)(**arguments)

            client = SimpleNamespace(identity=identity, call=call)
            controller = _manager(tmp_path, monkeypatch)
            controller.attach_execution_delegate(SimpleNamespace(client_for=lambda _id: client))
            replica_runtime = SessionManager()
            replica_runtime._workflow_manager = controller
            controller._session_manager = replica_runtime
            try:
                await asyncio.wait_for(preparing.wait(), 5)
                # Preparing has no native thread yet; reads cannot infer that
                # the active original owner rejected this input.
                assert await session._checkpoint_snapshot() is None
                saved = await saver.aget_tuple(session._checkpoint_config())
                assert saved is None
                replica_runtime._session_catalog.refresh(tmp_path, session.session_id)
                replica = replica_runtime.get_session(session.session_id)
                assert not replica.invocation_active and replica._checkpoint_receipt_external_read
                await replica.refresh_checkpoint_projection()
                assert replica.record[-1]["input_receipt"]["state"] == "preparing"
                assert AgentSession.load(session.session_id).record[-1]["input_receipt"]["state"] == "preparing"
                status = await replica_runtime.checkpoint_session_status(session.session_id)
                assert status["control_state"] == "running"
                assert status["input_receipts"][0]["state"] == "preparing"
                await ws_handlers._refresh_snapshot_checkpoint(replica_runtime, session.session_id)
                replica = replica_runtime.get_session(session.session_id)
                snapshot = ws_handlers._build_session_snapshot(replica, bus=Bus())
                assert snapshot["input_receipts"][0]["code"] == "input_receipt_unconfirmed"
                assert all(item[0] == "checkpoint_session_status" for item in calls) and len(calls) == 2
                binding = controller._load_task(task.workflow_id, task.task_id)
                assert (binding.executor_id, binding.executor_epoch) == (identity.executor_id, identity.epoch)
                # If the owner is unavailable the existing route returns no
                # proof; the read replica must still retain preparing.
                controller._delegate_client_for_task = lambda *_args, **_kwargs: None
                await ws_handlers._refresh_snapshot_checkpoint(replica_runtime, session.session_id)
                assert replica_runtime.get_session(session.session_id).record[-1]["input_receipt"]["state"] == "preparing"
                controller._delegate_client_for_task = lambda *_args, **_kwargs: client
                available = client.call

                async def transport_unavailable(*_args, **_kwargs):
                    raise ExecutorUnavailable("owner unavailable")

                client.call = transport_unavailable
                await ws_handlers._refresh_snapshot_checkpoint(replica_runtime, session.session_id)
                assert replica_runtime.get_session(session.session_id).record[-1]["input_receipt"]["state"] == "preparing"
                client.call = available
                assert session.invocation_active and not invocation.done()
                await session.stop_checkpoint()
                await asyncio.gather(invocation, return_exceptions=True)
                controller._delegate_client_for_task = lambda *_args, **_kwargs: client
                assert AgentSession.load(session.session_id).record[-1]["input_receipt"]["state"] == "not_received"
                assert replica_runtime.get_session(session.session_id).record[-1]["input_receipt"]["state"] == "preparing"
                app = FastAPI()
                app.include_router(session_router)
                app.state.session_manager = replica_runtime
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
                    response = await http.get(f"/api/sessions/{session.session_id}")
                    assert response.status_code == 200
                    detail = response.json()
                    assert detail["input_receipts"][0]["code"] == "input_not_received"
                    assert detail["messages"][-1]["input_receipt"]["state"] == "not_received"
                await ws_handlers._refresh_snapshot_checkpoint(replica_runtime, session.session_id)
                snapshot = ws_handlers._build_session_snapshot(replica_runtime.get_session(session.session_id), bus=Bus())
                assert snapshot["input_receipts"][0]["code"] == "input_not_received"
            finally:
                release.set()
                if not invocation.done():
                    invocation.cancel()
                await asyncio.gather(invocation, return_exceptions=True)
    asyncio.run(scenario())
