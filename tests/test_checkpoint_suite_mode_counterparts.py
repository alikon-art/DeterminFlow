"""Native SQLite counterparts for legacy checkpoint-off cases.

The older tests keep their original assertions with the master switch off.
These cases use a fake model or loopback HTTP only, and they require an
explicit resume before another model call.
"""
from __future__ import annotations

import asyncio
import json
from copy import deepcopy

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

import src.agent.session as session_module
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from tests.test_tool_input_recovery import ScriptedModel
from src.core.llm_client import REQUEST_FINGERPRINT_HEADER, create_llm
from src.core.moderation_recovery import RECOVERY_SOURCE_HEADER
from src.web.event_bus import event_bus
from src.workflow.checkpoint_recovery import RESUME_REQUIRED
from src.workflow.definition import WorkflowDef, WorkflowNode
from src.workflow.engine import WorkflowEngine
from src.workflow.failure_policy import (
    AUTO_RETRY_TRIGGER,
    RECOVERY_REISSUE_TRIGGER,
    begin_node_attempt,
    can_auto_retry,
    should_auto_skip,
)
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.base import NodeContext
from src.workflow.runtime_models import NodeExecutionState, WorkflowTask
from tests.model_timeout_harness import RecordingMeter, bind_meter
from tests.test_moderation_recovery import (
    _PARTIAL,
    _RECOVERED,
    _SOURCE,
    _agent_definition,
    _moderation_sse,
    _models,
    _run_attempt,
    _shutdown,
    _sse,
    _stub_session_services,
    _success_sse,
)
from tests.test_resource_mentions import _reference
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_workflow_agent_node_timeout import (
    _FORBIDDEN_PORTS,
    _HttpProbe,
    _install_fake_model,
    _marker_of,
    _read_http,
    _run_node,
    _session_manager,
    _spy_retry_sleep,
    _sse as _timeout_sse,
    _stop_sessions,
)
from tests.test_workflow_task_recovery import _manager


def _stream_ends(events: list[dict], session_id: str) -> list[dict]:
    return [
        event for event in events
        if event.get("type") == "stream_end" and event.get("session_id") == session_id
    ]


def _capture_chat(monkeypatch) -> list[dict]:
    captured: list[dict] = []
    original = event_bus.emit_chat

    async def capture(event: dict):
        captured.append(dict(event))
        await original(event)

    monkeypatch.setattr(event_bus, "emit_chat", capture)
    return captured


def _install_moderation_transport(monkeypatch, tmp_path, handler) -> None:
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
    monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))

    async def no_compression(self):
        return None

    monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compression)
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: _models(tmp_path),
    )
    agent = _agent_definition()
    monkeypatch.setattr(
        "src.agent.definition.get_agent_definition",
        lambda agent_type: agent if agent_type == "writer" else None,
    )
    monkeypatch.setattr(
        "src.agent.definition.get_default_agent_definition",
        lambda: agent,
    )
    transport = httpx.MockTransport(handler)
    original = create_llm

    def wrapped_create_llm(**kwargs):
        kwargs.setdefault("http_client", httpx.Client(transport=transport))
        kwargs.setdefault("http_async_client", httpx.AsyncClient(transport=transport))
        return original(**kwargs)

    monkeypatch.setattr("src.core.llm_client.create_llm", wrapped_create_llm)


async def _explicit_owner_resume(
    monkeypatch, tmp_path, session, node, workflow_id, task_id, failed_state=None,
):
    """Record the explicit owner resume without letting it start a second run."""
    workflow = _manager(tmp_path, monkeypatch)
    definition = WorkflowDef(workflow_id=workflow_id, nodes=[node])
    # Resume must keep the snapshot frozen on the failed attempt. A fresh empty
    # snapshot changes the request fingerprint and is not this contract.
    source = failed_state
    state = NodeExecutionState(
        node_id=node.id,
        status="failed",
        session_id=session.session_id,
        error=RESUME_REQUIRED,
        attempt_count=max(1, int(getattr(source, "attempt_count", 1) or 1)),
        started_at="2026-10-17T00:00:00+00:00",
        completed_at="2026-10-17T00:00:01+00:00",
        input_snapshot=deepcopy(getattr(source, "input_snapshot", {}) or {}),
        upstream_summary_snapshot=getattr(source, "upstream_summary_snapshot", "") or "",
    )
    task = WorkflowTask(
        task_id=task_id,
        workflow_id=workflow_id,
        name="native counterpart",
        status="failed",
        completed_at="2026-10-17T00:00:01+00:00",
        snapshot_definition=definition.to_dict(),
        parameter_values={},
        node_states={node.id: state},
    )
    workflow._save_task(task)

    async def run_task(saved_workflow_id, saved_task_id):
        return {"success": True, "task_id": saved_task_id}

    monkeypatch.setattr(workflow, "run_task", run_task)
    accepted = await workflow.resume_checkpoint_session(
        workflow_id, task_id, node.id, session.session_id,
    )
    assert accepted["success"] is True, accepted
    assert accepted["session_id"] == session.session_id
    current = workflow._load_task(workflow_id, task_id)
    # Subsequent native turns consult this same durable Task for approval waits.
    # The initial timeout-only stub intentionally has no persisted Task.
    session._checkpoint_manager._workflow_manager = workflow
    resumed = current.node_states[node.id]
    assert resumed.session_id == session.session_id
    assert resumed.next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
    assert resumed.automatic_retry_count == 0
    return current, resumed


async def _continue_same_session(manager, task, node, workflow_id, task_id):
    state = begin_node_attempt(
        task.node_states[node.id],
        started_at="2026-10-17T00:00:02+00:00",
    )
    assert state.session_id
    assert state.automatic_retry_count == 0
    result = await AgentNode().execute(NodeContext(
        definition=WorkflowDef(workflow_id=workflow_id, nodes=[node]),
        node_def=node,
        node_state=state,
        session_manager=manager,
        workflow_id=workflow_id,
        task_id=task_id,
    ))
    assert result.session_id == state.session_id
    return result


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("metadata", [True, False], ids=["recovery_metadata", "ordinary_failure"])
def test_native_model_failure_keeps_session_until_explicit_resume(
    monkeypatch, tmp_path, backend, metadata,
):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            if metadata:
                return _sse(_moderation_sse(_SOURCE), gateway_id=_SOURCE)
            bare = {
                "error": {
                    "type": "upstream_moderation",
                    "code": "upstream_moderation",
                    "message": "Upstream content review interrupted the response.",
                }
            }
            return _sse([
                {
                    "id": "chatcmpl-bare",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "gpt-test",
                    "choices": [{
                        "index": 0,
                        "delta": {"content": _PARTIAL},
                        "finish_reason": None,
                    }],
                },
                bare,
            ], gateway_id="gw_bare")
        return _sse(_success_sse(_RECOVERED), gateway_id="gw_resumed")

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            _install_moderation_transport(monkeypatch, tmp_path, handler)
            captured = _capture_chat(monkeypatch)
            manager = SessionManager()
            _stub_session_services(manager)
            engine = WorkflowEngine(manager)
            workspace = tmp_path / "ws"
            workspace.mkdir()
            try:
                failed = await _run_attempt(engine, manager, NodeExecutionState(node_id="writer"), workspace)
                session = manager.sessions[failed.session_id]
                assert failed.status == "failed"
                assert failed.error == RESUME_REQUIRED
                assert failed.session_id == session.session_id
                assert failed.automatic_retry_count == 0
                assert failed.next_attempt_trigger != AUTO_RETRY_TRIGGER
                policy = WorkflowNode(
                    id="writer", auto_retry_count=3, fail_auto_skip=True,
                )
                assert can_auto_retry(policy, failed) is False
                assert should_auto_skip(policy, failed) is False
                assert len(requests) == 1
                assert RECOVERY_SOURCE_HEADER not in requests[0].headers
                assert _PARTIAL not in requests[0].content.decode()
                assert _PARTIAL not in json.dumps(session.record, ensure_ascii=False)
                ends = _stream_ends(captured, session.session_id)
                assert len(ends) == 1
                snapshot = await session._checkpoint_snapshot()
                assert snapshot is not None and snapshot.next
                assert failed.input_snapshot.get("_system.workflow_id") == "wf-moderation"
                assert failed.input_snapshot.get("_system.current_time")
                node = WorkflowNode(
                    id="writer",
                    node_type="agent",
                    agent_type="writer",
                    first_message="Write the chapter",
                    system_prompt_template="Stay in character",
                    enable_complete_node_task=False,
                    output_variable="draft",
                    model_override="openai:gpt-test",
                )
                task, resumed_state = await _explicit_owner_resume(
                    monkeypatch, tmp_path, session, node, "wf-moderation", "task-moderation",
                    failed,
                )
                assert resumed_state.input_snapshot == failed.input_snapshot
                assert len(requests) == 1
                continued = await _continue_same_session(
                    manager, task, node, "wf-moderation", "task-moderation",
                )
                assert continued.status == "completed"
                assert continued.session_id == session.session_id
                assert continued.outputs.get("draft") == _RECOVERED
                assert len(requests) == 2
                assert RECOVERY_SOURCE_HEADER not in requests[1].headers
                assert requests[1].headers[REQUEST_FINGERPRINT_HEADER] == requests[0].headers[REQUEST_FINGERPRINT_HEADER]
                assert _PARTIAL not in requests[1].content.decode()
                resumed_session = manager.sessions[continued.session_id]
                assert _PARTIAL not in json.dumps(resumed_session.record, ensure_ascii=False)
                assert _RECOVERED in json.dumps(resumed_session.record, ensure_ascii=False)
                assert sum(item.get("type") == "user" for item in resumed_session.record) == 1
                assert len(_stream_ends(captured, session.session_id)) == 2
            finally:
                await _shutdown(manager)

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_resource_reference_edit_keeps_attachment_metadata(
    monkeypatch, tmp_path, backend,
):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            resource = _reference()
            content = f'用 {resource["reference_text"]} 检查代码'
            edited = content + "，关注性能"
            session = build_session(
                monkeypatch,
                tmp_path,
                responses=[
                    AIMessage(content="first"),
                    AIMessage(content="edited reply"),
                    AIMessage(content="cleared reply"),
                ],
            )
            from tests.test_checkpoint_cron_and_standalone import prepare_manager
            manager = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content="edited reply"), AIMessage(content="cleared reply")]), [])
            manager.register_main(session)
            original_id = session.session_id
            await session.send_message(content, max_rounds=1, attachments=[resource])
            _assert_native_reference(session, content, [resource])
            result = await manager.edit_message_to_session(original_id, session.record[0]["id"], edited)
            assert result["success"] and manager.get_session(original_id) is session
            _assert_native_reference(session, edited, [resource])
            assert all(item.get("content") != content for item in session.record)
            cleared_id = next(item["id"] for item in session.record if item.get("type") == "user" and item.get("content") == edited)
            result = await manager.edit_message_to_session(original_id, cleared_id, "不再引用资源")
            assert result["success"] and set(manager.sessions) == {original_id}
            _assert_native_reference(session, "不再引用资源", [])
            await session.stop_consumer()

    asyncio.run(scenario())


def _assert_native_reference(session, content, attachments):
    """Native input copies attachment metadata so projection can restore it.

    The checkpoint-off helper forbids that copy. This helper checks the record
    and the HumanMessage copy together.
    """
    records = [
        item for item in session.record
        if item.get("type") == "user" and item.get("content") == content
    ]
    assert len(records) == 1
    record = records[0]
    assert record.get("attachments", []) == attachments
    assert record.get("injection_meta", []) == []
    assert record["input_receipt"]["state"] == "received"
    assert "checkpoint_ref" not in record
    humans = [
        message for message in session.lc_messages
        if isinstance(message, HumanMessage)
        and message.additional_kwargs.get("display_content", message.content) == content
    ]
    assert len(humans) == 1
    human = humans[0]
    assert human.content == content
    assert human.additional_kwargs.get("attachments", []) == attachments
    assert "<SYSTEM_INJECTION>" not in str(human.content)
    assert "<USER_MESSAGE>" not in str(human.content)


async def _wait_peer_closed(reader: asyncio.StreamReader) -> None:
    try:
        while await reader.read(1024):
            pass
    except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError):
        return


async def _start_resumable_probe():
    probe = _HttpProbe()
    probe.finish_next = False

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        marker = "UNKNOWN"
        try:
            _header, body = await _read_http(reader)
            marker = _marker_of(body)
            probe.opened(marker)
            if probe.finish_next:
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Connection: close\r\n\r\n"
                )
                writer.write(_timeout_sse("resumed-ok"))
                writer.write(_timeout_sse("", "stop"))
                writer.write(b"data: [DONE]\n\n")
                await writer.drain()
            elif marker == "MODE-PARTIAL":
                writer.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Cache-Control: no-cache\r\n"
                    b"Connection: keep-alive\r\n\r\n"
                )
                writer.write(_timeout_sse("partial-token"))
                await writer.drain()
                await _wait_peer_closed(reader)
            else:
                await _wait_peer_closed(reader)
        finally:
            probe.closed(marker)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                return

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    if port in _FORBIDDEN_PORTS:
        server.close()
        await server.wait_closed()
        raise RuntimeError(f"dynamic port collided with a reserved port: {port}")
    return server, probe, port


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_timeout_before_model_start_does_not_abort_or_open_http(
    monkeypatch, tmp_path, backend,
):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            server, probe, port = await _start_resumable_probe()
            release = asyncio.Event()
            entered = asyncio.Event()
            original = AgentSession.send_message

            async def gated(self, content, *args, **kwargs):
                if "MODE-NOT-STARTED" in str(content):
                    entered.set()
                    await release.wait()
                return await original(self, content, *args, **kwargs)

            monkeypatch.setattr(AgentSession, "send_message", gated)
            _install_fake_model(monkeypatch, tmp_path, port)
            install_saver(monkeypatch, saver)
            sleeps = _spy_retry_sleep(monkeypatch)
            manager, stopped = _session_manager(monkeypatch)
            recorder = RecordingMeter()
            bind_meter(recorder)
            try:
                result = await _run_node(manager, "MODE-NOT-STARTED", 0.4, monkeypatch)
                session = manager.sessions[result.session_id]
                release.set()
                owner = manager._sub_tasks.get(session.session_id)
                if owner is not None and not owner.done():
                    await asyncio.wait_for(owner, timeout=2)
                assert result.status == "failed"
                assert "超时" in result.error
                assert not result.error.startswith("checkpoint_resume_required:")
                assert probe.count("MODE-NOT-STARTED") == 0
                assert sleeps == []
                assert recorder.reports == []
                assert stopped == []
                assert session.termination_requested is False
                assert session.invocation_active is False
                assert not session.session_checkpoint
                assert entered.is_set()
                return result.session_id
            finally:
                release.set()
                bind_meter()
                await _stop_sessions(manager)
                server.close()
                await server.wait_closed()

    asyncio.run(scenario())


# Delayed headers, partial output, a failing callback and preparation longer
# than the model deadline enter different timeout paths. Both savers resume.
@pytest.mark.parametrize("backend,marker,preparation_delay", [
    ("sqlite", "MODE-DELAY", 0),
    ("sqlite", "MODE-PARTIAL", 0),
    ("sqlite", "MODE-CALLBACK", 0),
    pytest.param("sqlite", "MODE-CALLBACK", 2, id="sqlite-MODE-CALLBACK-slow-prepare"),
])
def test_native_model_timeout_cancels_once_and_resumes_same_session(
    monkeypatch, tmp_path, backend, marker, preparation_delay,
):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            server, probe, port = await _start_resumable_probe()
            _install_fake_model(monkeypatch, tmp_path, port)
            install_saver(monkeypatch, saver)
            sleeps = _spy_retry_sleep(monkeypatch)
            manager, stopped = _session_manager(monkeypatch)
            if preparation_delay:
                send = AgentSession.send_message
                async def delayed(self, *args, **kwargs):
                    await asyncio.sleep(preparation_delay)
                    return await send(self, *args, **kwargs)
                monkeypatch.setattr(AgentSession, "send_message", delayed)
            create = manager.create_sub_session
            async def model_started(**kwargs):
                result = await create(**kwargs)
                # This case covers cancellation after dispatch. The separate
                # before-model-start case keeps the zero-call timeout contract.
                await probe.wait_open(marker)
                return result
            monkeypatch.setattr(manager, "create_sub_session", model_started)
            captured: list[dict] = []
            raised = {"done": False}
            original_emit = event_bus.emit_chat

            async def capture(event: dict):
                captured.append(dict(event))
                if (
                    marker == "MODE-CALLBACK"
                    and not raised["done"]
                    and event.get("type") == "stream_end"
                ):
                    raised["done"] = True
                    raise RuntimeError("final event callback failed")
                await original_emit(event)

            monkeypatch.setattr(event_bus, "emit_chat", capture)
            recorder = RecordingMeter()
            bind_meter(recorder)
            try:
                result = await _run_node(manager, marker, 1.5, monkeypatch)
                session = manager.sessions[result.session_id]
                original_id = session.session_id
                await probe.wait_closed(marker)
                assert result.status == "failed"
                assert result.error == RESUME_REQUIRED
                assert result.session_id == original_id
                assert probe.count(marker) == 1
                assert marker not in probe.open_markers
                assert sleeps == []
                assert stopped == []
                assert session.termination_requested is False
                assert session.invocation_active is False
                assert "partial-token" not in json.dumps(session.record, ensure_ascii=False)
                ends = _stream_ends(captured, original_id)
                assert len(ends) == 1
                assert ends[0]["outcome"] == "failed"
                assert [item.status for item in recorder.reports] == ["cancelled"]
                snapshot = await session._checkpoint_snapshot()
                assert snapshot is not None and snapshot.next
                policy = WorkflowNode(
                    id="node-under-test", auto_retry_count=3, fail_auto_skip=True,
                )
                blocked = NodeExecutionState(
                    node_id="node-under-test",
                    status="failed",
                    session_id=original_id,
                    error=result.error,
                )
                assert can_auto_retry(policy, blocked) is False
                assert should_auto_skip(policy, blocked) is False

                probe.finish_next = True
                monkeypatch.setattr(
                    "src.workflow.nodes.agent.WORKFLOW_NODE_TIMEOUT_SECONDS",
                    30,
                )
                node = WorkflowNode(
                    id="node-under-test",
                    node_type="agent",
                    agent_type="default",
                    first_message=marker,
                    auto_flow=True,
                    enable_complete_node_task=False,
                    model_override="localfake:fake-model",
                )
                task, _resumed = await _explicit_owner_resume(
                    monkeypatch, tmp_path, session, node, "wf-timeout", "task-shared",
                )
                assert probe.count(marker) == 1
                continued = await _continue_same_session(
                    manager, task, node, "wf-timeout", "task-shared",
                )
                assert continued.status == "completed"
                assert continued.session_id == original_id
                assert probe.count(marker) == 2
                assert sleeps == []
                assert session.termination_requested is False
                resumed_session = manager.sessions[original_id]
                rendered = json.dumps(resumed_session.record, ensure_ascii=False)
                assert "partial-token" not in rendered
                assert "resumed-ok" in rendered
                assert sum(item.get("type") == "user" for item in resumed_session.record) == 1
                assert len(_stream_ends(captured, original_id)) == 2
                assert [item.status for item in recorder.reports] == ["cancelled", "completed"]
            finally:
                bind_meter()
                await _stop_sessions(manager)
                server.close()
                await server.wait_closed()

    asyncio.run(scenario())
