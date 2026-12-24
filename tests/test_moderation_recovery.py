"""Core moderation recovery: SDK failure, node state, and the next request."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APIError, BadRequestError, ContentFilterFinishReasonError, InternalServerError

import src.config as config
from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_errors import workflow_agent_failure_error
from src.agent.session_manager import SessionManager
from src.core.llm_client import (
    REQUEST_FINGERPRINT_HEADER,
    _wrap_llm_with_retry,
    create_llm,
)
from src.core.model_manager import ModelManager
from src.core.moderation_recovery import (
    DENIED_PUBLIC_MESSAGE,
    RECOVERY_REASON,
    RECOVERY_REASON_HEADER,
    RECOVERY_SOURCE_HEADER,
    UPSTREAM_PUBLIC_MESSAGE,
    mark_recovery_submitted,
    observe_moderation_recovery,
    settle_node_recovery,
)
from src.workflow.definition import WorkflowDef, WorkflowNode
from src.workflow.engine import WorkflowEngine
from src.workflow.failure_policy import (
    AUTO_RETRY_TRIGGER,
    MANUAL_RETRY_TRIGGER,
    activate_scheduled_retry,
    begin_node_attempt,
    can_auto_retry,
    prepare_node_retry,
    record_attempt,
    should_auto_skip,
)
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.base import NodeContext
from src.workflow.request_fingerprint import build_workflow_llm_request_fingerprint
from src.workflow.runtime_models import NodeExecutionState, WorkflowTask

_SOURCE = "gw_source_1"
_SECOND_SOURCE = "gw_source_2"
_PARTIAL = "PARTIAL_SECRET"
_RECOVERED = "RECOVERED_OK"


def _recovery_body(
    source: str = _SOURCE,
    *,
    eligible: bool = True,
    fallback_used: bool = False,
    version: object = 1,
) -> dict:
    return {
        "type": "upstream_moderation",
        "code": "upstream_moderation",
        "message": "Upstream content review interrupted the response.",
        "recovery": {
            "version": version,
            "source_request_id": source,
            "eligible": eligible,
            "fallback_used": fallback_used,
        },
    }


def _envelope(**kwargs) -> dict:
    return {"error": _recovery_body(**kwargs)}


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://example.invalid/v1/chat/completions")


def _pending(source: str = _SOURCE, **changes) -> dict:
    record = {
        "version": 1,
        "reason": "upstream_moderation",
        "source_request_id": source,
        "eligible": True,
        "fallback_used": False,
        "terminal": False,
        "phase": "pending",
    }
    record.update(changes)
    return record


def test_sdk_accepts_inner_and_envelope_bodies():
    inner = APIError(
        "Upstream content review interrupted the response.",
        _request(),
        body=_recovery_body(),
    )
    envelope = APIError(
        "Upstream content review interrupted the response.",
        _request(),
        body=_envelope(),
    )

    for error in (inner, envelope):
        observed = observe_moderation_recovery(error)
        assert observed is not None
        assert observed["source_request_id"] == _SOURCE
        assert observed["eligible"] is True
        assert observed["fallback_used"] is False
        assert observed["phase"] == "pending"
        assert "message" not in observed
        assert _PARTIAL not in json.dumps(observed)


# A request ID can fail character, length, empty or ASCII checks. Boolean and
# string versions, string eligibility and a missing envelope are separate gates.
@pytest.mark.parametrize(
    "body",
    [
        _recovery_body(source="bad/id"),
        _recovery_body(source="x" * 65),
        _recovery_body(source=""),
        _recovery_body(source="含中文"),
        _recovery_body(version=True),
        _recovery_body(version="1"),
        _recovery_body(eligible="true"),
        {
            "type": "upstream_moderation",
            "code": "upstream_moderation",
            "message": "Upstream content review interrupted the response.",
        },
    ],
)
def test_malformed_metadata_does_not_authorize_recovery(body):
    error = APIError("Upstream content review interrupted the response.", _request(), body=body)
    assert observe_moderation_recovery(error) is None


def test_content_filter_without_metadata_is_not_a_recovery_request():
    assert observe_moderation_recovery(ContentFilterFinishReasonError()) is None


def test_ineligible_and_used_fallback_are_terminal_records():
    ineligible = observe_moderation_recovery(
        APIError("x", _request(), body=_recovery_body(eligible=False))
    )
    used = observe_moderation_recovery(
        APIError("x", _request(), body=_recovery_body(fallback_used=True))
    )
    assert ineligible is not None and ineligible["terminal"] is True
    assert used is not None and used["terminal"] is True
    assert mark_recovery_submitted(ineligible) is None
    assert mark_recovery_submitted(used) is None


def test_denial_is_terminal_for_inner_and_envelope_bodies():
    inner = {
        "type": "moderation_recovery_denied",
        "code": "moderation_recovery_denied",
        "message": "secret-route",
    }
    denial = BadRequestError(
        "Error code: 400",
        response=httpx.Response(400, json={"error": inner}, request=_request()),
        body=inner,
    )
    envelope = APIError("no", _request(), body={"error": inner})

    for error in (denial, envelope):
        observed = observe_moderation_recovery(error)
        assert observed is not None
        assert observed["reason"] == "moderation_recovery_denied"
        assert observed["terminal"] is True
        assert observed["source_request_id"] == ""
        assert "secret-route" not in json.dumps(observed)
        assert workflow_agent_failure_error(
            session_status="error",
            exception=error,
        ) == DENIED_PUBLIC_MESSAGE


def test_public_upstream_message_hides_source_id():
    error = BadRequestError(
        f"Error code: 400 - {_envelope()}",
        response=httpx.Response(400, json=_envelope(), request=_request()),
        body=_recovery_body(),
    )
    message = workflow_agent_failure_error(session_status="error", exception=error)
    assert message == UPSTREAM_PUBLIC_MESSAGE
    assert _SOURCE not in message


def test_second_moderation_keeps_original_source_and_stops():
    submitted = mark_recovery_submitted(_pending())
    observed = _pending(_SECOND_SOURCE)
    settled = settle_node_recovery(
        submitted,
        observed,
        submitted=True,
        success=False,
    )
    assert settled["source_request_id"] == _SOURCE
    assert settled["terminal"] is True
    assert settled["eligible"] is False
    assert _SECOND_SOURCE not in json.dumps(settled)
    denied = settle_node_recovery(
        submitted,
        {
            "version": 1,
            "reason": "moderation_recovery_denied",
            "source_request_id": "",
            "eligible": False,
            "fallback_used": False,
            "terminal": True,
            "phase": "submitted",
        },
        submitted=True,
        success=False,
    )
    assert denied["reason"] == "moderation_recovery_denied"
    assert denied["terminal"] is True
    assert denied["source_request_id"] == _SOURCE


def test_retry_waiting_restart_preserves_minimal_recovery():
    failed = record_attempt(
        NodeExecutionState(
            node_id="writer",
            status="failed",
            error=UPSTREAM_PUBLIC_MESSAGE,
            attempt_count=1,
            moderation_recovery=_pending(),
        )
    )
    waiting = prepare_node_retry(
        failed,
        trigger=AUTO_RETRY_TRIGGER,
        next_retry_at="2026-09-28T00:00:00+00:00",
    )
    restored = WorkflowTask.from_dict(
        json.loads(json.dumps(WorkflowTask(
            workflow_id="wf",
            task_id="task",
            status="retry_waiting",
            node_states={"writer": waiting},
        ).to_dict()))
    )
    state = restored.node_states["writer"]
    assert state.status == "retry_waiting"
    assert state.moderation_recovery == _pending()
    assert state.attempt_history[-1]["moderation_recovery"]["source_request_id"] == _SOURCE
    blob = json.dumps(restored.to_dict())
    assert _PARTIAL not in blob
    assert "Write the chapter" not in blob

    started = begin_node_attempt(
        activate_scheduled_retry(state),
        started_at="2026-09-28T00:01:00+00:00",
    )
    assert started.moderation_recovery["phase"] == "pending"
    assert started.next_attempt_trigger == AUTO_RETRY_TRIGGER


def test_terminal_recovery_consumes_the_existing_retry_budget():
    node = WorkflowNode(auto_retry_count=3, fail_auto_skip=True)
    for recovery in (
        _pending(eligible=False, terminal=True),
        _pending(fallback_used=True, terminal=True),
        mark_recovery_submitted(_pending()),
    ):
        state = NodeExecutionState(
            status="failed",
            automatic_retry_count=0,
            moderation_recovery=recovery,
        )
        assert can_auto_retry(node, state) is False
        assert should_auto_skip(node, state) is True

    pending_state = NodeExecutionState(
        status="failed",
        automatic_retry_count=0,
        moderation_recovery=_pending(),
    )
    assert can_auto_retry(node, pending_state) is True
    assert can_auto_retry(WorkflowNode(auto_retry_count=0), pending_state) is False
    pending_state.automatic_retry_count = 3
    assert can_auto_retry(node, pending_state) is False
    child = NodeExecutionState(
        status="failed",
        moderation_recovery=mark_recovery_submitted(_pending()),
    )
    parent = NodeExecutionState(
        status="failed",
        automatic_retry_count=0,
        child_states={"chapter": child},
    )
    assert can_auto_retry(node, parent) is False


def test_manual_retry_drops_one_time_recovery_and_auto_retry_keeps_it():
    failed = NodeExecutionState(
        status="failed",
        moderation_recovery=_pending(),
        attempt_count=1,
    )
    auto = prepare_node_retry(failed, trigger=AUTO_RETRY_TRIGGER, next_retry_at=None)
    manual = prepare_node_retry(failed, trigger=MANUAL_RETRY_TRIGGER)
    assert auto.moderation_recovery == _pending()
    assert manual.moderation_recovery == {}


class _FakeRetryModel:
    def __init__(self, error: Exception):
        self.error = error
        self.calls = 0

    async def ainvoke(self, *_args, **_kwargs):
        self.calls += 1
        raise self.error

    async def astream(self, *_args, **_kwargs):
        self.calls += 1
        yield _PARTIAL
        raise self.error


def test_transport_retry_stops_for_moderation_denial_and_recovery_submission(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("src.core.llm_client.asyncio.sleep", fake_sleep)
    moderation = InternalServerError(
        "Error code: 500",
        response=httpx.Response(500, json=_envelope(), request=_request()),
        body=_recovery_body(),
    )
    denial = InternalServerError(
        "Error code: 503",
        response=httpx.Response(
            503,
            json={"error": {"code": "moderation_recovery_denied", "type": "moderation_recovery_denied", "message": "no"}},
            request=_request(),
        ),
        body={"code": "moderation_recovery_denied", "type": "moderation_recovery_denied", "message": "no"},
    )
    ordinary = InternalServerError(
        "Error code: 503",
        response=httpx.Response(503, json={"error": {"message": "down", "code": "internal_server_error"}}, request=_request()),
        body={"message": "down", "code": "internal_server_error"},
    )

    async def once(error: Exception, *, submission: bool = False) -> int:
        model = _FakeRetryModel(error)
        if submission:
            model._determinflow_recovery_submission = True
        wrapped = _wrap_llm_with_retry(model, {"max_retries": 2, "delays": [0, 0]})
        with pytest.raises(InternalServerError):
            await wrapped.ainvoke("input")
        return model.calls

    assert asyncio.run(once(moderation)) == 1
    assert asyncio.run(once(denial)) == 1
    assert asyncio.run(once(ordinary, submission=True)) == 1
    assert asyncio.run(once(ordinary)) == 3
    assert sleeps == [0, 0]


def test_partial_moderation_stream_is_not_retried_or_appended(monkeypatch):
    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr("src.core.llm_client.asyncio.sleep", fake_sleep)
    error = APIError(
        "Upstream content review interrupted the response.",
        _request(),
        body=_recovery_body(),
    )

    async def collect():
        model = _FakeRetryModel(error)
        wrapped = _wrap_llm_with_retry(model, {"max_retries": 2, "delays": [0, 0]})
        chunks = []
        with pytest.raises(APIError):
            async for chunk in wrapped.astream("input"):
                chunks.append(chunk)
        return model.calls, chunks

    calls, chunks = asyncio.run(collect())
    assert calls == 1
    assert chunks == [_PARTIAL]


def _models(tmp_path: Path) -> ModelManager:
    path = tmp_path / "models_config.json"
    path.write_text(json.dumps({
        "default_params": {"temperature": 0.7},
        "retry": {"max_retries": 2, "delays": [0, 0]},
        "providers": {
            "openai": {
                "name": "OpenAI Compatible",
                "provider_type": "openai_compatible",
                "api_format": "openai",
                "base_url": "https://relay.example.invalid/v1",
                "api_key": "test-key",
                "models": ["gpt-test"],
                "hyperparameter_values": {},
            }
        },
    }), encoding="utf-8")
    return ModelManager(str(path))


def _fingerprint() -> str:
    digest = build_workflow_llm_request_fingerprint(
        workflow_id="wf-moderation",
        task_id="task-moderation",
        node_id="writer",
        model="openai:gpt-test",
        agent_type="writer",
        input_snapshot={},
        model_params={"temperature": 0.2},
    )
    assert digest is not None
    return digest


def test_create_llm_puts_recovery_only_in_request_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: _models(tmp_path),
    )
    digest = _fingerprint()
    llm = create_llm(
        model_override="openai:gpt-test",
        request_fingerprint=digest,
        moderation_recovery=mark_recovery_submitted(_pending()),
        streaming=False,
    )
    headers = dict(llm.default_headers or {})
    headers.update(dict(llm.root_client.default_headers or {}))
    assert headers[REQUEST_FINGERPRINT_HEADER] == digest
    assert headers[RECOVERY_SOURCE_HEADER] == _SOURCE
    assert headers[RECOVERY_REASON_HEADER] == RECOVERY_REASON
    assert "x-oneapi-request-id" not in {key.lower() for key in headers}
    blob = json.dumps(llm.model_kwargs, default=str)
    assert _SOURCE not in blob
    assert llm.max_retries == 0

    plain = create_llm(model_override="openai:gpt-test", streaming=False)
    plain_headers = {
        key.lower() for key in dict(plain.default_headers or {})
    }
    assert RECOVERY_SOURCE_HEADER.lower() not in plain_headers


def test_real_sdk_does_not_retry_structured_moderation_http(tmp_path, monkeypatch):
    calls = {"n": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, json=_envelope())

    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: _models(tmp_path),
    )

    async def invoke():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            llm = create_llm(
                model_override="openai:gpt-test",
                streaming=False,
                http_async_client=client,
            )
            await llm.ainvoke("hello")

    with pytest.raises(InternalServerError) as caught:
        asyncio.run(invoke())
    assert calls["n"] == 1
    assert observe_moderation_recovery(caught.value)["source_request_id"] == _SOURCE


def _sse(events: list[dict], *, gateway_id: str) -> httpx.Response:
    payload = "".join("data: " + json.dumps(item) + "\n\n" for item in events)
    return httpx.Response(
        200,
        headers={
            "Content-Type": "text/event-stream",
            "X-Oneapi-Request-Id": gateway_id,
        },
        content=payload.encode(),
    )


def _moderation_sse(source: str, *, eligible: bool = True, fallback_used: bool = False, partial: str = _PARTIAL):
    return [
        {
            "id": "chatcmpl-partial",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-test",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": partial},
                "finish_reason": None,
            }],
        },
        _envelope(source=source, eligible=eligible, fallback_used=fallback_used),
    ]


def _success_sse(text: str):
    return [
        {
            "id": "chatcmpl-ok",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-test",
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": text},
                "finish_reason": None,
            }],
        },
        {
            "id": "chatcmpl-ok",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-test",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
    ]


def _agent_definition() -> AgentDefinition:
    return AgentDefinition(
        agent_type="writer",
        description="moderation recovery writer",
        tools=[],
        model="openai:gpt-test",
        model_params={"temperature": 0.2},
        system_prompt_template="",
        max_turns=2,
    )


async def _run_attempt(engine: WorkflowEngine, manager: SessionManager, state: NodeExecutionState, workspace: Path):
    node = WorkflowNode(
        id="writer",
        node_type="agent",
        agent_type="writer",
        first_message="Write the chapter",
        system_prompt_template="Stay in character",
        enable_complete_node_task=False,
        output_variable="draft",
        auto_retry_count=3,
        model_override="openai:gpt-test",
    )
    definition = WorkflowDef(workflow_id="wf-moderation", nodes=[node])
    return await engine._execute_node(
        definition,
        node,
        state,
        workspace,
        workflow_id="wf-moderation",
        task_id="task-moderation",
        task_name="moderation",
        parameter_values={},
        node_states={},
    )


async def _shutdown(manager: SessionManager) -> None:
    from src.agent.session import _persistence_manager
    from src.workflow import engine as engine_module

    for session in list(manager.sessions.values()):
        _persistence_manager.unregister(session.session_id)
        consumer = getattr(session, "_consumer_task", None)
        if consumer is not None and not consumer.done():
            consumer.cancel()
        stop = getattr(session, "stop_consumer", None)
        if callable(stop):
            await stop()
    for task in list(manager._sub_tasks.values()):
        if not task.done():
            task.cancel()
    for task in list(manager._sub_tasks.values()):
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    if engine_module._current_engine is not None and getattr(
        engine_module._current_engine, "_session_manager", None
    ) is manager:
        engine_module._current_engine = None


def test_sdk_failure_retries_once_with_recovery_headers_and_discards_partial(
    tmp_path, monkeypatch,
):
    # Checkpoint off keeps this ordinary moderation auto-retry. An enabled native
    # failure stays on the same session until explicit resume.
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return _sse(_moderation_sse(_SOURCE), gateway_id=_SOURCE)
        return _sse(_success_sse(_RECOVERED), gateway_id="gw_recovered")

    _install_runtime(monkeypatch, tmp_path, handler)
    workspace = tmp_path / "ws"
    workspace.mkdir()

    async def scenario():
        manager = SessionManager()
        _stub_session_services(manager)
        engine = WorkflowEngine(manager)
        try:
            failed = await _run_attempt(
                engine, manager, NodeExecutionState(node_id="writer"), workspace,
            )
            assert failed.status == "failed"
            assert failed.summary == ""
            assert failed.outputs == {}
            assert _PARTIAL not in failed.error
            assert _SOURCE not in failed.error
            assert failed.moderation_recovery["source_request_id"] == _SOURCE
            assert failed.moderation_recovery["phase"] == "pending"
            node = WorkflowNode(id="writer", auto_retry_count=3)
            assert can_auto_retry(node, failed) is True
            for session in manager.sessions.values():
                assert _PARTIAL not in json.dumps(session.record, default=str)
            waiting = prepare_node_retry(
                failed,
                trigger=AUTO_RETRY_TRIGGER,
                next_retry_at="2026-09-28T00:00:00+00:00",
            )
            restored = WorkflowTask.from_dict(json.loads(json.dumps(
                WorkflowTask(
                    workflow_id="wf-moderation",
                    task_id="task-moderation",
                    status="retry_waiting",
                    node_states={"writer": waiting},
                ).to_dict()
            )))
            started = activate_scheduled_retry(restored.node_states["writer"])
            recovered = await _run_attempt(engine, manager, started, workspace)
            return failed, recovered
        finally:
            await _shutdown(manager)

    failed, recovered = asyncio.run(scenario())
    assert recovered.status == "completed"
    assert recovered.outputs.get("draft") == _RECOVERED
    assert recovered.moderation_recovery == {}
    assert recovered.attempt_history[-1]["moderation_recovery"]["phase"] == "completed"
    assert len(requests) == 2
    first, second = requests
    assert RECOVERY_SOURCE_HEADER not in first.headers
    assert second.headers[RECOVERY_SOURCE_HEADER] == _SOURCE
    assert second.headers[RECOVERY_REASON_HEADER] == RECOVERY_REASON
    assert first.headers[REQUEST_FINGERPRINT_HEADER] == second.headers[REQUEST_FINGERPRINT_HEADER]
    assert len(first.headers[REQUEST_FINGERPRINT_HEADER]) == 64
    for request in requests:
        assert "x-oneapi-request-id" not in {key.lower() for key in request.headers}
        body = request.content.decode()
        assert _PARTIAL not in body
        assert _SOURCE not in body
        assert "Stay in character" in body or "Write the chapter" in body
    assert _PARTIAL not in failed.summary


@pytest.mark.parametrize("failure_kind", ["review", "server", "connection"])
def test_recovery_submission_failure_does_not_continue_ordinary_retry(
    tmp_path, monkeypatch, failure_kind,
):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return _sse(_moderation_sse(_SOURCE), gateway_id=_SOURCE)
        if failure_kind == "server":
            return httpx.Response(500, json={"error": {"message": "busy", "type": "server_error"}})
        if failure_kind == "connection":
            raise httpx.ConnectError("offline", request=request)
        return _sse(
            _moderation_sse(_SECOND_SOURCE, partial="SECOND_PARTIAL"),
            gateway_id=_SECOND_SOURCE,
        )

    _install_runtime(monkeypatch, tmp_path, handler)

    async def scenario():
        manager = SessionManager()
        _stub_session_services(manager)
        engine = WorkflowEngine(manager)
        workspace = tmp_path / "ws"
        workspace.mkdir()
        try:
            failed = await _run_attempt(
                engine, manager, NodeExecutionState(node_id="writer"), workspace,
            )
            waiting = prepare_node_retry(
                failed, trigger=AUTO_RETRY_TRIGGER, next_retry_at=None,
            )
            second = await _run_attempt(
                engine,
                manager,
                activate_scheduled_retry(waiting) if waiting.status == "retry_waiting" else waiting,
                workspace,
            )
            node = WorkflowNode(id="writer", auto_retry_count=3, fail_auto_skip=True)
            return second, can_auto_retry(node, second)
        finally:
            await _shutdown(manager)

    state, retryable = asyncio.run(scenario())
    assert len(requests) == 2
    assert requests[1].headers[RECOVERY_SOURCE_HEADER] == _SOURCE
    assert state.status == "failed"
    assert state.moderation_recovery["terminal"] is True
    assert state.moderation_recovery["source_request_id"] == _SOURCE
    assert _SECOND_SOURCE not in json.dumps(state.moderation_recovery)
    assert "SECOND_PARTIAL" not in state.summary
    assert "SECOND_PARTIAL" not in state.error
    assert retryable is False


def test_ineligible_metadata_does_not_schedule_recovery_or_ordinary_retry(
    tmp_path, monkeypatch,
):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _sse(_moderation_sse(_SOURCE, eligible=False), gateway_id=_SOURCE)

    _install_runtime(monkeypatch, tmp_path, handler)

    async def scenario():
        manager = SessionManager()
        _stub_session_services(manager)
        engine = WorkflowEngine(manager)
        workspace = tmp_path / "ws"
        workspace.mkdir()
        try:
            failed = await _run_attempt(
                engine, manager, NodeExecutionState(node_id="writer"), workspace,
            )
            node = WorkflowNode(id="writer", auto_retry_count=3)
            return failed, can_auto_retry(node, failed)
        finally:
            await _shutdown(manager)

    failed, retryable = asyncio.run(scenario())
    assert len(requests) == 1
    assert RECOVERY_SOURCE_HEADER not in requests[0].headers
    assert failed.moderation_recovery["eligible"] is False
    assert failed.moderation_recovery["terminal"] is True
    assert retryable is False


def test_missing_recovery_metadata_keeps_ordinary_retry_without_headers(
    tmp_path, monkeypatch,
):
    # Checkpoint off keeps this ordinary retry. Enabled native work does not
    # auto-retry or auto-skip just because recovery metadata is absent.
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    requests: list[httpx.Request] = []
    bare = {
        "error": {
            "type": "upstream_moderation",
            "code": "upstream_moderation",
            "message": "Upstream content review interrupted the response.",
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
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
        return _sse(_success_sse(_RECOVERED), gateway_id="gw_plain_retry")

    _install_runtime(monkeypatch, tmp_path, handler)

    async def scenario():
        manager = SessionManager()
        _stub_session_services(manager)
        engine = WorkflowEngine(manager)
        workspace = tmp_path / "ws"
        workspace.mkdir()
        try:
            failed = await _run_attempt(
                engine, manager, NodeExecutionState(node_id="writer"), workspace,
            )
            assert failed.moderation_recovery == {}
            node = WorkflowNode(id="writer", auto_retry_count=1)
            assert can_auto_retry(node, failed) is True
            retried = await _run_attempt(
                engine,
                manager,
                prepare_node_retry(failed, trigger=AUTO_RETRY_TRIGGER),
                workspace,
            )
            return retried
        finally:
            await _shutdown(manager)

    recovered = asyncio.run(scenario())
    assert recovered.status == "completed"
    assert len(requests) == 2
    assert RECOVERY_SOURCE_HEADER not in requests[1].headers
    assert requests[1].headers[REQUEST_FINGERPRINT_HEADER] == requests[0].headers[REQUEST_FINGERPRINT_HEADER]
    assert _PARTIAL not in requests[1].content.decode()


def test_session_discards_a_committed_partial_assistant_message():
    session = AgentSession(
        session_type="sub",
        workflow_id="wf-moderation",
        task_id="task-moderation",
        task_description="Write the chapter",
    )
    from langchain_core.messages import AIMessage

    session.record = [
        {"type": "user", "content": "Write the chapter"},
        {"type": "assistant", "content": _PARTIAL},
    ]
    session.lc_messages = [AIMessage(content=_PARTIAL)]
    error = APIError(
        "Upstream content review interrupted the response.",
        _request(),
        body=_recovery_body(),
    )
    session._note_moderation_failure(error, [_PARTIAL])

    assert [item["type"] for item in session.record] == ["user"]
    assert session.lc_messages == []
    assert session.moderation_recovery["source_request_id"] == _SOURCE
    assert "moderation_recovery" not in session.to_dict()

    kept = AgentSession(session_type="sub", workflow_id="wf", task_id="task")
    kept.record = [{
        "type": "assistant",
        "content": _PARTIAL,
        "tool_calls": [{"id": "call_1"}],
    }]
    kept._note_moderation_failure(error, [_PARTIAL])
    assert kept.record[0]["tool_calls"][0]["id"] == "call_1"


def test_agent_invalidates_partial_output_file_and_keeps_metadata_out_of_prompt(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    output = workspace / "chapter.txt"
    output.write_text("old")
    captured: dict = {}

    class FakeSessions:
        def __init__(self):
            self.sessions = {}

        async def create_sub_session(self, **kwargs):
            captured.update(kwargs)
            output.write_text(_PARTIAL)
            session_id = "node-session"
            self.sessions[session_id] = SimpleNamespace(
                moderation_recovery=_pending(),
                record=[{"type": "assistant", "content": _PARTIAL}],
            )
            kwargs["on_auto_complete"](
                session_id,
                _PARTIAL,
                "failure",
                f"raw {_SOURCE}",
            )
            return {"success": True, "session_id": session_id}

    node = WorkflowNode(
        id="writer",
        node_type="agent",
        agent_type="writer",
        first_message="Write the chapter",
        system_prompt_template="Stay in character",
        enable_complete_node_task=False,
        save_output_to_file=True,
        output_file_path="chapter.txt",
        node_params={"clear_output_before_attempt": True},
    )
    state = NodeExecutionState(
        node_id="writer",
        status="pending",
        next_attempt_trigger=AUTO_RETRY_TRIGGER,
        moderation_recovery=_pending(),
        input_snapshot={"topic": "frozen"},
    )
    result = asyncio.run(AgentNode().execute(NodeContext(
        definition=WorkflowDef(workflow_id="wf-moderation", nodes=[node]),
        node_def=node,
        node_state=state,
        session_manager=FakeSessions(),
        workflow_id="wf-moderation",
        task_id="task-moderation",
        parameter_values={"topic": "frozen"},
        shared_ws=workspace,
    )))

    assert not output.exists()
    assert result.status == "failed"
    assert result.summary == ""
    assert result.outputs == {}
    assert result.moderation_recovery["terminal"] is True
    assert captured["task_description"] == "Write the chapter"
    assert captured["custom_prompt"] == "Stay in character"
    assert _SOURCE not in captured["task_description"]
    assert _SOURCE not in captured["custom_prompt"]
    assert _PARTIAL not in captured["task_description"]
    assert captured["moderation_recovery"]["phase"] == "submitted"
    assert captured["moderation_recovery"]["source_request_id"] == _SOURCE


def _install_runtime(monkeypatch, tmp_path: Path, handler) -> None:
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
    async def no_save(self, *args, **kwargs):
        self._save_dirty = False
        return None
    monkeypatch.setattr(AgentSession, "async_save", no_save)
    monkeypatch.setattr(AgentSession, "save", lambda self: None)


def _stub_session_services(manager: SessionManager) -> None:
    manager._prompt_builder = SimpleNamespace(
        build=lambda _agent_type, **_kwargs: "system-prompt",
    )
    manager._tool_assembler = SimpleNamespace(build=lambda *_args, **_kwargs: [])
