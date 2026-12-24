from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from openai import BadRequestError, ContentFilterFinishReasonError

from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_errors import workflow_agent_failure_error
from src.agent.session_manager import SessionManager

_CONTROLLED_LAST_ERROR_FIELDS = {
    "code",
    "message",
    "occurred_at",
    "provider_error_code",
}


class _EventGraph:
    def __init__(self, events: list[dict], error: BaseException | None = None):
        self.events = events
        self.error = error
        self.called = False

    async def astream_events(self, *_args, **_kwargs):
        self.called = True
        for event in self.events:
            yield event
        if self.error is not None:
            raise self.error


class _HangGraph:
    def __init__(self):
        self.started = asyncio.Event()

    async def astream_events(self, *_args, **_kwargs):
        self.started.set()
        await asyncio.Event().wait()
        if False:
            yield {}


def _content_exists_risk_error() -> BadRequestError:
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://example.test"),
    )
    return BadRequestError(
        "Error code: 400 - Content Exists Risk",
        response=response,
        body={"error": {"message": "Content Exists Risk"}},
    )


def _generic_bad_request() -> BadRequestError:
    response = httpx.Response(
        400,
        request=httpx.Request("POST", "https://example.test"),
    )
    return BadRequestError(
        "Error code: 400 - invalid_request_error",
        response=response,
        body=None,
    )


def _interrupt_cases() -> list[tuple[str, BaseException, str, tuple[str, ...]]]:
    return [
        (
            "recursion",
            GraphRecursionError("Recursion limit of 25 reached"),
            "轮次上限",
            ("Content Exists Risk", "ContentFilterFinishReasonError"),
        ),
        (
            "content_exists_risk",
            _content_exists_risk_error(),
            "Content Exists Risk",
            ("轮次上限", "ContentFilterFinishReasonError"),
        ),
        (
            "content_filter",
            ContentFilterFinishReasonError(),
            "ContentFilterFinishReasonError",
            ("轮次上限", "Content Exists Risk"),
        ),
    ]


def _assert_controlled_last_error(last_error: dict | None) -> None:
    assert isinstance(last_error, dict)
    assert set(last_error) <= _CONTROLLED_LAST_ERROR_FIELDS
    assert "prompt" not in last_error
    assert "content" not in last_error
    assert "body" not in last_error
    assert last_error.get("message")


async def _silence_save(*_args, **_kwargs):
    return None


async def _silence_compress(*_args, **_kwargs):
    return None


def _attach_local_runtime(session: AgentSession, graph) -> list[dict]:
    emitted: list[dict] = []

    async def capture(event: dict):
        emitted.append(event)

    session.compiled_graph = graph
    session.async_save = _silence_save
    session._check_and_compress_messages = _silence_compress
    session._default_event_callback = capture
    return emitted


async def _send(session: AgentSession, emitted: list[dict], content: str = "run task"):
    async def capture(event: dict):
        emitted.append(event)

    return await session.send_message(content, capture, max_rounds=1)


def _workflow_sub_session() -> AgentSession:
    return AgentSession(
        session_type="sub",
        agent_type="test",
        workflow_id="wf-terminal",
        task_id="task-terminal",
        runtime_scope="workflow",
    )


def _interactive_main_session() -> AgentSession:
    return AgentSession(session_type="main", agent_type="test", runtime_scope="interactive")


def _interactive_sub_session() -> AgentSession:
    return AgentSession(session_type="sub", agent_type="test", runtime_scope="interactive")


def test_workflow_sub_session_fails_closed_with_distinguishable_reasons():
    async def scenario():
        results = []
        for name, error, needle, forbidden in _interrupt_cases():
            session = _workflow_sub_session()
            emitted = _attach_local_runtime(session, _EventGraph([], error=error))
            raised = None
            try:
                await _send(session, emitted)
            except BaseException as exc:
                raised = exc
            results.append((name, session, emitted, raised, needle, forbidden, error))
        return results

    for name, session, emitted, raised, needle, forbidden, error in asyncio.run(scenario()):
        assert session.status == "error", name
        assert raised is error, name
        terminal = next(event for event in emitted if event.get("type") == "error")
        assert terminal["terminal"] is True, name
        assert needle in terminal["message"], (name, terminal["message"])
        for item in forbidden:
            assert item not in terminal["message"], (name, terminal["message"])
        _assert_controlled_last_error(session.last_error)
        assert needle in session.last_error["message"], name
        persisted = session.to_dict()
        assert persisted["status"] == "error", name
        _assert_controlled_last_error(persisted.get("last_error"))
        assert needle in persisted["last_error"]["message"], name


def test_workflow_interrupt_public_error_does_not_include_raw_provider_payload():
    secret = "private-provider-response-sentinel"
    error = _content_exists_risk_error()
    error.message = f"Content Exists Risk: {secret}"
    error.args = (error.message,)

    async def scenario():
        session = _workflow_sub_session()
        emitted = _attach_local_runtime(session, _EventGraph([], error=error))
        try:
            await _send(session, emitted)
        except BadRequestError as exc:
            assert exc is error
        else:
            raise AssertionError("Workflow interruption must propagate")
        return session, emitted

    session, emitted = asyncio.run(scenario())
    assert "Content Exists Risk" in session.last_error["message"]
    assert secret not in session.last_error["message"]
    assert secret not in session.to_dict()["last_error"]["message"]
    terminal = next(event for event in emitted if event.get("terminal"))
    assert secret not in terminal["message"]


def test_interactive_main_keeps_running_and_shows_warning():
    async def scenario():
        results = []
        for name, error, _needle, _forbidden in _interrupt_cases():
            session = _interactive_main_session()
            emitted = _attach_local_runtime(session, _EventGraph([], error=error))
            raised = None
            reply = None
            try:
                reply = await _send(session, emitted)
            except BaseException as exc:
                raised = exc
            results.append((name, session, emitted, raised, reply, error))
        return results

    expected_display = {
        "recursion": "recursion_limit_reached",
        "content_exists_risk": "content_safety_warning",
        "content_filter": "content_filter_warning",
    }
    for name, session, emitted, raised, reply, error in asyncio.run(scenario()):
        assert raised is None, name
        assert reply == "", name
        assert session.status == "running", name
        assert session.last_error is None, name
        assert session.failed_turn is None, name
        assert any(event.get("type") == "stream_end" for event in emitted), name
        assert not any(event.get("type") == "error" for event in emitted), name
        display_types = {message.get("type") for message in session.record}
        assert expected_display[name] in display_types, name


def test_interactive_sub_session_semantics_are_unchanged():
    async def scenario():
        session = _interactive_sub_session()
        emitted = _attach_local_runtime(
            session,
            _EventGraph([], error=GraphRecursionError("Recursion limit of 25 reached")),
        )
        reply = await _send(session, emitted)
        return session, emitted, reply

    session, emitted, reply = asyncio.run(scenario())
    assert reply == ""
    assert session.status == "running"
    assert session.last_error is None
    assert any(event.get("type") == "stream_end" for event in emitted)
    assert not any(event.get("type") == "error" and event.get("terminal") for event in emitted)


def test_generic_exception_and_bad_request_still_fail_workflow_sub():
    async def scenario(error: Exception):
        session = _workflow_sub_session()
        emitted = _attach_local_runtime(session, _EventGraph([], error=error))
        raised = None
        try:
            await _send(session, emitted)
        except type(error) as exc:
            raised = exc
        return session, emitted, raised

    runtime_session, runtime_events, runtime_error = asyncio.run(
        scenario(RuntimeError("provider failed"))
    )
    assert runtime_error is not None
    assert runtime_session.status == "error"
    terminal = next(event for event in runtime_events if event.get("type") == "error")
    assert terminal["terminal"] is True
    _assert_controlled_last_error(runtime_session.last_error)

    bad_session, bad_events, bad_error = asyncio.run(scenario(_generic_bad_request()))
    assert bad_error is not None
    assert bad_session.status == "error"
    assert next(event for event in bad_events if event.get("type") == "error")["terminal"] is True


def test_successful_workflow_sub_session_still_completes():
    async def scenario():
        session = _workflow_sub_session()
        final = AIMessage(content="节点完成")
        graph = _EventGraph(
            [
                {
                    "event": "on_chat_model_end",
                    "run_id": "ok-run",
                    "data": {"output": final},
                },
                {
                    "event": "on_chain_end",
                    "tags": [],
                    "data": {
                        "output": {
                            "messages": [HumanMessage(content="run task"), final],
                            "remaining_rounds": 3,
                        }
                    },
                },
            ]
        )
        emitted = _attach_local_runtime(session, graph)
        reply = await _send(session, emitted)
        return session, emitted, reply

    session, emitted, reply = asyncio.run(scenario())
    assert reply == "节点完成"
    assert session.status == "completed"
    assert session.last_error is None
    assert [event["type"] for event in emitted if event["type"] in {"stream_start", "stream_end"}] == [
        "stream_start",
        "stream_end",
    ]


def test_workflow_interrupt_finishes_unsettled_tools():
    async def scenario():
        model_output = AIMessage(
            content="",
            tool_calls=[{"id": "call-1", "name": "lookup", "args": {"q": "a"}}],
        )
        graph = _EventGraph(
            [
                {
                    "event": "on_chat_model_end",
                    "run_id": "model-run",
                    "data": {"output": model_output},
                },
                {
                    "event": "on_tool_start",
                    "run_id": "node-1",
                    "name": "lookup",
                    "data": {"input": {"q": "a"}},
                },
            ],
            error=GraphRecursionError("Recursion limit of 25 reached"),
        )
        session = _workflow_sub_session()
        emitted = _attach_local_runtime(session, graph)
        try:
            await _send(session, emitted)
        except GraphRecursionError:
            pass
        return session, emitted

    session, emitted = asyncio.run(scenario())
    assert session.status == "error"
    tool_end = next(event for event in emitted if event.get("type") == "tool_end")
    assert tool_end["status"] == "failed"
    tool_record = next(message for message in session.record if message.get("type") == "tool")
    assert tool_record["tool_status"] == "failed"


def _agent_definition() -> AgentDefinition:
    return AgentDefinition(
        agent_type="writer",
        description="terminal error writer",
        tools=[],
        model="openai:gpt-test",
        system_prompt_template="",
    )


def _stub_sub_session_graph(monkeypatch, graph_factory):
    saved_snapshots: list[dict] = []

    def fake_create_llm(**_kwargs):
        return SimpleNamespace(name="llm")

    def fake_setup_graph(self, *, llm, tools):
        self.tools = tools
        self.compiled_graph = graph_factory()

    async def fake_async_save(self, **_kwargs):
        saved_snapshots.append(
            {
                "session_id": self.session_id,
                "status": self.status,
                "last_error": dict(self.last_error) if self.last_error else None,
            }
        )

    async def fake_compress(self, *args, **kwargs):
        return None

    monkeypatch.setattr("src.core.llm_client.create_llm", fake_create_llm)
    monkeypatch.setattr(AgentSession, "setup_graph", fake_setup_graph)
    monkeypatch.setattr(AgentSession, "start_consumer", lambda self: None)
    monkeypatch.setattr(AgentSession, "async_save", fake_async_save)
    monkeypatch.setattr(AgentSession, "_check_and_compress_messages", fake_compress)
    return saved_snapshots


def _stub_agent_definition(monkeypatch) -> AgentDefinition:
    agent_def = _agent_definition()
    monkeypatch.setattr(
        "src.agent.definition.get_agent_definition",
        lambda agent_type: agent_def if agent_type == "writer" else None,
    )
    monkeypatch.setattr(
        "src.agent.definition.get_default_agent_definition",
        lambda: agent_def,
    )
    return agent_def


def _manager_with_capture() -> tuple[SessionManager, list[dict]]:
    manager = SessionManager()
    manager._prompt_builder = SimpleNamespace(
        build=lambda _agent_type, **_kwargs: "system-prompt",
    )
    manager._tool_assembler = SimpleNamespace(build=lambda *_args, **_kwargs: [])
    captured: list[dict] = []

    def fake_make_event_callback(self, session_id: str):
        async def callback(event: dict):
            captured.append({**event, "session_id": session_id})
        return callback

    manager._make_event_callback = fake_make_event_callback.__get__(manager, SessionManager)
    return manager, captured


async def _create_and_drain(manager: SessionManager, **kwargs) -> dict:
    completions: list[tuple] = []

    def on_auto_complete(session_id, summary, status, error):
        completions.append((session_id, summary, status, error))

    result = await manager.create_sub_session(
        on_auto_complete=on_auto_complete,
        **kwargs,
    )
    assert result["success"] is True
    task = manager._sub_tasks.get(result["session_id"])
    if task is not None:
        await asyncio.wait_for(task, timeout=2)
    result["_completions"] = completions
    return result


@pytest.mark.parametrize("case_index", [0, 1, 2])
def test_workflow_interrupt_public_notifications_and_callback_are_safe(monkeypatch, case_index):
    _stub_agent_definition(monkeypatch)
    _name, error, needle, _forbidden = _interrupt_cases()[case_index]
    marker = "private-provider-response-sentinel"
    error.args = (f"{str(error)}: {marker}",)
    if hasattr(error, "message"):
        error.message = error.args[0]
    _stub_sub_session_graph(monkeypatch, lambda: _EventGraph([], error=error))

    async def scenario():
        manager, events = _manager_with_capture()
        notifications = manager.notification_broadcaster.subscribe()
        created = await _create_and_drain(
            manager, task_description="synthetic safety regression",
            agent_type="writer", is_workflow_node=True,
            workflow_id="wf-terminal", task_id="task-terminal", node_id="writer",
        )
        captured = []
        while not notifications.empty():
            captured.append(notifications.get_nowait())
        return manager.sessions[created["session_id"]], created, events, captured

    session, created, events, notifications = asyncio.run(scenario())
    assert session.status == "error"
    assert needle in created["_completions"][-1][3]
    assert marker not in created["_completions"][-1][3]
    assert marker not in session.to_dict()["last_error"]["message"]
    assert all("parent_session_id" not in notification for notification in notifications)
    for event in events + notifications:
        for key in ("message", "content", "error"):
            assert marker not in str(event.get(key, ""))


def test_workflow_create_sub_session_callback_keeps_interrupt_reasons(monkeypatch):
    _stub_agent_definition(monkeypatch)

    async def scenario():
        outcomes = []
        for name, error, needle, forbidden in _interrupt_cases():
            saved = _stub_sub_session_graph(monkeypatch, lambda error=error: _EventGraph([], error=error))
            manager, events = _manager_with_capture()
            created = await _create_and_drain(
                manager,
                task_description="write without sending prompt body to diagnostics",
                agent_type="writer",
                is_workflow_node=True,
                workflow_id="wf-terminal",
                task_id="task-terminal",
                node_id="writer",
            )
            session = manager.sessions[created["session_id"]]
            outcomes.append((name, session, created, events, saved, needle, forbidden, error))
        return outcomes

    for name, session, created, events, saved, needle, forbidden, error in asyncio.run(scenario()):
        assert session.status == "error", name
        completions = created["_completions"]
        assert completions, name
        _session_id, _summary, status, callback_error = completions[-1]
        assert status == "failure", name
        assert needle in callback_error, (name, callback_error)
        for item in forbidden:
            assert item not in callback_error, (name, callback_error)
        expected = workflow_agent_failure_error(session_status="error", exception=error)
        assert callback_error == expected, name
        terminal = next(event for event in events if event.get("type") == "error")
        assert terminal["terminal"] is True, name
        assert needle in terminal["message"], name
        _assert_controlled_last_error(session.last_error)
        assert any(snapshot["status"] == "error" for snapshot in saved), name
        assert all(
            snapshot["last_error"] is None
            or set(snapshot["last_error"]) <= _CONTROLLED_LAST_ERROR_FIELDS
            for snapshot in saved
        ), name


def test_interactive_create_sub_session_still_swallows_interrupt(monkeypatch):
    _stub_agent_definition(monkeypatch)
    error = _content_exists_risk_error()
    _stub_sub_session_graph(monkeypatch, lambda: _EventGraph([], error=error))

    async def scenario():
        manager, events = _manager_with_capture()
        created = await _create_and_drain(
            manager,
            task_description="chat sub session",
            agent_type="writer",
        )
        session = manager.sessions[created["session_id"]]
        return session, created, events

    session, created, events = asyncio.run(scenario())
    assert session.status == "running"
    assert session.last_error is None
    assert created["_completions"][-1][2] == "failure"
    assert created["_completions"][-1][3] == "Agent 执行被中断（状态: running)"
    assert any(event.get("type") == "stream_end" for event in events)
    assert not any(event.get("type") == "error" and event.get("terminal") for event in events)


def test_interactive_create_sub_session_success_callback_does_not_leak_into_later_inbox_turn(monkeypatch):
    from src.agent.session import SessionMessage
    _stub_agent_definition(monkeypatch)
    def graph():
        final = AIMessage(content="done")
        return _EventGraph([
            {"event": "on_chat_model_end", "run_id": "ok-run", "data": {"output": final}},
            {"event": "on_chain_end", "tags": [], "data": {"output": {
                "messages": [HumanMessage(content="write"), final], "remaining_rounds": 2}}},
        ])
    _stub_sub_session_graph(monkeypatch, graph)
    async def scenario():
        manager, _events = _manager_with_capture()
        created = await _create_and_drain(manager, task_description="write", agent_type="writer")
        session = manager.sessions[created["session_id"]]
        assert created["_completions"] == [(session.session_id, "done", "success", "")]
        session.compiled_graph = graph()
        await session._process_message(SessionMessage(priority=0, content="later manual input"))
        assert created["_completions"] == [(session.session_id, "done", "success", "")]
    asyncio.run(scenario())


def test_workflow_create_sub_session_success_and_cancel(monkeypatch):
    _stub_agent_definition(monkeypatch)

    async def success_case():
        final = AIMessage(content="done")
        _stub_sub_session_graph(
            monkeypatch,
            lambda: _EventGraph(
                [
                    {
                        "event": "on_chat_model_end",
                        "run_id": "ok-run",
                        "data": {"output": final},
                    },
                    {
                        "event": "on_chain_end",
                        "tags": [],
                        "data": {
                            "output": {
                                "messages": [HumanMessage(content="write"), final],
                                "remaining_rounds": 2,
                            }
                        },
                    },
                ]
            ),
        )
        manager, events = _manager_with_capture()
        created = await _create_and_drain(
            manager,
            task_description="write",
            agent_type="writer",
            is_workflow_node=True,
            workflow_id="wf-terminal",
            task_id="task-terminal",
            node_id="writer",
        )
        session = manager.sessions[created["session_id"]]
        return session, created, events

    session, created, events = asyncio.run(success_case())
    assert session.status == "completed"
    assert created["_completions"][-1][2] == "success"
    assert created["_completions"][-1][3] == ""
    assert any(event.get("type") == "stream_end" for event in events)

    async def cancel_case():
        hang = _HangGraph()
        _stub_sub_session_graph(monkeypatch, lambda: hang)
        manager, _events = _manager_with_capture()
        completions: list[tuple] = []

        def on_auto_complete(session_id, summary, status, error):
            completions.append((session_id, summary, status, error))

        created = await manager.create_sub_session(
            task_description="write",
            agent_type="writer",
            is_workflow_node=True,
            workflow_id="wf-terminal",
            task_id="task-terminal",
            node_id="writer",
            on_auto_complete=on_auto_complete,
        )
        task = manager._sub_tasks[created["session_id"]]
        await asyncio.wait_for(hang.started.wait(), timeout=2)
        task.cancel()
        await asyncio.wait_for(task, timeout=2)
        session = manager.sessions[created["session_id"]]
        return session, completions

    session, completions = asyncio.run(cancel_case())
    assert session.status == "error"
    assert completions[-1][2] == "failure"
    assert completions[-1][3] == "Agent 执行被取消"


# --- Merged from test_workflow_agent_failure_error.py ---
from langgraph.errors import GraphRecursionError
from openai import ContentFilterFinishReasonError

from src.agent.session_errors import (
    keeps_running_after_recoverable_interrupt,
    workflow_agent_failure_error,
)
from src.agent.session_manager import workflow_agent_failure_error as exported_failure_error


def test_api_exception_keeps_upstream_inspection_text():
    error = Exception(
        "Error code: 400 - {'error': {'message': "
        "'Input text data may contain inappropriate content.', "
        "'type': 'data_inspection_failed'}}"
    )

    message = workflow_agent_failure_error(session_status="error", exception=error)

    assert "data_inspection_failed" in message
    assert "inappropriate content" in message
    assert "轮次上限" not in message


def test_recursion_error_identifies_the_known_round_limit():
    message = workflow_agent_failure_error(
        session_status="error",
        exception=GraphRecursionError("Recursion limit of 25 reached"),
    )

    assert message == "Agent 已达到执行轮次上限（GraphRecursionError）"


def test_content_filter_error_identifies_the_known_cause():
    message = workflow_agent_failure_error(
        session_status="error",
        exception=ContentFilterFinishReasonError(),
    )

    assert "ContentFilterFinishReasonError" in message
    assert "安全审查中途拦截" in message
    assert "轮次上限" not in message


def test_session_manager_reexports_failure_error_helper():
    assert exported_failure_error is workflow_agent_failure_error


def test_only_workflow_sub_sessions_fail_closed_on_recoverable_interrupt():
    assert keeps_running_after_recoverable_interrupt(
        session_type="main", runtime_scope="interactive",
    )
    assert keeps_running_after_recoverable_interrupt(
        session_type="sub", runtime_scope="interactive",
    )
    assert keeps_running_after_recoverable_interrupt(
        session_type="main", runtime_scope="workflow",
    )
    assert not keeps_running_after_recoverable_interrupt(
        session_type="sub", runtime_scope="workflow",
    )
