"""Contract tests for entry-layer session action wrappers and tolerant seams."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import inspect
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agent import session_access
from src.agent.session_access import (
    SESSION_ACTION_FUNCTIONS,
    SESSION_ACTION_UNSUPPORTED,
    session_action_fork_workflow_message,
    session_action_refresh_session_checkpoint_projection,
    session_action_session_runtime,
)
from src.core.principal import OPERATOR, session_token_principal
from src.web import ws_handlers
from src.web.api_routes import router as api_router
from tests.seam_session_access_allowlist import SESSION_METHODS

EXPECTED_WRAPPED_ACTIONS = (
    "activate_main_session",
    "delete_session",
    "kill_session",
    "resume_checkpoint_session",
    "checkpoint_session_status",
    "stop_checkpoint_session",
    "send_message_to_session",
    "update_session_model",
    "list_session_checkpoint_branches",
    "session_checkpoint_history",
    "fork_main_history",
    "fork_session_checkpoint",
    "open_related_session",
    "switch_session_checkpoint_branch",
    "update_session_meta",
)


class _RecordingManager:
    def __init__(self, method_name: str, *, result=None, error: Exception | None = None):
        self.calls: list[tuple[tuple, dict]] = []
        self._result = result
        self._error = error

        async def _handler(*args, **kwargs):
            self.calls.append((args, kwargs))
            if self._error is not None:
                raise self._error
            return self._result

        setattr(self, method_name, _handler)


def test_session_action_registry_matches_expected_methods() -> None:
    assert set(SESSION_ACTION_FUNCTIONS) == set(EXPECTED_WRAPPED_ACTIONS)
    assert set(SESSION_ACTION_FUNCTIONS) <= set(SESSION_METHODS)
    for method_name, wrapper in SESSION_ACTION_FUNCTIONS.items():
        assert wrapper.__name__ == f"session_action_{method_name}"
        assert getattr(session_access, wrapper.__name__) is wrapper
        assert inspect.iscoroutinefunction(wrapper)


# Each parameter pair verifies one distinct wrapped SessionManager action in SESSION_ACTION_FUNCTIONS.
@pytest.mark.parametrize(
    ("method_name", "wrapper"),
    sorted(SESSION_ACTION_FUNCTIONS.items()),
    ids=sorted(SESSION_ACTION_FUNCTIONS),
)
def test_session_action_rejects_unbound_token_inside_coroutine(method_name: str, wrapper) -> None:
    manager = _RecordingManager(method_name, result={"ok": True})
    token = session_token_principal("bound-session")

    coro = wrapper(manager, "other-session", "pos-arg", principal=token, kw_arg="kw-val")
    assert inspect.iscoroutine(coro)
    with pytest.raises(PermissionError):
        asyncio.run(coro)
    assert manager.calls == []


# Each parameter pair verifies exact forwarding, return value, and exception parity for one wrapped action.
@pytest.mark.parametrize(
    ("method_name", "wrapper"),
    sorted(SESSION_ACTION_FUNCTIONS.items()),
    ids=sorted(SESSION_ACTION_FUNCTIONS),
)
def test_session_action_forwards_arguments_result_and_errors_for_operator_and_bound_token(
    method_name: str,
    wrapper,
) -> None:
    sentinel = {"method": method_name, "marker": object()}
    direct_manager = _RecordingManager(method_name, result=sentinel)
    wrapped_manager = _RecordingManager(method_name, result=sentinel)
    extra_args = ("pos-1", 42)
    extra_kwargs = {"flag": True, "nested": {"k": "v"}}

    direct_result = asyncio.run(
        getattr(direct_manager, method_name)("s-1", *extra_args, **extra_kwargs)
    )
    wrapped_result = asyncio.run(
        wrapper(wrapped_manager, "s-1", *extra_args, principal=OPERATOR, **extra_kwargs)
    )
    assert wrapped_result is direct_result
    assert wrapped_manager.calls == direct_manager.calls == [
        (("s-1", *extra_args), extra_kwargs),
    ]

    bound_manager = _RecordingManager(method_name, result=sentinel)
    bound_result = asyncio.run(
        wrapper(
            bound_manager,
            "s-1",
            *extra_args,
            principal=session_token_principal("s-1"),
            **extra_kwargs,
        )
    )
    assert bound_result is sentinel
    assert bound_manager.calls == [(("s-1", *extra_args), extra_kwargs)]

    boom = RuntimeError(f"boom:{method_name}")
    failing_direct = _RecordingManager(method_name, error=boom)
    failing_wrapped = _RecordingManager(method_name, error=boom)
    with pytest.raises(RuntimeError) as direct_exc:
        asyncio.run(getattr(failing_direct, method_name)("s-1", *extra_args, **extra_kwargs))
    with pytest.raises(RuntimeError) as wrapped_exc:
        asyncio.run(
            wrapper(failing_wrapped, "s-1", *extra_args, principal=OPERATOR, **extra_kwargs)
        )
    assert wrapped_exc.value is direct_exc.value is boom
    assert failing_wrapped.calls == failing_direct.calls


@pytest.mark.parametrize(
    ("method_name", "wrapper"),
    sorted(SESSION_ACTION_FUNCTIONS.items()),
    ids=sorted(SESSION_ACTION_FUNCTIONS),
)
def test_session_action_requires_principal_keyword(method_name: str, wrapper) -> None:
    manager = _RecordingManager(method_name, result=None)
    with pytest.raises(TypeError):
        wrapper(manager, "s-1")


def test_refresh_projection_wrapper_present_missing_and_token_denied() -> None:
    calls: list[str] = []

    async def refresh(session_id: str) -> str:
        calls.append(session_id)
        return "refreshed"

    present = SimpleNamespace(refresh_session_checkpoint_projection=refresh)
    assert (
        asyncio.run(
            session_action_refresh_session_checkpoint_projection(
                present, "s-1", principal=OPERATOR
            )
        )
        == "refreshed"
    )
    assert calls == ["s-1"]

    missing = SimpleNamespace()
    assert (
        asyncio.run(
            session_action_refresh_session_checkpoint_projection(
                missing, "s-1", principal=OPERATOR
            )
        )
        is SESSION_ACTION_UNSUPPORTED
    )

    calls.clear()
    with pytest.raises(PermissionError):
        asyncio.run(
            session_action_refresh_session_checkpoint_projection(
                present, "other", principal=session_token_principal("s-1")
            )
        )
    assert calls == []


def test_session_runtime_wrapper_present_missing_noncallable_and_token_denied() -> None:
    events: list[str] = []
    runtime_session = object()
    fallback_session = object()

    @asynccontextmanager
    async def fake_runtime(session_id: str):
        events.append(f"enter:{session_id}")
        try:
            yield runtime_session
        finally:
            events.append(f"exit:{session_id}")

    present = SimpleNamespace(
        session_runtime=fake_runtime,
        get_session=lambda _sid: (_ for _ in ()).throw(AssertionError("should not fall back")),
    )

    async def use_present():
        async with session_action_session_runtime(present, "s-1", principal=OPERATOR) as session:
            events.append("body")
            return session

    assert asyncio.run(use_present()) is runtime_session
    assert events == ["enter:s-1", "body", "exit:s-1"]

    get_calls: list[str] = []

    def fake_get(session_id: str):
        get_calls.append(session_id)
        return fallback_session

    for stub in (
        SimpleNamespace(get_session=fake_get),
        SimpleNamespace(session_runtime="not-callable", get_session=fake_get),
    ):
        async def use_fallback(mgr=stub):
            async with session_action_session_runtime(mgr, "s-2", principal=OPERATOR) as session:
                return session

        assert asyncio.run(use_fallback()) is fallback_session
    assert get_calls == ["s-2", "s-2"]

    events.clear()
    get_calls.clear()

    async def use_denied():
        async with session_action_session_runtime(
            present, "other", principal=session_token_principal("s-1")
        ):
            pass

    with pytest.raises(PermissionError):
        asyncio.run(use_denied())
    assert events == []
    assert get_calls == []


def test_fork_workflow_message_wrapper_present_missing_and_token_denied() -> None:
    calls: list[tuple[tuple, dict]] = []

    async def fake_fork(session_id: str, content: str, *, attachments=None):
        calls.append(((session_id, content), {"attachments": attachments}))
        return {"success": True, "session_id": "forked"}

    present = SimpleNamespace(fork_workflow_message=fake_fork)
    result = asyncio.run(
        session_action_fork_workflow_message(
            present, "s-1", "hello", principal=OPERATOR, attachments=[{"path": "a.txt"}]
        )
    )
    assert result == {"success": True, "session_id": "forked"}
    assert calls == [(("s-1", "hello"), {"attachments": [{"path": "a.txt"}]})]

    missing = SimpleNamespace()
    assert (
        asyncio.run(
            session_action_fork_workflow_message(
                missing, "s-1", "hello", principal=OPERATOR, attachments=None
            )
        )
        is None
    )

    calls.clear()
    with pytest.raises(PermissionError):
        asyncio.run(
            session_action_fork_workflow_message(
                present, "other", "hello", principal=session_token_principal("s-1")
            )
        )
    assert calls == []


def test_process_checkpoint_resume_default_and_explicit_principal(monkeypatch) -> None:
    calls: list[str] = []
    emitted: list[dict] = []

    async def fake_resume(session_id: str):
        calls.append(session_id)
        return {"success": True}

    async def fake_emit(event: dict):
        emitted.append(event)

    monkeypatch.setattr(ws_handlers.event_bus, "emit_chat", fake_emit)
    manager = SimpleNamespace(resume_checkpoint_session=fake_resume)

    # Default principal (two positional arguments, matching existing test callers).
    asyncio.run(ws_handlers._process_checkpoint_resume(manager, "s-default"))
    assert calls == ["s-default"]
    assert emitted == []

    # Explicit bound token principal succeeds.
    asyncio.run(
        ws_handlers._process_checkpoint_resume(
            manager, "s-bound", principal=session_token_principal("s-bound")
        )
    )
    assert calls == ["s-default", "s-bound"]
    assert emitted == []

    # Explicit unbound token principal is rejected before touching manager.
    asyncio.run(
        ws_handlers._process_checkpoint_resume(
            manager, "s-other", principal=session_token_principal("s-bound")
        )
    )
    assert calls == ["s-default", "s-bound"]
    assert len(emitted) == 1
    assert emitted[0]["type"] == "error"
    assert emitted[0]["session_id"] == "s-other"


def test_proposal_routes_check_principal_without_rejecting_missing_session_early(monkeypatch) -> None:
    called_proposals: list[tuple[str, str, str]] = []

    async def fake_start(sm, session_id, proposal_id, *, storage_retention=None):
        called_proposals.append(("start", session_id, proposal_id))
        return {"ok": True, "session_id": "new-1"}

    async def fake_ignore(sm, session_id, proposal_id):
        called_proposals.append(("ignore", session_id, proposal_id))
        return {"ok": True}

    monkeypatch.setattr("src.agent.session_proposals.start_session_proposal", fake_start)
    monkeypatch.setattr("src.agent.session_proposals.ignore_session_proposal", fake_ignore)

    manager = SimpleNamespace(get_session=lambda _sid: None)
    app = FastAPI()
    app.include_router(api_router)
    app.state.session_manager = manager

    # Operator with missing session: access_session returns None without early 404,
    # delegating archived/missing determination to session_proposals.
    with TestClient(app) as client:
        assert client.post("/api/sessions/m-archived/proposals/p1/start").status_code == 200
        assert client.post("/api/sessions/m-archived/proposals/p1/ignore").status_code == 200
    assert called_proposals == [("start", "m-archived", "p1"), ("ignore", "m-archived", "p1")]

    # Unbound session token is rejected before session_proposals runs.
    called_proposals.clear()
    monkeypatch.setattr(
        "src.web.api_routes.web_principal",
        lambda _req: session_token_principal("bound-only"),
    )
    monkeypatch.setattr(
        "src.web.checkpoint_branch_routes.web_principal",
        lambda _req: session_token_principal("bound-only"),
    )
    with TestClient(app, raise_server_exceptions=True) as client:
        with pytest.raises(PermissionError):
            client.post("/api/sessions/m-other/proposals/p1/start")
        with pytest.raises(PermissionError):
            client.post("/api/sessions/m-other/proposals/p1/ignore")
    assert called_proposals == []
