"""Unit tests for Principal, web_principal, and access_session."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from src.agent import checkpoint_branch_access
from src.agent.session_access import access_session
from src.core.principal import OPERATOR, Principal, session_token_principal
from src.web.principals import web_principal


class _GetSessionStub:
    def __init__(self, sessions: dict[str, object] | None = None, *, error: Exception | None = None):
        self._sessions = dict(sessions or {})
        self._error = error
        self.calls: list[str] = []

    def get_session(self, session_id: str):
        self.calls.append(session_id)
        if self._error is not None:
            raise self._error
        return self._sessions.get(session_id)


class _HotOnlyStub:
    def __init__(self, sessions: dict[str, object]):
        self.sessions = dict(sessions)

    def get_session(self, session_id: str):
        raise AssertionError(f"unexpected cold load for {session_id}")


class _TrackingHotDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.get_calls: list[str] = []

    def get(self, key, default=None):
        self.get_calls.append(key)
        return super().get(key, default)


def test_operator_returns_session_none_and_propagates_errors() -> None:
    sentinel = object()
    manager = _GetSessionStub({"s1": sentinel})

    assert access_session(manager, "s1", principal=OPERATOR, check_entry=False) is sentinel
    assert access_session(manager, "missing", principal=OPERATOR, check_entry=False) is None
    assert manager.calls == ["s1", "missing"]

    boom = RuntimeError("storage unavailable")
    failing = _GetSessionStub(error=boom)
    with pytest.raises(RuntimeError) as exc_info:
        access_session(failing, "s1", principal=OPERATOR, check_entry=False)
    assert exc_info.value is boom


def test_check_entry_true_calls_assert_branch_entry_and_propagates(monkeypatch) -> None:
    sentinel = object()
    calls: list[object] = []

    def record(session):
        calls.append(session)

    monkeypatch.setattr(checkpoint_branch_access, "assert_branch_entry", record)
    manager = _GetSessionStub({"s1": sentinel})

    assert access_session(manager, "s1", principal=OPERATOR, check_entry=True) is sentinel
    assert calls == [sentinel]

    calls.clear()
    assert access_session(manager, "missing", principal=OPERATOR, check_entry=True) is None
    assert calls == []

    denied = PermissionError("branch entry denied")

    def reject(session):
        raise denied

    monkeypatch.setattr(checkpoint_branch_access, "assert_branch_entry", reject)
    with pytest.raises(PermissionError) as exc_info:
        access_session(manager, "s1", principal=OPERATOR, check_entry=True)
    assert exc_info.value is denied


def test_check_entry_false_does_not_call_assert_branch_entry(monkeypatch) -> None:
    sentinel = object()
    called = False

    def fail_if_called(session):
        nonlocal called
        called = True
        raise AssertionError("assert_branch_entry should not be called")

    monkeypatch.setattr(checkpoint_branch_access, "assert_branch_entry", fail_if_called)
    manager = _GetSessionStub({"s1": sentinel})

    assert access_session(manager, "s1", principal=OPERATOR, check_entry=False) is sentinel
    assert called is False


def test_hot_only_reads_sessions_without_cold_load() -> None:
    sentinel = object()
    manager = _HotOnlyStub({"hot-1": sentinel})

    assert access_session(manager, "hot-1", principal=OPERATOR, check_entry=False, hot_only=True) is sentinel
    assert access_session(manager, "cold-1", principal=OPERATOR, check_entry=False, hot_only=True) is None


def test_session_token_allows_bound_session_and_rejects_other_before_lookup() -> None:
    sentinel = object()
    token = session_token_principal("bound-1")

    manager = _GetSessionStub({"bound-1": sentinel})
    assert access_session(manager, "bound-1", principal=token, check_entry=False) is sentinel
    assert manager.calls == ["bound-1"]

    hot_manager = _HotOnlyStub({"bound-1": sentinel})
    assert access_session(hot_manager, "bound-1", principal=token, check_entry=False, hot_only=True) is sentinel

    cold_guard = _GetSessionStub({"other": sentinel})
    cold_guard.sessions = _TrackingHotDict({"other": sentinel})
    with pytest.raises(PermissionError):
        access_session(cold_guard, "other", principal=token, check_entry=False)
    with pytest.raises(PermissionError):
        access_session(cold_guard, "other", principal=token, check_entry=False, hot_only=True)
    assert cold_guard.calls == []
    assert cold_guard.sessions.get_calls == []


def test_principal_is_frozen_and_web_principal_ignores_connection_attributes() -> None:
    assert OPERATOR.kind == "operator"
    assert web_principal(object()) is OPERATOR

    principal = Principal(kind="plugin", owner="demo")
    with pytest.raises(FrozenInstanceError):
        principal.owner = "other"  # type: ignore[misc]


def test_principal_is_required_keyword_argument() -> None:
    manager = _GetSessionStub({"s1": object()})
    with pytest.raises(TypeError):
        access_session(manager, "s1", check_entry=False)  # type: ignore[call-arg]
