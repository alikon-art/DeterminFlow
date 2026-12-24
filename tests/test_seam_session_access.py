"""Contract tests for entry-layer session access."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path

from tests.seam_scan import (
    ACCESS_SESSION_WITHOUT_PRINCIPAL,
    SESSION_SEAM_GUIDANCE,
    compare_allowlist,
    scan_source,
    scan_src_tree,
    select_session_findings,
)
from tests.seam_session_access_allowlist import FROZEN, RECOGNIZED, SESSION_METHODS

ROOT = Path(__file__).resolve().parents[1]


def _counts(source: str, path: str) -> dict[tuple[str, str], int]:
    return {
        (qualname, symbol): count
        for _path, qualname, symbol, count in scan_source(source, path)
    }


def _method_function(value: object):
    if isinstance(value, (classmethod, staticmethod)):
        value = value.__func__
    if isinstance(value, property):
        value = value.fget
    if value is None or not (inspect.isfunction(value) or inspect.ismethod(value)):
        return None
    try:
        return inspect.unwrap(value)
    except ValueError:
        return value


def public_session_id_methods(cls: type) -> set[str]:
    """Public methods whose first parameter after the receiver is ``session_id``.

    ``get_session`` is omitted. Rule 2 already counts the ``.get_session``
    attribute, so the method list must not describe that access again.
    """
    names: set[str] = set()
    for klass in inspect.getmro(cls):
        if klass is object:
            continue
        for name, value in vars(klass).items():
            if name.startswith("_") or name == "get_session":
                continue
            if _method_function(value) is not None:
                names.add(name)
    found: set[str] = set()
    for name in names:
        func = _method_function(inspect.getattr_static(cls, name))
        if func is None:
            continue
        try:
            signature = inspect.signature(func)
        except (TypeError, ValueError):
            continue
        parameters = list(signature.parameters.values())
        if len(parameters) >= 2 and parameters[1].name == "session_id":
            found.add(name)
    return found


def session_method_declaration_errors(cls: type, declared: Mapping[str, str]) -> list[str]:
    """Name every session_id method the declaration does not match."""
    found = public_session_id_methods(cls)
    declared_names = set(declared)
    errors: list[str] = []
    missing = sorted(found - declared_names)
    stale = sorted(declared_names - found)
    if missing:
        errors.append(
            "undeclared session_id methods (add them to SESSION_METHODS as "
            f"entry_forbidden or frozen): {', '.join(missing)}"
        )
    if stale:
        errors.append(
            "SESSION_METHODS names that are not session_id methods: " + ", ".join(stale)
        )
    bad = sorted(
        name for name, status in declared.items()
        if status not in {"entry_forbidden", "frozen"}
    )
    if bad:
        errors.append(
            "SESSION_METHODS values must be entry_forbidden or frozen: " + ", ".join(bad)
        )
    return errors


def test_session_access_sources_match_allowlist() -> None:
    actual = select_session_findings(scan_src_tree(ROOT))
    errors = compare_allowlist(
        actual, FROZEN, RECOGNIZED, seam_guidance=SESSION_SEAM_GUIDANCE,
    )
    assert not errors, "\n".join(errors)


def test_referenced_methods_are_frozen_and_unreferenced_methods_are_forbidden() -> None:
    actual = select_session_findings(scan_src_tree(ROOT))
    recognized = set(RECOGNIZED)
    # RECOGNIZED entries are receivers that are not SessionManager. They do not
    # make a method frozen, and an entry_forbidden method may be listed there.
    referenced = {
        symbol
        for path, qualname, symbol, _count in actual
        if symbol in SESSION_METHODS and (path, qualname, symbol) not in recognized
    }
    errors: list[str] = []
    for name, status in SESSION_METHODS.items():
        if status == "frozen" and name not in referenced:
            errors.append(f"{name} is frozen but has no reference outside RECOGNIZED")
        elif status == "entry_forbidden" and name in referenced:
            errors.append(f"{name} is entry_forbidden but is referenced outside RECOGNIZED")
        elif status not in {"frozen", "entry_forbidden"}:
            errors.append(f"{name} has status {status}")
    for path, qualname, symbol in FROZEN:
        if SESSION_METHODS.get(symbol) == "entry_forbidden":
            errors.append(
                f"FROZEN lists {path} {qualname} {symbol}, which is entry_forbidden"
            )
    assert not errors, "\n".join(errors)


def test_repeated_get_session_counts_inside_one_function() -> None:
    source = """
class TerminalManager:
    def resolve_root(self):
        manager.get_session("a")
        manager.get_session("b")
"""
    assert _counts(source, "src/web/handlers.py") == {
        ("TerminalManager.resolve_root", ".get_session"): 2,
    }


def test_session_attributes_manager_methods_and_agent_session_load() -> None:
    source = """
def place():
    manager.sessions.get("a")
    manager._session_catalog
    AgentSession.load("a")
    manager.kill_session("a")
"""
    assert _counts(source, "src/web/handlers.py") == {
        ("place", ".sessions"): 1,
        ("place", "._session_catalog"): 1,
        ("place", "AgentSession.load"): 1,
        ("place", "kill_session"): 1,
    }


def test_loaded_manager_methods_count_before_they_are_called() -> None:
    chosen = """
async def place(stop, session_id):
    method = manager.stop_checkpoint_session if stop else manager.checkpoint_session_status
    await method(session_id)
"""
    assigned = """
def place(sid):
    fn = manager.stop_session
    fn(sid)
"""
    assert _counts(chosen, "src/web/handlers.py") == {
        ("place", "stop_checkpoint_session"): 1,
        ("place", "checkpoint_session_status"): 1,
    }
    assert _counts(assigned, "src/web/handlers.py") == {
        ("place", "stop_session"): 1,
    }


def test_attribute_names_do_not_match_longer_names() -> None:
    source = """
def place():
    bus.get_session_revision("s")
    sm.get_session_summaries()
    report.sessions_seen += 1
"""
    assert _counts(source, "src/web/handlers.py") == {}


def test_session_scope_follows_web_explicit_files_and_apirouter() -> None:
    body = "def place():\n    manager.get_session('s')\n"
    outside = (
        "src/agent/session.py",
        "src/webhook/routes.py",
        "src/custom/routes.py",
    )
    inside = (
        "src/web/handlers.py",
        "src/terminal/manager.py",
        "src/cli_agent/bridge_routes.py",
        "src/storage_retention/service.py",
    )
    for path in outside:
        assert _counts(body, path) == {}, path
    for path in inside:
        assert _counts(body, path) == {("place", ".get_session"): 1}, path
    routed = "from fastapi import APIRouter\nrouter = APIRouter()\n" + body
    attributed = "import fastapi\nrouter = fastapi.APIRouter()\n" + body
    assert _counts(routed, "src/custom/routes.py") == {("place", ".get_session"): 1}
    assert _counts(attributed, "src/roundtable/routes.py") == {("place", ".get_session"): 1}


def test_new_session_id_method_must_be_declared() -> None:
    class Base:
        def inherited(self, session_id: str) -> None:
            return None

        def get_session(self, session_id: str) -> None:
            return None

        def _private(self, session_id: str) -> None:
            return None

    class Manager(Base):
        def declared(self, session_id: str, extra: int = 0) -> None:
            return None

        def ignored(self, name: str, session_id: str) -> None:
            return None

        def added(self, session_id: str) -> None:
            return None

    partial = {"inherited": "frozen", "declared": "entry_forbidden"}
    errors = session_method_declaration_errors(Manager, partial)
    assert len(errors) == 1
    assert "added" in errors[0]
    assert "get_session" not in errors[0]
    assert "_private" not in errors[0]
    assert "ignored" not in errors[0]
    complete = {**partial, "added": "entry_forbidden"}
    assert session_method_declaration_errors(Manager, complete) == []


def test_session_manager_methods_match_declaration() -> None:
    from src.agent.session_manager import SessionManager

    errors = session_method_declaration_errors(SessionManager, SESSION_METHODS)
    assert not errors, "\n".join(errors)


def test_access_session_call_with_principal_keyword_is_allowed() -> None:
    source = """
def place(manager, sid, principal):
    return access_session(manager, sid, principal=principal, check_entry=False)
"""
    assert _counts(source, "src/web/handlers.py") == {}


def test_access_session_call_without_principal_keyword_is_rejected_and_unallowable() -> None:
    source = """
def place(manager, sid):
    return access_session(manager, sid, check_entry=False)
"""
    findings = select_session_findings(scan_source(source, "src/web/handlers.py"))
    assert findings == [("src/web/handlers.py", "place", ACCESS_SESSION_WITHOUT_PRINCIPAL, 1)]
    key = ("src/web/handlers.py", "place", ACCESS_SESSION_WITHOUT_PRINCIPAL)
    assert compare_allowlist(findings, {}, {}, seam_guidance=SESSION_SEAM_GUIDANCE)
    assert compare_allowlist(findings, {key: 1}, {}, seam_guidance=SESSION_SEAM_GUIDANCE)
    assert compare_allowlist(findings, {}, {key: 1}, seam_guidance=SESSION_SEAM_GUIDANCE)


def test_session_access_frozen_allowlist_is_empty() -> None:
    assert FROZEN == {}


def test_getattr_and_hasattr_of_managed_names_count_like_attributes() -> None:
    source = """
import builtins
from builtins import getattr as builtin_getattr

def place(manager):
    getattr(manager, "get_session", None)
    hasattr(manager, "sessions")
    builtins.getattr(manager, "_session_catalog", None)
    builtin_getattr(manager, "refresh_session_checkpoint_projection", None)
    builtins.hasattr(manager, "session_runtime")
    getattr(manager, "fork_workflow_message", None)
"""
    assert _counts(source, "src/web/handlers.py") == {
        ("place", ".get_session"): 1,
        ("place", ".sessions"): 1,
        ("place", "._session_catalog"): 1,
        ("place", "refresh_session_checkpoint_projection"): 1,
        ("place", "session_runtime"): 1,
        ("place", "fork_workflow_message"): 1,
    }


def test_getattr_and_hasattr_ignore_unmanaged_names_and_non_entry_modules() -> None:
    source = """
def place(manager, dynamic_name):
    getattr(manager, "follow_up_snapshot", None)
    hasattr(manager, "wait_for_history_write")
    getattr(manager, dynamic_name, None)
"""
    assert _counts(source, "src/web/handlers.py") == {}
    outside = """
def place(manager):
    getattr(manager, "refresh_session_checkpoint_projection", None)
    hasattr(manager, "sessions")
"""
    assert _counts(outside, "src/agent/session_access.py") == {}


def test_session_action_calls_require_principal_keyword() -> None:
    allowed = """
async def place(manager, sid, principal):
    await session_action_kill_session(manager, sid, principal=principal)
    await session_access.session_action_delete_session(manager, sid, principal=principal)
"""
    assert _counts(allowed, "src/web/handlers.py") == {}

    missing = """
async def place(manager, sid):
    await session_action_kill_session(manager, sid)
    await session_access.session_action_delete_session(manager, sid)
"""
    findings = select_session_findings(scan_source(missing, "src/web/handlers.py"))
    assert findings == [("src/web/handlers.py", "place", ACCESS_SESSION_WITHOUT_PRINCIPAL, 2)]
    key = ("src/web/handlers.py", "place", ACCESS_SESSION_WITHOUT_PRINCIPAL)
    assert compare_allowlist(findings, {}, {}, seam_guidance=SESSION_SEAM_GUIDANCE)
    assert compare_allowlist(findings, {key: 2}, {}, seam_guidance=SESSION_SEAM_GUIDANCE)
    assert compare_allowlist(findings, {}, {key: 2}, seam_guidance=SESSION_SEAM_GUIDANCE)
