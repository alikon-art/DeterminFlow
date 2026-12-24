"""Unified entry-layer session lookup and session-manager actions."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from src.core.principal import Principal

SESSION_ACTION_UNSUPPORTED = object()


def _assert_session_principal(principal: Principal, session_id: Any) -> None:
    if principal.kind == "session_token" and principal.session_id != session_id:
        raise PermissionError("Session token is not bound to the requested session")


def access_session(
    manager,
    session_id,
    *,
    principal: Principal,
    check_entry: bool,
    hot_only: bool = False,
):
    """The one way the entry layer obtains a session object."""
    _assert_session_principal(principal, session_id)
    if hot_only:
        session = manager.sessions.get(session_id)
    else:
        session = manager.get_session(session_id)
    if session is not None and check_entry:
        from src.agent.checkpoint_branch_access import assert_branch_entry

        assert_branch_entry(session)
    return session


def _session_action(method_name: str) -> Callable[..., Any]:
    async def _wrapper(
        manager,
        session_id: str,
        *args,
        principal: Principal,
        **kwargs,
    ):
        _assert_session_principal(principal, session_id)
        return await getattr(manager, method_name)(session_id, *args, **kwargs)

    action_name = f"session_action_{method_name}"
    _wrapper.__name__ = action_name
    _wrapper.__qualname__ = action_name
    _wrapper.__doc__ = f"Invoke SessionManager.{method_name} after checking the caller principal."
    return _wrapper


session_action_activate_main_session = _session_action("activate_main_session")
session_action_delete_session = _session_action("delete_session")
session_action_kill_session = _session_action("kill_session")
session_action_resume_checkpoint_session = _session_action("resume_checkpoint_session")
session_action_checkpoint_session_status = _session_action("checkpoint_session_status")
session_action_stop_checkpoint_session = _session_action("stop_checkpoint_session")
session_action_send_message_to_session = _session_action("send_message_to_session")
session_action_update_session_model = _session_action("update_session_model")
session_action_list_session_checkpoint_branches = _session_action("list_session_checkpoint_branches")
session_action_session_checkpoint_history = _session_action("session_checkpoint_history")
session_action_fork_main_history = _session_action("fork_main_history")
session_action_fork_session_checkpoint = _session_action("fork_session_checkpoint")
session_action_open_related_session = _session_action("open_related_session")
session_action_switch_session_checkpoint_branch = _session_action("switch_session_checkpoint_branch")
session_action_update_session_meta = _session_action("update_session_meta")


SESSION_ACTION_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "activate_main_session": session_action_activate_main_session,
    "delete_session": session_action_delete_session,
    "kill_session": session_action_kill_session,
    "resume_checkpoint_session": session_action_resume_checkpoint_session,
    "checkpoint_session_status": session_action_checkpoint_session_status,
    "stop_checkpoint_session": session_action_stop_checkpoint_session,
    "send_message_to_session": session_action_send_message_to_session,
    "update_session_model": session_action_update_session_model,
    "list_session_checkpoint_branches": session_action_list_session_checkpoint_branches,
    "session_checkpoint_history": session_action_session_checkpoint_history,
    "fork_main_history": session_action_fork_main_history,
    "fork_session_checkpoint": session_action_fork_session_checkpoint,
    "open_related_session": session_action_open_related_session,
    "switch_session_checkpoint_branch": session_action_switch_session_checkpoint_branch,
    "update_session_meta": session_action_update_session_meta,
}


async def session_action_refresh_session_checkpoint_projection(
    manager,
    session_id: str,
    *,
    principal: Principal,
):
    _assert_session_principal(principal, session_id)
    owner_refresh = getattr(manager, "refresh_session_checkpoint_projection", None)
    if owner_refresh is None:
        return SESSION_ACTION_UNSUPPORTED
    return await owner_refresh(session_id)


@asynccontextmanager
async def session_action_session_runtime(
    manager,
    session_id: str,
    *,
    principal: Principal,
):
    _assert_session_principal(principal, session_id)
    runtime = getattr(manager, "session_runtime", None)
    if callable(runtime):
        async with runtime(session_id) as session:
            yield session
        return
    yield access_session(manager, session_id, principal=principal, check_entry=False)


async def session_action_fork_workflow_message(
    manager,
    session_id: str,
    *args,
    principal: Principal,
    **kwargs,
):
    _assert_session_principal(principal, session_id)
    fork = getattr(manager, "fork_workflow_message", None)
    if fork is None:
        return None
    return await fork(session_id, *args, **kwargs)
