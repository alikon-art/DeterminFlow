"""Freeze native identity when the Agent result callback actually receives it."""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def workflow_state(session):
    manager = getattr(getattr(session, "_checkpoint_manager", None), "_workflow_manager", None)
    if manager is None or not session.workflow_id or not session.task_id:
        return None
    task = manager._load_task(session.workflow_id, session.task_id)
    if task is None:
        return None
    def find(states):
        for state in states.values():
            if state.session_id == session.session_id and state.node_id == session.node_id:
                return state
            nested = find(state.child_states)
            if nested is not None:
                return nested
        return None
    return find(task.node_states)


def workflow_approval_pending(session, *, turn_id=None):
    state = workflow_state(session)
    return bool(state is not None and state.status == "waiting_approval"
                and (turn_id is None or not state.checkpoint_turn_id or state.checkpoint_turn_id == turn_id))


def notify_auto_completion(session, *, exception=None):
    """Report the callback explicitly registered by the invocation's creator."""
    if session._on_auto_complete is None:
        return
    summary = session.get_last_assistant_message() if not session.moderation_recovery else ""
    if session.status == "completed":
        session._on_auto_complete(session.session_id, summary, "success", "")
        return
    from src.agent.session_errors import workflow_agent_failure_error, workflow_agent_failure_info
    failure = session.current_input_not_received_error() or exception
    error = workflow_agent_failure_error(session_status=session.status, exception=failure)
    # Four-argument callbacks remain compatible; only this synchronous delivery
    # can read the metadata, so a later/recovered turn cannot inherit it.
    session._workflow_completion_error = (error, workflow_agent_failure_info(exception=failure, error=error))
    try:
        session._on_auto_complete(session.session_id, summary, "failure", error)
    finally:
        session._workflow_completion_error = None


def checkpoint_result_turn(session_manager, session_id):
    from src.agent.session_checkpoint import checkpoint_enabled
    try:
        session = session_manager.get_session(session_id)
        ref = getattr(session, "session_checkpoint", None) or {}
        turn = ref.get("turn_id")
        if (session is not None and checkpoint_enabled(session) and isinstance(turn, str) and turn
                and ref.get("thread_id") == f"{session_id}:{turn}"):
            return turn
    except Exception:
        logger.debug("Workflow 结果轮次读取失败，保留原生检查点 | session_id=%s", session_id)
    return None
