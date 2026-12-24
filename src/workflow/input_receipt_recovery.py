"""Gate existing startup failure policies on an original user-record receipt."""
from __future__ import annotations

from dataclasses import replace

from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.input_receipt import parse_input_receipt
from src.agent.session import AgentSession
from src.agent.session_checkpoint import checkpoint_enabled
from src.agent.session_errors import workflow_agent_failure_error
from src.workflow.definition import _now_iso
from src.workflow.failure_policy import record_attempt


async def reject_unreceived_preparation(manager, task) -> None:
    """Only newly rejected running inputs close an attempt; never execute it."""
    if not checkpoint_enabled(kind="workflow"):
        return
    completed_at = _now_iso()

    async def visit(state):
        if state.status != "running":
            return state, None
        children = {}
        child_error = None
        for key, child in state.child_states.items():
            children[key], rejected = await visit(child)
            child_error = child_error or rejected
        current = replace(state, child_states=children) if children != state.child_states else state
        error = None
        if state.session_id:
            session = manager._session_manager.get_session(state.session_id) or AgentSession.load(state.session_id)
            if session is not None and checkpoint_enabled(session):
                entry = next((item for item in reversed(session.record) if item.get("type") == "user"), {})
                receipt = parse_input_receipt(entry.get("input_receipt"))
                if receipt is not None and receipt["state"] != "received":
                    if ((session.workflow_id, session.task_id, session.node_id)
                            != (task.workflow_id, task.task_id, state.node_id)
                            or manager._should_delegate_task(task)
                            or manager._task_ownership_error(task) is not None
                            or session.invocation_active):
                        raise CheckpointUnavailableError(reason="input_owner_unconfirmed")
                    await session.refresh_input_receipts()
                    error = session.latest_input_not_received_error()
                    if error is None and receipt["state"] == "preparing":
                        raise CheckpointUnavailableError(reason="input_receipt_unconfirmed")
        error = error or child_error
        if error is None:
            return current, None
        failed = replace(current, status="failed", completed_at=completed_at,
                         attempt_count=max(1, current.attempt_count),
                         error=workflow_agent_failure_error(session_status="error", exception=error))
        return record_attempt(failed, status="failed", completed_at=completed_at), error

    # Assign only after all native proofs succeed. An unavailable store cannot
    # partially rewrite the Task or trigger a retry of an unconfirmed input.
    recovered = {}
    for key, state in task.node_states.items():
        recovered[key], _ = await visit(state)
    task.node_states = recovered
