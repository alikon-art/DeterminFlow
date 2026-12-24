"""Native Session crash continuation using existing Task recovery routing."""
from __future__ import annotations

import asyncio
from dataclasses import replace

from src.agent.session_checkpoint import checkpoint_enabled

RESUME_REQUIRED = "checkpoint_resume_required: 原会话存在原生检查点，请显式恢复"
# failed is already durable while its runner still releases sessions.
# Bound the wait so stop, delete, and retry can take this same lock.
FAILED_RUNNER_DRAIN_TIMEOUT_SECONDS = 5


async def pending_checkpoint_failure(session) -> str | None:
    """Block ordinary retry unless a native snapshot proves the graph finished.

    Native END must also have no tool-resolution, interrupt, approval, or stop
    pending. Missing native state and an unreadable store cannot prove this;
    both stay on the original Session until the owner can inspect it.
    """
    ref = getattr(session, "session_checkpoint", None)
    if (session is None or not checkpoint_enabled(session)
            or not ref or ref.get("abandoned")):
        return None
    from src.agent.checkpoint_turns import result_saved
    if result_saved(session):
        return None
    try:
        snapshot = await session._checkpoint_snapshot()
    except Exception as exc:
        if getattr(exc, "code", None) != "checkpoint_unavailable":
            raise
        return RESUME_REQUIRED
    from src.agent.checkpoint_turns import native_turn_complete
    if native_turn_complete(session, snapshot):
        return None
    return RESUME_REQUIRED


def state_owns_checkpoint(state) -> bool:
    """Whether this state itself holds a live checkpoint reference.

    Startup recovery applies this only to a state that is still running.
    The lookup does not walk ``child_states``. A completed child keeps its
    reference, and that reference cannot park a sibling approval.
    """
    session_id = getattr(state, "session_id", "") or ""
    if not session_id:
        return False
    return checkpointed_session(session_id) is not None


def running_agent_owns_checkpoint(node, state) -> bool:
    """Whether startup recovery must wait on this Agent's own checkpoint.

    ``checkpoint_state`` stays false once the native graph has finished, so a
    completed writer sibling still cannot block approval recovery, and an
    ordinary manual retry of a completed validation failure can open a new
    Session. A running Agent that itself already holds a checkpoint reference
    is separate: startup recovery must not auto-retry or auto-skip it. Nested
    recovery uses ``state_owns_checkpoint`` for the same own-reference rule.
    """
    if node is None or node.node_type != "agent":
        return False
    return state_owns_checkpoint(state)


def checkpointed_session(session_id: str):
    """Load the Session named by a live checkpoint reference.

    A reference only identifies the original Session. It does not mean the
    native graph still has pending tasks. Guards that block ordinary retry
    must read ``checkpoint_state``; explicit continuation of a finished graph
    still needs this Session so existing callbacks can deliver its result.
    """
    if not checkpoint_enabled(kind="workflow") or not session_id:
        return None
    from src.agent.session import AgentSession
    from src.agent.checkpoint_turns import result_saved
    session = AgentSession.load(session_id)
    return session if (session is not None and checkpoint_enabled(session) and session.session_checkpoint
                       and session.session_checkpoint.get("abandoned") is not True
                       and not result_saved(session)) else None


def restore_checkpoint_completion(session) -> None:
    """Rebind only Core's in-memory completion signal, never execute a tool."""
    from langchain_core.messages import AIMessage, ToolMessage
    callback = session._on_node_complete
    if callback is None:
        return
    messages = session.lc_messages[(session.session_checkpoint or {}).get("message_offset", 0):]
    completed = {message.tool_call_id for message in messages
                 if isinstance(message, ToolMessage) and message.status == "success"}
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call["id"] in completed and call["name"] in {"complete_task", "complete_node_task"}:
                args = call.get("args") or {}
                callback(session.session_id, args.get("summary", ""),
                         args.get("status", "success"), args.get("error") or "")


async def checkpoint_state(state) -> bool:
    """True when this subtree still has unfinished or unproven native work.

    Only the shared full completion predicate can prove the graph finished.
    END with external-tool resolution still pending stays on the original
    Session. Missing native state and unreadable stores also stay blocked.
    Startup recovery of a running Agent that owns a reference is decided by
    the separate own-reference guard.
    """
    session = checkpointed_session(state.session_id)
    if session is not None and await pending_checkpoint_failure(session):
        return True
    for child in state.child_states.values():
        if await checkpoint_state(child):
            return True
    return False


class WorkflowCheckpointRecoveryMixin:
    async def resume_checkpoint_session(
        self, workflow_id: str, task_id: str, node_id: str, session_id: str,
    ) -> dict:
        from .definition import _now_iso

        if not self.is_workflow_owner_enabled(workflow_id):
            return self._workflow_read_only_result(workflow_id)
        task = self._load_task(workflow_id, task_id)
        if task is None:
            return {"success": False, "error": "task_not_found"}
        if self._should_delegate_task(task):
            routed = await self._route_async_task_operation(
                "resume_checkpoint_session", task, workflow_id=workflow_id,
                task_id=task_id, node_id=node_id, session_id=session_id,
            )
            return routed
        ownership_error = self._task_ownership_error(task)
        if ownership_error is not None:
            return ownership_error
        async with self._task_control_lock(task_id):
            task = self._load_task(workflow_id, task_id)
            if task is None:
                return {"success": False, "error": "task_not_found"}
            running = self._running_tasks.get(task_id)
            if running is not None and not running.done():
                if task.status != "failed":
                    return {"success": False, "error": "task_running"}
                await asyncio.wait(
                    {running},
                    timeout=FAILED_RUNNER_DRAIN_TIMEOUT_SECONDS,
                )
                if not running.done():
                    return {"success": False, "error": "task_running"}
                task = self._load_task(workflow_id, task_id)
                if task is None:
                    return {"success": False, "error": "task_not_found"}
                ownership_error = self._task_ownership_error(task)
                if ownership_error is not None:
                    return ownership_error
            if task.status not in {"failed", "running", "retry_waiting"}:
                return {"success": False, "error": "checkpoint_not_resumable"}

            def contains(states):
                return any(
                    (state.node_id == node_id and state.session_id == session_id)
                    or contains(state.child_states)
                    for state in states.values()
                )

            # Receipt reads have the same Task/node/Session authority as native
            # continuation. A missing first input must not create a new run.
            if not contains(task.node_states):
                return {"success": False, "error": "checkpoint_not_resumable"}
            from src.agent.session import AgentSession
            candidate = self._session_manager.get_session(session_id) or AgentSession.load(session_id)
            if candidate is None or (candidate.workflow_id, candidate.task_id, candidate.node_id) != (workflow_id, task_id, node_id):
                return {"success": False, "error": "checkpoint_not_resumable"}
            if candidate.invocation_active:
                return {"success": False, "error": "task_running"}
            await candidate.refresh_input_receipts()
            rejected = candidate.latest_input_not_received_error()
            if rejected is not None:
                return {"success": False, "error": rejected.code, "code": rejected.code,
                        "message": str(rejected), "message_id": rejected.message_id,
                        "input_receipts": candidate.input_receipt_info()}

            def restore(states):
                for key, state in states.items():
                    if state.session_id == session_id:
                        session = checkpointed_session(session_id)
                        if session is None or session.node_id != node_id:
                            return False
                        snapshot = session
                        states[key] = self._prepare_recovery_reissue(
                            self._interrupted_state(state, completed_at=_now_iso(), error_message=RESUME_REQUIRED),
                            preserve_result=True,
                        )
                        return snapshot
                    restored = restore(state.child_states)
                    if restored:
                        states[key] = self._prepare_recovery_reissue(state, preserve_result=True)
                        return restored
                return False

            session = restore(task.node_states)
            if not session:
                return {"success": False, "error": "checkpoint_not_resumable"}
            # A read checks backend availability, including failed graph tasks;
            # it never executes or charges an already completed model/tool.
            snapshot = await session.refresh_checkpoint_projection()
            if snapshot is None:
                return {"success": False, "error": "checkpoint_not_resumable"}
            # Empty next means the native graph is already durable. run_task
            # re-enters the original Session; create_sub_session continues the
            # graph only while next is non-empty, and otherwise delivers the
            # persisted result through the existing completion callbacks.
            from src.agent.checkpoint_turns import native_turn_complete
            if not snapshot.next and not native_turn_complete(session, snapshot):
                return {"success": False, "error": "checkpoint_resume_required",
                        "message": "原会话仍在等待工具结果或审批", "session_id": session_id}
            recovery_info = session.checkpoint_recovery_info(snapshot)
            self._cancel_retry_timer(task_id)
            self._prepare_task_for_resume(task)
            self._save_task(task)
            result = await self.run_task(workflow_id, task_id)
            return {**result, "session_id": session_id, "node_id": node_id,
                    "checkpoint_recovery": recovery_info}
