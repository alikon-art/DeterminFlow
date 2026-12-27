"""One native thread per turn, acknowledged by the existing result recipient."""
from __future__ import annotations

import logging

from src.agent.session_checkpoint import checkpoint_enabled, checkpoint_kind, CheckpointResumeRequired

logger = logging.getLogger(__name__)


def result_saved(session) -> bool:
    ref = getattr(session, "session_checkpoint", None) or {}
    turn = ref.get("turn_id")
    return (isinstance(turn, str) and bool(turn)
            and ref.get("result_saved_turn_id") == turn
            and ref.get("thread_id") == f"{session.session_id}:{turn}")


def native_turn_complete(session, snapshot) -> bool:
    """END alone is insufficient: external-tool waits also currently route to END."""
    if snapshot is None or snapshot.next or not snapshot.values:
        return False
    if (getattr(session, "pending_tool_resolutions", None)
            or getattr(session, "status", "") in {"waiting", "awaiting_tool_resolution", "stopped", "cancelled", "error"}):
        return False
    run = getattr(session, "_checkpoint_run", None)
    if run is not None and (run.pending or run.control_state in {"stopping", "stopped"} or run.reason):
        return False
    from src.agent.checkpoint_native_turns import turn_recipient
    if turn_recipient(session)["kind"] == "workflow":
        from src.workflow.checkpoint_results import workflow_approval_pending
        if workflow_approval_pending(session, turn_id=(session.session_checkpoint or {}).get("turn_id")):
            return False
    if any(getattr(task, "interrupts", ()) or getattr(task, "error", None) for task in snapshot.tasks):
        return False
    from src.core.tool_resolution import pending_tool_resolution_metadata
    messages = snapshot.values.get("messages") or []
    return not any(pending_tool_resolution_metadata(message) is not None for message in messages)


def _same_turn(session, ref, turn) -> bool:
    return (session.session_checkpoint is ref and ref.get("turn_id") == turn
            and ref.get("thread_id") == f"{session.session_id}:{turn}")


async def cleanup_saved_turn(session, *, expected_turn_id=None) -> bool:
    """Best effort native cleanup; failure cannot fail or replay a delivered result."""
    if not checkpoint_enabled(session) or not result_saved(session):
        return False
    ref = session.session_checkpoint
    turn = expected_turn_id or ref["turn_id"]
    if not _same_turn(session, ref, turn):
        logger.debug("清理轮次不匹配，保留原生检查点 | session_id=%s", session.session_id)
        return False
    thread = ref["thread_id"]
    try:
        if not await session._finish_taken_follow_ups() or not await session._finish_taken_merged():
            return False
        from src.agent.checkpoint_storage import require_checkpoint_available
        saver = await require_checkpoint_available()
        if not _same_turn(session, ref, turn) or not result_saved(session):
            logger.debug("清理轮次已变化，保留原生检查点 | session_id=%s", session.session_id)
            return False
        if saver is not None:
            await saver.adelete_thread(thread)
        return True
    except Exception:
        logger.debug("原生检查点清理未完成，保留原生检查点 | session_id=%s", session.session_id)
        session._logger.warning("已接收轮次的原生检查点清理失败 | session_id=%s", session.session_id)
        return False


async def acknowledge_turn_result(session, *, strict=True, expected_turn_id=None) -> bool:
    """Call only after this kind's real recipient has durably saved its result.

    For standalone/plugin the strict JSON write here *is* that receipt. For
    Workflow/Cron the caller has already saved Task/jobs before reaching here.
    A precise turn marker and final JSON are persisted together before deletion.
    """
    if not checkpoint_enabled(session) or not session.session_checkpoint:
        return False
    ref = session.session_checkpoint
    turn = expected_turn_id or ref.get("turn_id")
    if not _same_turn(session, ref, turn):
        return False
    if result_saved(session):
        return await cleanup_saved_turn(session, expected_turn_id=turn)
    try:
        if not await session._finish_taken_follow_ups() or not await session._finish_taken_merged():
            return False
        snapshot = await session.refresh_checkpoint_projection(persist=False, allow_active=True)
        if not _same_turn(session, ref, turn) or not native_turn_complete(session, snapshot):
            return False
        ref["result_saved_turn_id"] = turn
        try:
            await session.async_save(force=True, strict=True)
        except BaseException:
            ref.pop("result_saved_turn_id", None)
            raise
        if not _same_turn(session, ref, turn):
            return False
        await cleanup_saved_turn(session, expected_turn_id=turn)
        if hasattr(session, "notify_inbox_ready"):
            session.notify_inbox_ready()
        return True
    except Exception:
        if strict:
            raise
        session._logger.warning("结果已持久化，Session 接收确认待下次清理 | session_id=%s", session.session_id)
        return False


async def before_new_turn(session) -> None:
    ref = getattr(session, "session_checkpoint", None)
    if not ref or not ref.get("thread_id") or ref.get("abandoned"):
        return
    from src.workflow.checkpoint_results import workflow_approval_pending
    if workflow_approval_pending(session):
        raise CheckpointResumeRequired("会话仍在等待工作流审批")
    if result_saved(session):
        await cleanup_saved_turn(session)
        return
    if not checkpoint_enabled(session):
        raise CheckpointResumeRequired("关闭检查点前的轮次尚未确认完成，请先重新开启并恢复")
    snapshot = await session._checkpoint_snapshot()
    if snapshot is not None and native_turn_complete(session, snapshot):
        from src.agent.checkpoint_native_turns import turn_recipient, preserve_completed_turn
        if turn_recipient(session)["kind"] == "session":
            await acknowledge_turn_result(session)
            return
        await preserve_completed_turn(session, snapshot)
        return
    raise CheckpointResumeRequired("会话有未完成或未确认的原生检查点，请先显式恢复")


async def acknowledge_workflow_results(manager, task_data) -> None:
    """Use the exact successfully saved Task snapshot, including nested results."""
    def finished(states):
        for state in states.values():
            if (state.get("status") in {"completed", "failed", "skipped"}
                    or state.get("status") == "running" and state.get("rejection_count", 0) > 0) and state.get("session_id"):
                yield state
            yield from finished(state.get("child_states") or {})
    for state in finished(task_data.get("node_states") or {}):
        turn = state.get("checkpoint_turn_id")
        session_id = state["session_id"]
        if not isinstance(turn, str) or not turn:
            logger.debug("Workflow 结果无精确轮次，保留原生检查点 | session_id=%s", session_id)
            continue
        try:
            session = manager.get_session(session_id) if manager is not None else None
            ref = getattr(session, "session_checkpoint", None) or {}
            if (session is None or session.workflow_id != task_data.get("workflow_id")
                    or session.task_id != task_data.get("task_id") or session.node_id != state.get("node_id")):
                logger.debug("Workflow 结果轮次不匹配，保留原生检查点 | session_id=%s", session_id)
                continue
            from src.agent.checkpoint_native_turns import read_native_turn, snapshot_recipient, workflow_matches, native_graph_complete
            snapshot = await read_native_turn(session, turn, kind="workflow")
            recipient = snapshot_recipient(snapshot) if snapshot is not None else {}
            if recipient and not workflow_matches(recipient, workflow_id=task_data.get("workflow_id"),
                    task_id=task_data.get("task_id"), node_id=state.get("node_id")):
                logger.debug("Workflow 接收方不匹配，保留原生检查点 | session_id=%s", session_id)
                continue
            if state["status"] == "running" and (not recipient or state["rejection_count"] <= recipient.get("rejection_count", 0)):
                continue
            if ref.get("turn_id") != turn:
                if recipient and native_graph_complete(snapshot):
                    from src.agent.checkpoint_storage import require_checkpoint_available
                    saver = await require_checkpoint_available()
                    await saver.adelete_thread(f"{session_id}:{turn}")
                else:
                    logger.debug("Workflow 历史轮次未确认，保留原生检查点 | session_id=%s", session_id)
                continue
            if not await acknowledge_turn_result(session, expected_turn_id=turn):
                logger.debug("Workflow 结果未完整确认，保留原生检查点 | session_id=%s", session_id)
        except Exception:
            # Receipt cleanup is auxiliary to the already persisted Task.
            logger.debug("Workflow 结果确认读取或保存失败，保留原生检查点 | session_id=%s", session_id)
