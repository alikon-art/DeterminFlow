"""Read individual native turns without replacing the current Session projection."""
from __future__ import annotations

from copy import deepcopy

from src.agent.session_checkpoint import CheckpointNotResumable, checkpoint_kind, checkpoint_enabled

RECIPIENTS = frozenset({"session", "workflow", "cron"})
_SELECTORS = ("workflow_id", "task_id", "node_id", "attempt_count", "rejection_count", "output_repair_count", "job_id")


def requested_recipient(session, value=None):
    if value is None and all(getattr(session, key, "") for key in ("workflow_id", "task_id", "node_id")):
        from src.agent.checkpoint_branches import branch_error
        raise branch_error("工作流原会话的手工输入必须通过历史分叉入口", code="workflow_history_fork_required")
    result = deepcopy(value) if isinstance(value, dict) else {"kind": "session"}
    if result.get("kind") not in RECIPIENTS:
        raise ValueError("未知的轮次结果接收方")
    if result["kind"] == "workflow":
        for key in ("workflow_id", "task_id", "node_id"):
            expected = getattr(session, key, "") or ""
            if key in result and result[key] != expected:
                raise CheckpointNotResumable("轮次接收方与所属工作流不匹配")
            result[key] = expected
    return result


def turn_recipient(session, ref=None):
    ref = ref if ref is not None else getattr(session, "session_checkpoint", None) or {}
    value = ref.get("recipient")
    if isinstance(value, dict) and value.get("kind") in RECIPIENTS:
        return value
    # Compatibility is limited to the still-current legacy reference.
    kind = checkpoint_kind(session)
    return {"kind": kind if kind in {"workflow", "cron"} else "session",
            **({key: getattr(session, key, "") for key in ("workflow_id", "task_id", "node_id")}
               if kind == "workflow" else {})}


def native_metadata(session, ref):
    recipient = turn_recipient(session, ref)
    return {"checkpoint_session_id": session.session_id, "checkpoint_recipient": recipient["kind"],
            **{f"checkpoint_{key}": recipient[key] for key in _SELECTORS if key in recipient}}


def native_graph_complete(snapshot):
    if snapshot is None or snapshot.next or not snapshot.values:
        return False
    if any(getattr(task, "interrupts", ()) or getattr(task, "error", None) for task in snapshot.tasks):
        return False
    from src.core.tool_resolution import pending_tool_resolution_metadata
    return not any(pending_tool_resolution_metadata(message) is not None
                   for message in snapshot.values.get("messages") or [])


async def read_native_turn(session, turn_id, *, kind=None):
    if not checkpoint_enabled(session, kind=kind) or not isinstance(turn_id, str) or not turn_id or ":" in turn_id:
        return None
    from src.agent.checkpoint_storage import require_checkpoint_available
    from src.core.graph_builder import build_graph
    saver = await require_checkpoint_available()
    graph = build_graph(llm=None, tools=[], checkpointed=True).compile(checkpointer=saver)
    snapshot = await graph.aget_state({"configurable": {"thread_id": f"{session.session_id}:{turn_id}"}})
    metadata = snapshot.values.get("metadata") or {}
    if snapshot.values.get("session_id") != session.session_id or metadata.get("checkpoint_turn_id") != turn_id:
        return None
    return snapshot


async def preserve_completed_turn(session, snapshot):
    """Enrich a current legacy END before its only JSON reference is replaced."""
    ref = session.session_checkpoint
    recipient = deepcopy(turn_recipient(session))
    if recipient["kind"] == "cron":
        source = ref.get("cron_source")
        if isinstance(source, dict):
            source.setdefault("turn_id", ref["turn_id"])
    if snapshot_recipient(snapshot):
        return
    if recipient["kind"] == "workflow":
        from src.workflow.checkpoint_results import workflow_state
        state = workflow_state(session)
        if state is not None:
            recipient.update(attempt_count=state.attempt_count, rejection_count=state.rejection_count)
    ref["recipient"] = recipient
    from src.agent.checkpoint_storage import require_checkpoint_available
    from src.core.graph_builder import build_graph
    saver = await require_checkpoint_available()
    graph = build_graph(llm=None, tools=[], checkpointed=True).compile(checkpointer=saver)
    metadata = {**(snapshot.values.get("metadata") or {}), **native_metadata(session, ref),
                "turn_recipient": recipient, "record_offset": ref["record_offset"],
                "message_offset": ref["message_offset"]}
    await graph.aupdate_state(session._checkpoint_config(), {"metadata": metadata})


def snapshot_recipient(snapshot):
    return (snapshot.values.get("metadata") or {}).get("turn_recipient") or {}


def workflow_recipient(ctx):
    return {"kind": "workflow", "workflow_id": ctx.workflow_id, "task_id": ctx.task_id,
            "node_id": ctx.node_def.id, "attempt_count": ctx.node_state.attempt_count,
            "rejection_count": ctx.node_state.rejection_count,
            **({"output_repair_count": ctx.node_state.output_repair_count}
               if ctx.node_state.output_repair_count else {})}


def workflow_matches(recipient, *, workflow_id, task_id, node_id):
    return recipient.get("kind") == "workflow" and all(
        recipient.get(key) == value for key, value in
        (("workflow_id", workflow_id), ("task_id", task_id), ("node_id", node_id)))


async def find_workflow_turn(session, state, *, workflow_id, task_id, node_id):
    """Prefer the Task's exact turn; only an unambiguous native fallback is valid."""
    if not checkpoint_enabled(kind="workflow"):
        return None
    identity = dict(workflow_id=workflow_id, task_id=task_id, node_id=node_id)
    expected = getattr(state, "checkpoint_turn_id", None)
    round_number = getattr(state, "rejection_count", 0)
    repair_number = getattr(state, "output_repair_count", 0)
    if expected:
        snapshot = await read_native_turn(session, expected, kind="workflow")
        if snapshot is not None:
            recipient = snapshot_recipient(snapshot)
            if not recipient and (session.session_checkpoint or {}).get("turn_id") == expected:
                recipient = turn_recipient(session)
            attempt = recipient.get("attempt_count")
            valid_attempt = ("attempt_count" not in recipient or type(attempt) is int
                             and 0 <= attempt <= getattr(state, "attempt_count", 0))
            if (valid_attempt and workflow_matches(recipient, **identity)
                    and recipient.get("output_repair_count", 0) == repair_number) and (
                    state.status in {"completed", "failed", "skipped", "waiting_approval"}
                    or recipient.get("rejection_count", round_number) == round_number):
                return snapshot
        raise CheckpointNotResumable("工作流已绑定的结果轮次缺失或不匹配，不能替换为其他轮次")
    from src.agent.checkpoint_storage import require_checkpoint_available
    saver = await require_checkpoint_available()
    selectors = {"checkpoint_session_id": session.session_id, "checkpoint_recipient": "workflow",
                 **{f"checkpoint_{key}": value for key, value in identity.items()},
                 "checkpoint_rejection_count": round_number,
                 **({"checkpoint_output_repair_count": repair_number} if repair_number else {})}
    # Recovery reissue increments the Task attempt counter while resuming the
    # same native attempt. Search all attempts in this rejection round and
    # require uniqueness instead of treating the increment as native identity.
    threads = set()
    async for saved in saver.alist(None, filter=selectors):
        threads.add(saved.config["configurable"]["thread_id"])
    candidates = []
    for thread in threads:
        prefix = f"{session.session_id}:"
        if not thread.startswith(prefix):
            continue
        snapshot = await read_native_turn(session, thread[len(prefix):], kind="workflow")
        if snapshot is not None:
            recipient = snapshot_recipient(snapshot)
            attempt = recipient.get("attempt_count")
            if (workflow_matches(recipient, **identity) and recipient.get("rejection_count") == round_number
                    and recipient.get("output_repair_count", 0) == repair_number
                    and type(attempt) is int and 0 <= attempt <= getattr(state, "attempt_count", 0)):
                candidates.append(snapshot)
    if len(candidates) > 1:
        raise CheckpointNotResumable("工作流结果轮次不唯一，保留原生检查点")
    if candidates:
        return candidates[0]
    # No native metadata migration or guessing for replaced legacy references.
    ref = session.session_checkpoint or {}
    if not expected and workflow_matches(turn_recipient(session), **identity):
        snapshot = await read_native_turn(session, ref.get("turn_id"), kind="workflow")
        recipient = snapshot_recipient(snapshot) if snapshot is not None else {}
        if ((recipient and not workflow_matches(recipient, **identity))
                or recipient.get("output_repair_count", 0) != repair_number
                or ("rejection_count" in recipient and recipient["rejection_count"] != round_number)
                or ("attempt_count" in recipient and (type(recipient["attempt_count"]) is not int
                    or not 0 <= recipient["attempt_count"] <= getattr(state, "attempt_count", 0)))):
            raise CheckpointNotResumable("工作流当前原生轮次来源与待恢复结果不匹配")
        return snapshot
    return None


def snapshot_output(snapshot):
    from langchain_core.messages import AIMessage
    from src.core.utils import message_content_text
    for message in reversed(snapshot.values.get("messages") or []):
        if isinstance(message, AIMessage):
            return message_content_text(message.content)
    return ""


def completion_calls(snapshot):
    from langchain_core.messages import AIMessage, ToolMessage
    offset = (snapshot.values.get("metadata") or {}).get("message_offset", 0)
    messages = (snapshot.values.get("messages") or [])[offset:]
    succeeded = {message.tool_call_id for message in messages
                 if isinstance(message, ToolMessage) and message.status == "success"}
    return [call.get("args") or {} for message in messages if isinstance(message, AIMessage)
            for call in message.tool_calls if call["id"] in succeeded
            and call["name"] in {"complete_task", "complete_node_task"}]
