"""Native LangGraph persistence and read-only Session history projection.

The checkpoint owns graph state. The existing Session JSON remains a display
projection and holds only a reference plus the pre-invocation history boundary.
"""
from __future__ import annotations

from copy import deepcopy
import json
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.callbacks import AsyncCallbackHandler
from langgraph.graph.message import REMOVE_ALL_MESSAGES, RemoveMessage

import src.config as config
from src.agent.record_projection import merge_record_tail, record_entry_key
from src.core.turn_inputs import is_steer_message, is_turn_start_message, steer_message_fields
from src.core.utils import message_content_reasoning, message_content_text
from src.agent.input_receipt import parse_input_receipt


class CheckpointResumeRequired(RuntimeError):
    code = "checkpoint_resume_required"
    status_code = 409


class CheckpointNotResumable(RuntimeError):
    code = "checkpoint_not_resumable"
    status_code = 409


class CheckpointUsageCallback(AsyncCallbackHandler):
    """Remember the model run; provider metadata is finalized after this event."""
    run_inline = True

    def __init__(self):
        self.run_id = ""

    async def on_llm_end(self, response, *, run_id, **kwargs):
        self.run_id = str(run_id)


CHECKPOINT_KINDS = frozenset({"standalone", "workflow", "cron"})
UNKNOWN_TOOL_SEMANTICS = "可能已派发，但没有持久化结果，无法确认是否产生副作用"
# refresh_checkpoint_projection derives these from the validated native snapshot.
# Any other durable key is source state and cannot be rolled back by adopting a token.
_PROJECTION_DERIVED_FIELDS = frozenset({
    "record",
    "context",
    "status",
    "pending_tool_resolutions",
    "pending_tool_remaining_rounds",
    "token_usage",
    "token_usage_calls",
    "token_usage_cumulative",
    "message_id_high_water",
})
_ABSENT = object()


def _field_value(payload: dict, key: str):
    return payload[key] if key in payload else _ABSENT


def _same_document(left, right) -> bool:
    if left is _ABSENT or right is _ABSENT:
        return left is right
    try:
        return json.dumps(left, sort_keys=True, ensure_ascii=False) == json.dumps(
            right, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return False


def _derived_field_matches(disk: dict, current: dict, before: dict, key: str) -> bool:
    """Allow only the pre-projection value or the value this snapshot just produced."""
    disk_value = _field_value(disk, key)
    if key == "message_id_high_water" and disk_value is _ABSENT:
        from src.agent.session_history import stored_message_high_water
        disk_value = stored_message_high_water(disk)
    if _same_document(disk_value, _field_value(current, key)):
        return True
    return _same_document(disk_value, _field_value(before, key))


def _effective_model_params(params: dict | None) -> dict:
    """Drop unset values the way create_llm does; only these two keep a meaningful None."""
    return {key: value for key, value in (params or {}).items()
            if value is not None or key in {"response_format", "thinking_budget"}}


def parse_checkpoint_kind(value: Any) -> str | None:
    return value if isinstance(value, str) and value in CHECKPOINT_KINDS else None


def checkpoint_kind(session=None) -> str:
    if session is None:
        return "standalone"
    if getattr(session, "runtime_scope", "") == "workflow":
        return "workflow"
    kind = parse_checkpoint_kind(getattr(session, "_checkpoint_kind", None))
    if kind is None:
        kind = parse_checkpoint_kind((getattr(session, "session_checkpoint", None) or {}).get("kind"))
    return "cron" if kind == "cron" else "standalone"


def checkpoint_enabled(session=None, *, kind: str | None = None) -> bool:
    if not getattr(config, "SESSION_CHECKPOINT_ENABLED", False):
        return False
    if session is not None and getattr(session, "runtime_kind", "native") != "native":
        # CLI 委托运行时不持有入模历史，原生检查点与分支不适用。
        return False
    selected = checkpoint_kind(session) if kind is None else kind
    if selected not in CHECKPOINT_KINDS:
        raise ValueError("未知的会话检查点类型")
    return bool(getattr(config, f"SESSION_CHECKPOINT_{selected.upper()}_ENABLED", True))


async def checkpoint_preflight(session=None, *, kind: str | None = None) -> None:
    if checkpoint_enabled(session, kind=kind):
        from src.agent.checkpoint_storage import require_checkpoint_available
        await require_checkpoint_available()


def checkpoint_graph_recursion_limit(configured_limit: int, *, resume_next: tuple[str, ...] | None = None) -> int:
    """Compensate only native tools_complete joins, preserving llm/tools slots.

    LangGraph 1.2.8 grants input=None resumes two more physical steps than
    fresh input at the same recursion_limit. An input checkpoint still spends
    one on __start__. Preserve the existing business slots too; the count
    regressions guard this native boundary on upgrades.
    """
    if configured_limit < 1:
        return configured_limit  # Keep native validation of invalid budgets.
    resuming = resume_next is not None
    phase = set(resume_next) if resuming else {"llm"}
    if phase not in ({"__start__"}, {"llm"}, {"tools"}, {"tools_complete"}):
        raise CheckpointNotResumable("检查点包含未知的执行阶段")
    business_slots = configured_limit + (2 if resuming else 0) - (1 if phase == {"__start__"} else 0)
    joins = (business_slots + (1 if phase == {"tools"} else 0)) // 2
    initial_join = 1 if phase == {"tools_complete"} else 0
    return configured_limit + joins + initial_join


def parse_checkpoint_reference(value: Any, session_id: str) -> dict | None:
    if not isinstance(value, dict):
        return None
    turn = value.get("turn_id")
    legacy = value.get("branch_id")
    threads = {f"{session_id}:{turn}"}
    if isinstance(legacy, str) and legacy and ":" not in legacy:
        threads.add(f"{session_id}:{legacy}")
    if (not isinstance(turn, str) or not turn or ":" in turn
            or value.get("thread_id") not in threads):
        return None
    for key in ("record_offset", "message_offset"):
        if type(value.get(key)) is not int or value[key] < 0:
            return None
    return deepcopy(value)


class SessionCheckpointMixin:
    session_checkpoint: dict | None

    async def _preserve_cancelled_checkpoint(self) -> bool:
        """A lost caller cancels execution, not the durable native turn."""
        if not checkpoint_enabled(self) or not self.session_checkpoint or self._abort_requested:
            return False
        self.status = "running"
        try:
            await self.refresh_checkpoint_projection(allow_active=True)
        except Exception:
            # An unavailable saver cannot justify discarding an accepted input.
            # Keep the reference so a later explicit read can repair the JSON.
            self._logger.warning("取消调用后原生检查点投影待恢复 | session_id=%s", self.session_id)
        return True

    def _checkpoint_config(self) -> dict:
        # Deliberately never pin checkpoint_id: native resume must apply durable
        # pending writes before deciding which tasks still need execution.
        from src.agent.checkpoint_branches import validate_branches
        validate_branches(self)
        if (self.session_checkpoint and self.session_checkpoint.get("thread_id")
                and parse_checkpoint_reference(self.session_checkpoint, self.session_id) is None):
            raise CheckpointNotResumable("检查点 thread 与当前会话轮次身份不匹配")
        from src.agent.checkpoint_native_turns import native_metadata
        return {"configurable": {"thread_id": (self.session_checkpoint or {}).get("thread_id", f"{self.session_id}:main")},
                "metadata": native_metadata(self, self.session_checkpoint or {})}

    async def _ensure_checkpoint_graph(self):
        if not checkpoint_enabled(self):
            if getattr(self, "_checkpoint_saver", None) is not None:
                self.compiled_graph = self._checkpoint_graph_builder.compile()
                self._checkpoint_saver = None
            return None
        from src.agent.checkpoint_storage import require_checkpoint_available

        saver = await require_checkpoint_available()
        builder = getattr(self, "_checkpoint_graph_builder", None)
        if builder is not None and getattr(self, "_checkpoint_saver", None) is not saver:
            self.compiled_graph = builder.compile(checkpointer=saver)
            self._checkpoint_saver = saver
        return saver

    async def _checkpoint_snapshot(self):
        if (not checkpoint_enabled(self) or self.session_checkpoint is None
                or not self.session_checkpoint.get("thread_id")
                or self.session_checkpoint.get("abandoned") is True):
            return None
        from src.agent.checkpoint_turns import result_saved
        if result_saved(self):
            return None
        from src.agent.checkpoint_storage import require_checkpoint_available
        ref = self.session_checkpoint
        checkpoint_config = self._checkpoint_config()

        saver = await require_checkpoint_available()
        if saver is None or self.session_checkpoint is not ref:
            return None
        graph = self.compiled_graph
        if graph is None or getattr(self, "_checkpoint_saver", None) is not saver:
            # Cold reads need the native graph channels/reducers, but never an
            # LLM client or runnable Session. Neither node is executed here.
            from src.core.graph_builder import build_graph
            graph = build_graph(llm=None, tools=[], checkpointed=True).compile(checkpointer=saver)
        snapshot = await graph.aget_state(checkpoint_config)
        if self.session_checkpoint is not ref:
            return None
        if snapshot.next == ("__start__",):
            return snapshot if await self._checkpoint_pending_input(snapshot, saver=saver) is not None else None
        if (snapshot.values.get("metadata") or {}).get("checkpoint_turn_id") != ref["turn_id"]:
            return None
        return snapshot

    async def _checkpoint_pending_input(self, snapshot, *, saver=None) -> dict | None:
        """Read only native input identity; let __start__ apply it on resume."""
        if snapshot.next != ("__start__",):
            return None
        ref = self.session_checkpoint
        if saver is None:
            from src.agent.checkpoint_storage import require_checkpoint_available
            saver = await require_checkpoint_available()
        saved = await saver.aget_tuple(snapshot.config)
        if self.session_checkpoint is not ref or ref is None or saved is None or saved.metadata.get("source") != "input":
            return None
        pending = saved.checkpoint.get("channel_values", {}).get("__start__")
        if (not isinstance(pending, dict)
                or pending.get("session_id") != self.session_id
                or (pending.get("metadata") or {}).get("checkpoint_turn_id") != ref["turn_id"]
                or type(pending.get("remaining_rounds")) is not int):
            return None
        return pending

    def _adopt_validated_checkpoint_revision(self, snapshot, before: dict) -> None:
        """Take a newer file token only together with this validated projection.

        Same turn and thread are required, and they are not sufficient. A cold
        task owner can commit this same session and turn while a hot object
        still holds the revision it loaded. Recovery may continue from that
        token after the native snapshot has been applied in memory. Derived
        projection fields may still hold their pre-projection value or the
        value this snapshot just produced. Owner, scope, identity, configuration,
        and every other durable field must already match the file. Any
        unverified difference keeps the loaded token, so the following strict
        save raises StaleSourceRevisionError. This does not copy business JSON
        into the runtime. A read/save race after this check remains the
        persistence CAS in persist_source. An active invocation is the current
        writer and must not adopt.
        """
        if getattr(self, "_invocation_active", False):
            return
        metadata = (getattr(snapshot, "values", None) or {}).get("metadata") or {}
        ref = self.session_checkpoint or {}
        turn = ref.get("turn_id")
        if not isinstance(turn, str) or not turn or metadata.get("checkpoint_turn_id") != turn:
            return
        from src.agent.session import SESSIONS_DIR
        from src.session_index.journal import storage_revision
        path = SESSIONS_DIR / f"{self.session_id}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("session_id") != self.session_id:
                return
            disk_ref = payload.get("session_checkpoint")
            if (not isinstance(disk_ref, dict) or disk_ref.get("turn_id") != turn
                    or disk_ref.get("thread_id") != ref.get("thread_id")):
                return
            if not self._durable_fields_match_validated_projection(payload, before):
                return
            revision = storage_revision(payload)
        except (OSError, json.JSONDecodeError, UnicodeError, ValueError):
            return
        if revision >= getattr(self, "storage_revision", 0):
            self.storage_revision = revision

    def _durable_fields_match_validated_projection(self, disk: dict, before: dict) -> bool:
        current = self.to_dict()
        keys = (set(disk) | set(current) | set(before)) - {"storage_revision"}
        for key in keys:
            if key in _PROJECTION_DERIVED_FIELDS:
                if not _derived_field_matches(disk, current, before, key):
                    return False
                continue
            if not _same_document(_field_value(disk, key), _field_value(current, key)):
                return False
        return True

    async def _persist_refreshed_receipts(self) -> None:
        """Save a receipt repair that has no native message projection yet."""
        if getattr(self, "_checkpoint_receipt_external_read", False):
            return
        import asyncio
        from src.agent.session_final_save import drain_disk_save
        await drain_disk_save(asyncio.create_task(self.async_save(force=True, strict=True)))

    async def refresh_checkpoint_projection(self, *, persist: bool = True, allow_active: bool = False):
        """Repair JSON/context from native durable state without usage callbacks."""
        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(self)
        if getattr(self, "_invocation_active", False) and not allow_active and not getattr(self, "_checkpoint_resuming", False):
            return None
        ref = self.session_checkpoint
        rewind_count = len(self.rolled_back_turns)
        # Receipt repair mutates the loaded record. Persist it only when no
        # native message projection will replace that record in this call.
        receipts_changed = await self.refresh_input_receipts(persist=False, allow_active=True)
        if self.session_checkpoint is not ref or len(self.rolled_back_turns) != rewind_count:
            return None
        snapshot = await self._checkpoint_snapshot()
        if self.session_checkpoint is not ref or len(self.rolled_back_turns) != rewind_count:
            return None
        if snapshot is None or snapshot.next == ("__start__",):
            # State channels do not contain the input yet. Keep the forced
            # pre-execution JSON/context baseline; never apply native writes here.
            if snapshot is not None and receipts_changed:
                self._restore_lc_from_record()
                self._sync_context_snapshot(force=True)
            if receipts_changed and persist:
                await self._persist_refreshed_receipts()
            return snapshot
        # Record the pre-projection document before native messages replace it.
        # to_dict() aliases record/context, so the comparison copy must be independent.
        before_projection = deepcopy(self.to_dict())
        from src.core.tool_resolution import pending_tool_resolution_metadata
        messages = []
        pending = {}
        for message in snapshot.values.get("messages") or []:
            metadata = pending_tool_resolution_metadata(message)
            if metadata is None:
                messages.append(message)
            else:
                previous = self.pending_tool_resolutions.get(message.tool_call_id, {})
                pending[message.tool_call_id] = {
                    "name": message.name or previous.get("name", "unknown"),
                    "run_id": previous.get("run_id") or message.tool_call_id,
                    "metadata": metadata,
                }
        self.pending_tool_resolutions = pending
        self.pending_tool_remaining_rounds = snapshot.values.get("remaining_rounds") if pending else None
        if pending:
            self.status = "awaiting_tool_resolution"
        elif self.status == "awaiting_tool_resolution":
            self.status = "running"
        self._merge_checkpoint_usage(snapshot.values.get("session_usage"))
        baseline = self.record[:ref["record_offset"]]
        old_tail = self.record[ref["record_offset"]:]
        canonical = [
            self._checkpoint_record_entry(message)
            for message in messages[ref["message_offset"]:]
            if not isinstance(message, SystemMessage)
        ]
        from src.agent.session_history import record_high_water
        with self._follow_up_state_lock:
            self._msg_counter = max(self._msg_counter, record_high_water(self.record), record_high_water(canonical))
            tail = merge_record_tail(old_tail, canonical, self._next_message_id)
            self.record = [*baseline, *tail]
            self.lc_messages = messages
            self._sync_context_snapshot(force=True)
        if not snapshot.next and self.status not in {"stopped", "cancelled", "awaiting_tool_resolution"}:
            self.status = "running" if self.session_type == "main" else "completed"
        if persist:
            self._adopt_validated_checkpoint_revision(snapshot, before_projection)
            await self.async_save(force=True, strict=True)
        return snapshot

    def checkpoint_usage_snapshot(self) -> dict:
        return deepcopy({
            "token_usage": self.token_usage,
            "token_usage_calls": self._token_usage_calls,
            "token_usage_cumulative": self._token_usage_cumulative,
            "llm_call_count": self._llm_call_count,
        })

    def _merge_checkpoint_usage(self, snapshot) -> None:
        if not isinstance(snapshot, dict):
            return
        existing_ids = {row.get("call_id") for row in self._token_usage_calls}
        for row in snapshot.get("token_usage_calls") or []:
            if isinstance(row, dict) and row.get("call_id") and row["call_id"] not in existing_ids:
                self._token_usage_calls.append(deepcopy(row))
                existing_ids.add(row["call_id"])
        for model, totals in (snapshot.get("token_usage_cumulative") or {}).items():
            current = self._token_usage_cumulative.setdefault(model, {})
            for key, value in totals.items():
                if type(value) is int:
                    current[key] = max(current.get(key, 0), value)
        count = snapshot.get("llm_call_count")
        if type(count) is int:
            self._llm_call_count = max(self._llm_call_count, count)
        usage = snapshot.get("token_usage")
        if isinstance(usage, dict) and usage.get("llm_call_count", 0) >= (self.token_usage or {}).get("llm_call_count", 0):
            self.token_usage = deepcopy(usage)

    _checkpoint_entry_key = staticmethod(record_entry_key)

    def _checkpoint_record_entry(self, message: BaseMessage, *, checkpoint_projection: bool = True) -> dict:
        """Serialize a message with the metadata appropriate to its history path."""
        from src.agent.session import _serialize_tool_calls

        kwargs = message.additional_kwargs
        steer = is_steer_message(message)
        role = ("user" if isinstance(message, HumanMessage) else "assistant" if isinstance(message, AIMessage)
                else "tool" if checkpoint_projection else message.type)
        entry = {"type": role, "content": message_content_text(message.content)}
        if isinstance(message, HumanMessage) and (checkpoint_projection or steer):
            entry["content"] = kwargs.get("display_content", entry["content"])
            if "injection_meta" in kwargs:
                entry["injection_meta"] = deepcopy(kwargs["injection_meta"])
            if steer:
                entry.update(steer_message_fields(message))
            else:
                if "attachments" in kwargs:
                    entry["attachments"] = deepcopy(kwargs["attachments"])
                receipt = parse_input_receipt(kwargs.get("input_receipt"))
                if receipt is not None:
                    entry["input_receipt"] = {**receipt, "state": "received"}
        if isinstance(message.content, list):
            entry["content_blocks"] = deepcopy(message.content)
        if message.name:
            entry["name"] = message.name
        for key in ("source", "reasoning_content"):
            if kwargs.get(key):
                entry[key] = kwargs[key]
        agent_source = kwargs.get("agent_source")
        if isinstance(agent_source, dict):
            entry["agent_source"] = deepcopy(agent_source)
        reasoning = message_content_reasoning(message.content)
        if reasoning and "reasoning_content" not in entry:
            entry["reasoning_content"] = reasoning
        calls = _serialize_tool_calls(message)
        if calls:
            entry["tool_calls"] = calls
        if isinstance(message, ToolMessage) and (checkpoint_projection or message.tool_call_id):
            entry["tool_call_id"] = message.tool_call_id
            if checkpoint_projection or message.status:
                entry["status"] = message.status
            if kwargs.get("tool_status"):
                entry["tool_status"] = kwargs["tool_status"]
        return entry

    async def _prepare_checkpoint_input(self, initial_state: dict) -> dict:
        if not checkpoint_enabled(self) or getattr(self, "_checkpoint_saver", None) is None:
            return initial_state
        entry = getattr(self, "_invocation_input_entry", None)
        receipt = parse_input_receipt((entry or {}).get("input_receipt"))
        previous = self.session_checkpoint or {}
        turn_id = receipt["turn_id"] if receipt else previous.get("turn_id") or uuid4().hex
        self.session_checkpoint = {key: deepcopy(previous[key]) for key in ("origin", "cron_source", "independent_history", "creation_state") if key in previous}
        if getattr(self, "_checkpoint_cron_source", None) is not None:
            self.session_checkpoint["cron_source"] = deepcopy(self._checkpoint_cron_source)
            self._checkpoint_cron_source = None
        self.session_checkpoint.update(
            thread_id=f"{self.session_id}:{turn_id}", turn_id=turn_id,
            record_offset=len(self.record), message_offset=len(initial_state["messages"]),
            agent_type=self.agent_type, model_id=self.effective_model_id,
            model_params=deepcopy(self.model_params), tools=sorted(tool.name for tool in self.tools),
            kind=checkpoint_kind(self),
            recipient=deepcopy(getattr(self, "_invocation_recipient", {"kind": "session"})),
        )
        if self.session_checkpoint["recipient"]["kind"] == "cron" and "cron_source" in self.session_checkpoint:
            self.session_checkpoint["cron_source"].setdefault("turn_id", turn_id)
        initial_state["metadata"]["checkpoint_turn_id"] = turn_id
        from src.agent.checkpoint_native_turns import native_metadata
        initial_state["metadata"].update(native_metadata(self, self.session_checkpoint),
            turn_recipient=deepcopy(self.session_checkpoint["recipient"]),
            record_offset=self.session_checkpoint["record_offset"], message_offset=self.session_checkpoint["message_offset"])
        if self.session_checkpoint["recipient"]["kind"] == "cron":
            initial_state["metadata"]["cron_source"] = deepcopy(self.session_checkpoint.get("cron_source"))
        self._sync_context_snapshot(force=True)
        # Identity and the full pre-checkpoint history must survive before any
        # model/tool executes. The normal five-second JSON flush remains intact.
        await self.async_save(force=True, strict=True)
        return {**initial_state, "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *initial_state["messages"]]}

    async def resume_checkpoint(self, event_callback=None) -> str:
        """Explicitly continue the latest native checkpoint using input=None."""
        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(self)
        await self.reconcile_follow_ups()
        if self._follow_up_reconciling:
            from src.agent.checkpoint_storage import CheckpointUnavailableError
            raise CheckpointUnavailableError("会话的跟进输入还在对账")
        await self.refresh_input_receipts()
        if (not checkpoint_enabled(self) or self.session_checkpoint is None
                or self.session_checkpoint.get("abandoned") is True):
            self._raise_unreceived_input()
            raise CheckpointNotResumable("会话没有可恢复的原生检查点")
        callback = event_callback or self._default_event_callback
        async with self._invocation_scope(callback) as callback:
            await self._ensure_checkpoint_graph()
            ref = self.session_checkpoint
            # The recorded model is the one actually called. References written
            # before that rule hold None for "follow the default": they cannot
            # show a change, so they stay resumable instead of being stuck.
            effective_model = self.effective_model_id
            if (ref.get("agent_type", self.agent_type) != self.agent_type
                    or (ref.get("model_id") or effective_model) != effective_model
                    or _effective_model_params(ref.get("model_params", self.model_params))
                    != _effective_model_params(self.model_params)
                    or ref.get("tools", sorted(tool.name for tool in self.tools)) != sorted(tool.name for tool in self.tools)):
                raise CheckpointNotResumable("会话 Agent、模型或工具身份已改变，拒绝恢复")
            self._resumed_checkpoint_turn_id = ref.get("turn_id")
            self._checkpoint_resuming = True
            try:
                snapshot = await self.refresh_checkpoint_projection()
                if snapshot is None:
                    self._raise_unreceived_input()
                    raise CheckpointNotResumable("检查点没有待继续执行的任务")
                self._checkpoint_recovery_info = self.checkpoint_recovery_info(snapshot)
                if not snapshot.next:
                    from src.agent.checkpoint_turns import native_turn_complete
                    if not native_turn_complete(self, snapshot):
                        raise CheckpointNotResumable("检查点仍在等待外部结果或审批")
                    self._raise_unreceived_input()
                    self._begin_follow_up_turn()
                    self._follow_up_finished_graph = True
                    if callback:
                        await callback({"type": "stream_start", "session_id": self.session_id,
                                        **self._stream_follow_up_fields(),
                                        "checkpoint_recovery": self._checkpoint_recovery_info})
                    await self._clear_resumed_turn_failure()
                    return self.get_last_assistant_message()
                if self._checkpoint_recovery_info["unknown_tool_calls"]:
                    self._logger.warning(
                        "检查点恢复包含结果未知的工具 | session_id=%s | unknown_tools=%s | semantics=%s",
                        self.session_id, self._checkpoint_recovery_info["unknown_tool_calls"],
                        UNKNOWN_TOOL_SEMANTICS,
                    )
                rounds = snapshot.values.get("remaining_rounds")
                if snapshot.next == ("__start__",):
                    pending = await self._checkpoint_pending_input(snapshot)
                    if pending is None:
                        raise CheckpointNotResumable("检查点输入与当前会话身份不匹配")
                    rounds = pending["remaining_rounds"]
                from src.core.model_call_metering import bind_model_usage_observer, reset_model_usage_observer
                token = bind_model_usage_observer(self._record_direct_model_attempt)
                try:
                    result = await self._invoke_graph_once(
                        "", callback, rounds, append_input=False, resume_checkpoint=True,
                        checkpoint_resume_next=snapshot.next,
                    )
                    await self._clear_completed_resumed_turn_failure()
                    return result
                finally:
                    self._usage_rows_awaiting_output.clear()
                    reset_model_usage_observer(token)
            finally:
                self._checkpoint_resuming = False

    @staticmethod
    def checkpoint_recovery_info(snapshot) -> dict:
        """Describe missing durable results, never infer actual dispatch/effects.

        aget_state without checkpoint_id applies native successful pending writes
        to values. Only calls without one of those durable ToolMessages remain
        unknown; no separate dispatch marker or tool ledger is created.
        """
        messages = list(snapshot.values.get("messages") or [])
        calls = {}
        for message in messages:
            if is_turn_start_message(message):
                calls.clear()
            elif isinstance(message, AIMessage):
                calls.update({call["id"]: call for call in message.tool_calls})
            elif isinstance(message, ToolMessage):
                calls.pop(message.tool_call_id, None)
        return {
            "unknown_tool_calls": [
                {"name": call["name"], "tool_call_id": call_id}
                for call_id, call in calls.items()
            ],
            "unknown_tool_semantics": UNKNOWN_TOOL_SEMANTICS,
        }

    async def abandon_checkpoint(self, *, disabled=False) -> None:
        if disabled:
            return
        if self.session_checkpoint and (self.session_checkpoint.get("abandoned") is not True
                or disabled and self.session_checkpoint.get("branches") and "disabled_record_offset" not in self.session_checkpoint):
            if not await self._finish_taken_follow_ups():
                self.session_checkpoint["abandon_after_steer_reconciliation"] = True
                await self.async_save(force=True, strict=True)
                return
            if not await self._finish_taken_merged():
                self._defer_merge_abandon()
                await self.async_save(force=True, strict=True)
                return
            if disabled and self.session_checkpoint.get("branches"):
                self.session_checkpoint.setdefault("disabled_record_offset", len(self.record))
            self.session_checkpoint["abandoned"] = True
            await self.async_save(force=True, strict=True)
            if hasattr(self, "notify_inbox_ready"):
                self.notify_inbox_ready()

    async def delete_checkpoint(self) -> None:
        if not checkpoint_enabled(self) or not (self.session_checkpoint or {}).get("thread_id"):
            return
        from src.agent.checkpoint_storage import CheckpointUnavailableError, require_checkpoint_available
        if not await self._finish_taken_follow_ups() or not await self._finish_taken_merged():
            raise CheckpointUnavailableError()
        saver = await require_checkpoint_available()
        if saver is not None:
            from src.agent.checkpoint_branches import validate_branches
            table = validate_branches(self)
            for thread in ({item["thread_id"] for item in table.values()} if table else {self.session_checkpoint["thread_id"]}):
                await saver.adelete_thread(thread)
