"""Durable follow-up commands and the session-owned queue dispatcher."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4

from langchain_core.messages import HumanMessage

from src.agent import turn_activity
from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.session_final_save import drain_disk_save
from src.agent.session_history import history_restriction, read_saved_session
from src.agent.session_merge import merge_available
from src.agent.tool_resume import blocks_new_user_message
from src.core.message_attachments import validate_message_attachments
from src.core.turn_inputs import is_steer_message, restore_user_message

STEER_EVENTS = frozenset({"steer_delivered", "steer_returned"})
STEER_DELIVERY = "df_steer_delivery"
STEER_SETTLEMENT = "df_steer_settlement"

FOLLOW_UP_COMMANDS = frozenset({"follow_up", "follow_up_withdraw", "follow_up_resume"})
FOLLOW_UP_EVENTS = STEER_EVENTS | {"follow_ups", "follow_up_result", "follow_up_withdrawn"}
FOLLOW_UP_ERRORS = {
    "follow_up_unavailable": "当前会话不支持跟进消息",
    "follow_up_blocked": "当前会话暂不能执行该跟进操作",
    "follow_up_already_read": "这条跟进消息已经开始发送或被读取",
    "follow_up_not_found": "找不到这条跟进消息",
    "follow_up_invalid": "跟进命令格式无效",
}
_STORED_FIELDS = (
    "follow_ups", "follow_ups_taken", "follow_ups_paused", "follow_ups_version",
    "follow_ups_seq", "follow_up_results",
)


def follow_ups_available(session) -> bool:
    return hasattr(session, "apply_follow_up_command") and history_restriction(session) is None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionFollowUpsMixin:
    def _init_follow_ups(self) -> None:
        self._follow_up_lock = asyncio.Lock()
        self._follow_up_state_lock = Lock()
        self.follow_ups = []
        self.follow_ups_taken = []
        self.follow_ups_paused = False
        self.follow_ups_version = 0
        self.follow_ups_seq = 0
        self.follow_up_results = []
        self.active_turn_id = None
        self._follow_up_receiving = False
        self._follow_up_finished_graph = False
        self._follow_up_call_failed = False
        self._follow_up_reconciling = False
        self._follow_up_deferred = False
        self._follow_up_unsaved = False
        self._follow_up_state = ([], False, None)
        self._follow_up_saved_version = 0
        self._follow_up_published_version = 0
        self._follow_up_confirmed_results = []
        self._follow_up_dispatcher = None
        self._follow_up_reconcile_task = None
        self._starting_follow_up = None
        self._retry_steers = []

    def _load_follow_ups(self, data) -> None:
        for name in ("follow_ups", "follow_ups_taken", "follow_up_results"):
            raw = data.get(name)
            if isinstance(raw, list):
                setattr(self, name, [item for item in raw if isinstance(item, dict)])
        self.follow_up_results = self.follow_up_results[-50:]
        self.follow_ups_paused = bool(self.follow_ups) and data.get("follow_ups_paused") is True
        for name in ("follow_ups_version", "follow_ups_seq"):
            value = data.get(name)
            if type(value) is int and value >= 0:
                setattr(self, name, value)
        self.follow_ups_seq = max(self.follow_ups_seq, *(
            item["seq"] for item in [*self.follow_ups, *self.follow_ups_taken]
            if type(item.get("seq")) is int
        ), 0)
        self._follow_up_confirmed_results = self.follow_up_results
        self._follow_up_state = (self.follow_ups, self.follow_ups_paused, self._follow_up_blocked())
        self._follow_up_saved_version = self._follow_up_published_version = self.follow_ups_version

    def _stored_follow_ups(self) -> dict:
        return {name: getattr(self, name) for name in _STORED_FIELDS}

    def _mark_loaded_follow_ups(self) -> None:
        with self._follow_up_state_lock:
            if self.follow_ups or self.follow_ups_taken:
                self.follow_ups_paused = bool(self.follow_ups)
                self._follow_up_reconciling = True
                self._follow_up_deferred = True
                self._update_follow_up_version()

    @property
    def follow_up_work_pending(self) -> bool:
        return (self._follow_up_reconciling or self._follow_up_unsaved
                or self._follow_up_lock.locked() or self._follow_up_dispatcher is not None
                or self._follow_up_reconcile_task is not None)

    def _follow_up_blocked(self):
        from src.agent.checkpoint_turns import result_saved

        if not follow_ups_available(self):
            return None
        if self.checkpoint_stopping:
            return "stopping"
        if self._follow_up_reconciling or self._follow_up_unsaved:
            return "reconciling"
        if blocks_new_user_message(self) or self.status == "awaiting_tool_resolution":
            return "tool_resolution"
        ref = self.session_checkpoint or {}
        if ref.get("thread_id") and not ref.get("abandoned") and not result_saved(self):
            # The active turn's own checkpoint cannot block receipt of an append.
            if not self._follow_up_receiving:
                return "checkpoint_pending"
        return None

    def follow_up_snapshot(self) -> dict:
        with self._follow_up_state_lock:
            return {
                "follow_ups": deepcopy(self.follow_ups),
                "follow_ups_paused": self.follow_ups_paused,
                "follow_ups_blocked": self._follow_up_blocked(),
                "follow_ups_version": self.follow_ups_version,
                "follow_up_results": deepcopy(self._follow_up_confirmed_results),
                "active_turn_id": self.active_turn_id,
            }

    def _update_follow_up_version(self) -> None:
        """Capture the complete visible transition while the thread lock is held."""
        if not self.follow_ups:
            self.follow_ups_paused = False
        state = (self.follow_ups, self.follow_ups_paused, self._follow_up_blocked())
        if state != self._follow_up_state:
            self._follow_up_state = state
            self.follow_ups_version += 1

    async def _persist_and_publish_follow_ups(self, *, save=True, publish=True) -> None:
        """Called with the async follow-up lock held, never with the thread lock."""
        async def strict_save():
            try:
                await self.async_save(force=True, strict=True)
            except Exception:
                # A rename may be visible even if fsync failed. Verify the
                # history and queue together and repeat the strict save.
                saved = await asyncio.to_thread(read_saved_session, self.session_id)
                with self._follow_up_state_lock:
                    committed = saved is not None and saved.get("record") == self.record and all(
                        saved.get(key) == value for key, value in self._stored_follow_ups().items()
                    )
                if not committed:
                    raise
                await self.async_save(force=True, strict=True)

        async def commit():
            with self._follow_up_state_lock:
                recovering = self._follow_up_unsaved
                self._follow_up_unsaved = False
                self._update_follow_up_version()
                needs_save = self.follow_ups_version != self._follow_up_saved_version
            if save or needs_save or recovering:
                try:
                    await strict_save()
                except Exception:
                    with self._follow_up_state_lock:
                        self._follow_up_unsaved = True
                        self._update_follow_up_version()
                    raise
                with self._follow_up_state_lock:
                    self._follow_up_confirmed_results = self.follow_up_results
                    self._follow_up_saved_version = self.follow_ups_version
            if publish and self.follow_ups_version != self._follow_up_published_version:
                with self._follow_up_state_lock:
                    items, paused, blocked = self._follow_up_state
                    event = {"type": "follow_ups", "session_id": self.session_id, "items": deepcopy(items),
                             "paused": paused, "blocked": blocked, "version": self.follow_ups_version}
                    self._follow_up_published_version = self.follow_ups_version
                callback = self._default_event_callback
                if callback is not None:
                    await callback(event)

        await drain_disk_save(asyncio.create_task(commit()))

    async def _publish_follow_up_change(self) -> None:
        if not follow_ups_available(self):
            return
        if (self.follow_ups_version == self._follow_up_published_version
                and self._follow_up_blocked() == self._follow_up_state[2]):
            return
        async with self._follow_up_lock:
            await self._persist_and_publish_follow_ups(save=False)

    def _follow_up_idle(self) -> bool:
        return not (self.invocation_active or self._invoke_lock.locked() or self._invoke_waiters
                    or self.status in {"streaming", "error"} or self.termination_requested
                    or getattr(getattr(self, "_checkpoint_manager", None), "_runtime_shutting_down", False))

    def _follow_up_outcome(self, command: str, data: dict):
        """Apply one command under the thread lock; return its receipt fields."""
        blocked = self._follow_up_blocked()
        if command == "follow_up_withdraw":
            item_id = data.get("follow_up_id")
            if not isinstance(item_id, str) or not item_id:
                return "follow_up_invalid", None
            item = next((entry for entry in self.follow_ups if entry["id"] == item_id), None)
            if item is None:
                read = any(entry["id"] == item_id for entry in self.follow_ups_taken)
                read = read or any(
                    result["follow_up_id"] == item_id and result["outcome"] in {"steer", "queue", "started"}
                    for result in self.follow_up_results
                ) and not any(
                    result["follow_up_id"] == item_id and result["outcome"] == "withdrawn"
                    for result in self.follow_up_results
                )
                return ("follow_up_already_read" if read else "follow_up_not_found"), None
            if item["state"] == "starting":
                return "follow_up_already_read", item
            self.follow_ups = [entry for entry in self.follow_ups if entry is not item]
            return "withdrawn", item

        if command == "follow_up_resume":
            version = data.get("version")
            if type(version) is not int or version < 0:
                return "follow_up_invalid", None
            if blocked:
                return "follow_up_blocked", None
            if version != self.follow_ups_version:
                return "follow_up_invalid", None
            self.follow_ups_paused = False
            return "resumed", None

        if blocked in {"tool_resolution", "stopping", "reconciling"} or self.termination_requested:
            return "follow_up_blocked", None
        mode = data.get("mode") if command == "follow_up" else "queue"
        turn_id = data.get("turn_id")
        content = data.get("content")
        if (not isinstance(content, str) or not content.strip() or mode not in ("steer", "queue")
                or (command == "follow_up" and turn_id is not None and not isinstance(turn_id, str))):
            return "follow_up_invalid", None
        content = content.strip()
        try:
            attachments = validate_message_attachments(data.get("attachments"), content, workspace_path=self.workspace_path)
        except ValueError:
            return "follow_up_invalid", None
        if (mode == "steer" and turn_id and turn_id == self.active_turn_id
                and self._follow_up_receiving and not self._abort_requested):
            outcome = "steer"
        elif self._follow_up_idle() and not self.follow_ups and not self.follow_ups_paused and not blocked:
            outcome = "started"
        else:
            outcome = "queue"
        if command == "message" and "client_ref" not in data and outcome == "started":
            # Older clients cannot restore an optimistic input by client_ref.
            turn_activity.ensure_accepting_user_turns()
        self.follow_ups_seq += 1
        item = {
            "id": f"fu_{uuid4().hex}", "seq": self.follow_ups_seq,
            "mode": "steer" if outcome == "steer" else "queue", "state": "pending",
            "turn_id": turn_id if outcome == "steer" else None,
            "message_id": self._next_message_id(), "content": content,
            "attachments": attachments, "client_ref": data.get("client_ref"), "created_at": _now(),
        }
        self.follow_ups = [*self.follow_ups, item]
        return outcome, item

    async def apply_follow_up_command(self, command: str, data: dict) -> dict:
        client_ref = data.get("client_ref")
        valid_ref = isinstance(client_ref, str) and bool(client_ref.strip()) and len(client_ref) <= 256
        result = {"client_ref": client_ref if valid_ref else None, "command": command,
                  "follow_up_id": None, "message_id": None, "at": _now()}
        if not follow_ups_available(self):
            return {**result, "outcome": "follow_up_unavailable"}
        if not valid_ref and (command != "message" or "client_ref" in data):
            return {**result, "outcome": "follow_up_invalid"}
        async with self._follow_up_lock:
            if self._follow_up_unsaved:
                await self._persist_and_publish_follow_ups()
            prior = next((entry for entry in self.follow_up_results if valid_ref
                          and entry["client_ref"] == client_ref), None)
            if prior is not None:
                return deepcopy(prior)
            blocked = self._follow_up_blocked()
            resolved_deferred = None
            cleared_awaiting_reply = False
            with self._follow_up_state_lock:
                outcome, item = self._follow_up_outcome(command, data)
                if (
                    command in {"message", "follow_up"}
                    and outcome in {"started", "queue", "steer"}
                    and item is not None
                ):
                    from src.core.user_input_manager import (
                        format_human_reply_prefix,
                        parse_pending_input,
                    )
                    pending = parse_pending_input(getattr(self, "pending_input", None))
                    if pending is not None and pending["status"] == "deferred":
                        resolved_deferred = pending
                        item["content"] = format_human_reply_prefix(pending, item["content"])
                        self.pending_input = None
                    if getattr(self, "awaiting_reply", False) is True:
                        self.awaiting_reply = False
                        cleared_awaiting_reply = True
                result["outcome"] = outcome
                if item:
                    result.update(follow_up_id=item["id"], message_id=item["message_id"])
                elif isinstance(data.get("follow_up_id"), str):
                    result["follow_up_id"] = data["follow_up_id"]
                if outcome == "withdrawn":
                    result.update(content=item["content"], attachments=item["attachments"])
                if valid_ref:
                    self.follow_up_results = [*self.follow_up_results[-49:], result]
                self._update_follow_up_version()
            await self._persist_and_publish_follow_ups(save=valid_ref or item is not None)
            if resolved_deferred is not None or cleared_awaiting_reply:
                from src.core.user_input_manager import resolve_user_input_manager
                await resolve_user_input_manager(self).notify_human_message_consumed(
                    self,
                    resolved_deferred=resolved_deferred,
                    cleared_awaiting_reply=cleared_awaiting_reply,
                    persist=False,
                )
        if outcome == "follow_up_blocked" and blocked == "reconciling":
            self.schedule_follow_up_reconciliation()
        if outcome in {"started", "queue", "resumed", "withdrawn"}:
            self._schedule_follow_ups()
        return deepcopy(result)

    def _can_dispatch_follow_up(self) -> bool:
        return (bool(self.follow_ups) and follow_ups_available(self)
                and self.follow_ups[0]["mode"] == "queue"
                and self.follow_ups[0]["state"] == "pending" and not self.follow_ups_paused
                and self._follow_up_idle() and self._follow_up_blocked() is None)

    def _schedule_follow_ups(self) -> None:
        if self._follow_up_dispatcher is None and self._can_dispatch_follow_up():
            task = asyncio.create_task(self._dispatch_follow_ups())
            self._follow_up_dispatcher = task
            task.add_done_callback(self._forget_follow_up_dispatcher)

    def _forget_follow_up_dispatcher(self, task) -> None:
        if self._follow_up_dispatcher is task:
            self._follow_up_dispatcher = None

    async def stop_follow_up_tasks(self) -> None:
        tasks = [task for task in (self._follow_up_dispatcher, self._follow_up_reconcile_task) if task]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _dispatch_follow_ups(self) -> None:
        try:
            while self._can_dispatch_follow_up():
                if not await self._dispatch_one_follow_up():
                    break
        except Exception:
            self._logger.exception("会话队列发送失败")
        finally:
            self._follow_up_dispatcher = None

    async def _dispatch_one_follow_up(self) -> bool:
        from src.agent.checkpoint_branch_access import assert_branch_entry
        from src.agent.session_checkpoint import checkpoint_preflight
        from src.session_runtime.activation import prepare_turn_entry

        try:
            release = turn_activity.admit_user_turn()
        except turn_activity.RuntimeDraining as error:
            await self._pause_follow_ups_after_dispatch_error(error)
            return False
        try:
            # No await between checking the lock and taking it. An inbox task
            # already waiting for ownership is allowed to run before we retry.
            if not self._can_dispatch_follow_up():
                return False
            async with self._invoke_lock:
                try:
                    assert_branch_entry(self)
                    await checkpoint_preflight(self)
                    await prepare_turn_entry(self)
                    await self.refresh_checkpoint_projection(persist=False)
                    self._require_graph_for_send()
                except Exception as error:
                    await self._pause_follow_ups_after_dispatch_error(error)
                    return False
                try:
                    async with self._follow_up_lock:
                        if (not self.follow_ups or self.follow_ups[0]["mode"] != "queue"
                                or self.follow_ups[0]["state"] != "pending" or self.follow_ups_paused
                                or self._follow_up_blocked() or self.termination_requested
                                or getattr(getattr(self, "_checkpoint_manager", None), "_runtime_shutting_down", False)):
                            return False
                        with self._follow_up_state_lock:
                            item = {**self.follow_ups[0], "state": "starting"}
                            self.follow_ups = [item, *self.follow_ups[1:]]
                            self._starting_follow_up = item
                            self._update_follow_up_version()
                        await self._persist_and_publish_follow_ups()
                    await self._send_message_locked(item["content"], attachments=item["attachments"])
                finally:
                    await self._settle_starting_follow_up()
        finally:
            release()
        # Hand off to already-runnable inbox and maintenance tasks between turns.
        await asyncio.sleep(0)
        return True

    async def _pause_follow_ups_after_dispatch_error(self, error: Exception) -> None:
        async with self._follow_up_lock:
            with self._follow_up_state_lock:
                self.follow_ups_paused = bool(self.follow_ups)
                self._update_follow_up_version()
            await self._persist_and_publish_follow_ups(save=False)
        if self._default_event_callback:
            await self._default_event_callback({
                "type": "error", "session_id": self.session_id, "terminal": False,
                "code": getattr(error, "code", None) or "session_failed", "message": str(error),
            })

    def _begin_follow_up_turn(self) -> None:
        # 能并入会话间消息的会话都有轮次 ID，用户能不能追加仍由 follow_ups_available 决定。
        mergeable = merge_available(self)
        if mergeable or follow_ups_available(self):
            with self._follow_up_state_lock:
                self.active_turn_id = f"turn_{uuid4().hex}"
                self._merge_open = mergeable

    def _open_follow_up_turn(self) -> None:
        with self._follow_up_state_lock:
            self._follow_up_receiving = self.active_turn_id is not None
            self._update_follow_up_version()

    def _close_follow_up_receipt(self) -> None:
        with self._follow_up_state_lock:
            self._follow_up_receiving = False
            self._merge_open = False

    def _stream_follow_up_fields(self, user_message=None) -> dict:
        item = self._starting_follow_up
        return {"turn_id": self.active_turn_id, "user_message": deepcopy(user_message),
                "client_ref": item["client_ref"] if item is not None else None}

    async def _follow_up_first_model_started(self) -> None:
        async with self._follow_up_lock:
            item = self._starting_follow_up
            if item is None:
                return
            if self._abort_requested or self.checkpoint_stopping:
                raise asyncio.CancelledError
            with self._follow_up_state_lock:
                self.follow_ups = [entry for entry in self.follow_ups if entry["id"] != item["id"]]
                self._update_follow_up_version()
            await self._persist_and_publish_follow_ups()
            with self._follow_up_state_lock:
                self._starting_follow_up = None

    def _return_starting_follow_up(self, item, entry) -> None:
        """Repair history and the queue in the same serialized transition."""
        self._queue_unread_follow_ups()
        self.follow_ups = [{**item, "state": "pending"}, *(
            pending for pending in self.follow_ups if pending["id"] != item["id"]
        )]
        self.follow_ups_paused = True
        if entry is not None:
            self.record = [message for message in self.record if message.get("id") != item["message_id"]]
            if self.invocation_active:
                self._restore_unreceived_model_history()
            else:
                self._restore_lc_from_record()
                self._sync_context_snapshot(force=True)
            receipt = entry.get("input_receipt") or {}
            ref = self.session_checkpoint or {}
            if receipt.get("turn_id") and receipt["turn_id"] == ref.get("turn_id"):
                self.session_checkpoint = {**ref, "abandoned": True}

    async def _settle_starting_follow_up(self) -> bool:
        """Return an unreceived first input, or leave it blocked if evidence is unknown."""
        if self._starting_follow_up is None:
            return False
        async with self._follow_up_lock:
            item = self._starting_follow_up
            if item is None:
                return False
            decision = await self._starting_follow_up_decision(item, live=True)
            with self._follow_up_state_lock:
                self._apply_starting_follow_up_decision(item, *decision)
                entry, state = decision
                if state == "not_received" and entry is getattr(self, "_invocation_input_entry", None):
                    self._invocation_input_entry = None
                self._starting_follow_up = None
                self._update_follow_up_version()
            await self._persist_and_publish_follow_ups()
            return decision[1] == "not_received"

    async def _starting_follow_up_decision(self, item, *, live=False):
        from src.agent.input_receipt import parse_input_receipt
        from src.agent.session_checkpoint import CheckpointNotResumable, checkpoint_enabled

        entry = next((row for row in self.record if row.get("id") == item["message_id"]), None)
        receipt = parse_input_receipt((entry or {}).get("input_receipt"))
        if entry is None or (live and (not self._input_native_handoff
                                       or self._abort_requested or self.checkpoint_stopping)):
            return entry, "not_received"
        if not checkpoint_enabled(self):
            return entry, "unknown" if receipt is not None else "not_received"
        if receipt is None:
            return entry, "unknown"
        if receipt["state"] == "preparing":
            try:
                receipts = await self._read_input_receipt_states([entry])
            except (CheckpointUnavailableError, CheckpointNotResumable):
                return entry, "unknown"
            return entry, receipts.get(receipt["turn_id"], "unknown")
        return entry, receipt["state"]

    def _apply_starting_follow_up_decision(self, item, entry, state) -> None:
        if state == "received":
            if entry["input_receipt"]["state"] == "preparing":
                received = {**entry, "input_receipt": {**entry["input_receipt"], "state": "received"}}
                self.record = [received if row is entry else row for row in self.record]
                if entry is getattr(self, "_invocation_input_entry", None):
                    self._invocation_input_entry = received
                if not self.invocation_active:
                    self._restore_lc_from_record()
                    self._sync_context_snapshot(force=True)
            self.follow_ups = [pending for pending in self.follow_ups if pending["id"] != item["id"]]
        elif state == "not_received":
            self._return_starting_follow_up(item, entry)
        else:
            self.follow_ups_paused = True
            self._follow_up_reconciling = True

    def _queue_unread_follow_ups(self) -> None:
        unread = sorted((item for item in self.follow_ups if item["mode"] == "steer"), key=lambda item: item["seq"])
        if unread:
            self.follow_ups = [
                *({**item, "mode": "queue", "turn_id": None} for item in unread),
                *(item for item in self.follow_ups if item["mode"] == "queue"),
            ]

    async def _finish_follow_up_turn(self, events, *, failed=False) -> None:
        self._close_follow_up_receipt()
        if not follow_ups_available(self):
            # 子会话的轮次 ID 只供并入会话间消息使用，没有用户追加要收尾。
            self.active_turn_id = None
            return
        await self._settle_starting_follow_up()
        async with self._follow_up_lock:
            with self._follow_up_state_lock:
                stopped = self._abort_requested or self.checkpoint_stopping
                outcome = events.outcome if events else None
                had_turn = self.active_turn_id is not None
                self.active_turn_id = None
                self._queue_unread_follow_ups()
                if self.follow_ups and had_turn and (
                    failed or stopped or self._follow_up_call_failed or self.status == "error"
                    or outcome in {"failed", "cancelled"} or not self._follow_up_finished_graph
                ):
                    self.follow_ups_paused = True
                self._follow_up_finished_graph = False
                self._follow_up_call_failed = False
                self._update_follow_up_version()
            await self._persist_and_publish_follow_ups(save=False, publish=False)

    def schedule_follow_up_reconciliation(self, *, deferred_only=False) -> None:
        manager = getattr(self, "_checkpoint_manager", None)
        if (self._follow_up_reconcile_task is not None or not self._follow_up_reconciling
                or getattr(manager, "_runtime_shutting_down", False)):
            return
        if deferred_only and not self._follow_up_deferred:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._follow_up_deferred = False
        self._follow_up_reconcile_task = loop.create_task(self._reconcile_loaded_follow_ups())

    async def reconcile_follow_ups(self) -> None:
        self.schedule_follow_up_reconciliation()
        task = self._follow_up_reconcile_task
        if task is not None:
            await asyncio.shield(task)

    def _steer_input(self, item: dict) -> HumanMessage:
        from src.agent.session import _build_injection_content

        _, injection_meta = _build_injection_content()
        return restore_user_message({
            "id": item["message_id"], "type": "user", "input_kind": "steer",
            "follow_up_id": item["id"],
            "attachments": item["attachments"], "injection_meta": injection_meta,
        }, item["content"])

    async def _take_steers(self) -> list[HumanMessage]:
        turn = self.active_turn_id
        if not turn or not self.follow_ups or not follow_ups_available(self):
            return []
        async with self._follow_up_lock:
            if (turn != self.active_turn_id or not self._follow_up_receiving
                    or self._abort_requested or self.checkpoint_stopping or self._follow_up_reconciling):
                return []
            items = sorted((item for item in self.follow_ups
                            if item["mode"] == "steer" and item["turn_id"] == turn),
                           key=lambda item: item["seq"])
            if not items:
                return []
            ids = {item["id"] for item in items}
            with self._follow_up_state_lock:
                self.follow_ups = [item for item in self.follow_ups if item["id"] not in ids]
                native_turn = (self.session_checkpoint or {}).get("turn_id") if self._checkpoint_saver is not None else None
                self.follow_ups_taken = [*self.follow_ups_taken, *(
                    {**item, "checkpoint_turn_id": native_turn} for item in items
                )]
                self._update_follow_up_version()
            # The event consumer owns publication and ordered history writes.
            await self._persist_and_publish_follow_ups(publish=False)
        return [self._steer_input(item) for item in items]

    async def _emit_steer(self, event_type, **fields):
        callback = self._current_event_callback or self._default_event_callback
        if callback is not None:
            await callback({"type": event_type, "session_id": self.session_id, **fields})

    async def _deliver_steers(self, messages: list[HumanMessage]) -> int:
        async with self._follow_up_lock:
            with self._follow_up_state_lock:
                known = {entry.get("id") for entry in self.record}
                entries = [self._checkpoint_record_entry(message) for message in messages
                           if message.id not in known]
                self.record = [*self.record, *entries]
            await self._persist_and_publish_follow_ups(save=False)
        for entry in entries:
            await self._emit_steer("steer_delivered", turn_id=self.active_turn_id,
                                   follow_up_id=entry["follow_up_id"], record_entry=entry)
        return len(entries)

    async def _settle_steers(self, message_ids):
        async with self._follow_up_lock:
            await self._settle_steers_locked(set(message_ids))

    async def _settle_steers_locked(self, message_ids, *, return_missing=False):
        """Move only the selected batch, or reconcile all items at a stopped boundary."""
        previous = self.follow_ups_taken
        remaining = [item for item in previous if item["message_id"] not in message_ids]
        returned = remaining if return_missing else []
        if len(remaining) == len(previous) and not returned:
            return
        with self._follow_up_state_lock:
            self.follow_ups_taken = [] if return_missing else remaining
            if returned:
                ids = {item["message_id"] for item in returned}
                self.record = [entry for entry in self.record if entry.get("id") not in ids]
                self.lc_messages = [message for message in self.lc_messages
                                    if not (is_steer_message(message) and message.id in ids)]
                self._sync_context_snapshot(force=True)
                self._queue_unread_follow_ups()
                self.follow_ups = [
                    *({**{key: value for key, value in item.items() if key != "checkpoint_turn_id"},
                       "mode": "queue", "state": "pending", "turn_id": None}
                      for item in sorted(returned, key=lambda item: item["seq"])),
                    *self.follow_ups,
                ]
                self.follow_ups_paused = True
            self._update_follow_up_version()
        try:
            await self._persist_and_publish_follow_ups()
        except Exception:
            if not returned:
                # In off mode the graph cannot route tools until this save
                # succeeds. In checkpoint mode the saver remains the evidence.
                with self._follow_up_state_lock:
                    self.follow_ups_taken = previous
            raise
        for item in returned:
            await self._emit_steer("steer_returned", turn_id=item["turn_id"],
                                   follow_up_id=item["id"], message_id=item["message_id"])

    async def _settle_checkpoint_steers(self, snapshot, message_ids: set[str]) -> None:
        if not self.follow_ups_taken or snapshot is None:
            return
        committed = {message.id for message in snapshot.values.get("messages", ())
                     if is_steer_message(message) and message.id in message_ids}
        await self._settle_steers(committed)
        message_ids.difference_update(committed)

    async def _finish_taken_follow_ups(self) -> bool:
        if not self.follow_ups_taken:
            return True
        async with self._follow_up_lock:
            return await self._reconcile_taken_follow_ups()

    async def _reconcile_taken_follow_ups(self) -> bool:
        """Use durable graph messages as evidence, never the displayed history."""
        from src.agent.checkpoint_turns import result_saved
        from src.agent.session_checkpoint import checkpoint_enabled

        if not self.follow_ups_taken:
            return True
        ref = self.session_checkpoint or {}
        committed = set()
        legacy_turn = ref.get("turn_id") if ref.get("thread_id") and not ref.get("abandoned") else None
        native_turns = {item.get("checkpoint_turn_id", legacy_turn) for item in self.follow_ups_taken} - {None}
        if native_turns:
            try:
                if (not checkpoint_enabled(self) or native_turns != {ref.get("turn_id")}
                        or not ref.get("thread_id") or ref.get("abandoned") or result_saved(self)):
                    raise CheckpointUnavailableError()
                snapshot = await self._checkpoint_snapshot()
                if snapshot is None:
                    raise CheckpointUnavailableError()
                committed = {message.id for message in snapshot.values.get("messages", ())
                             if is_steer_message(message)}
                # A crash can precede the delivery write. Restore missing
                # entries in native order before forgetting the durable IDs.
                if any(item["message_id"] in committed for item in self.follow_ups_taken):
                    await self.refresh_checkpoint_projection(persist=False, allow_active=True)
            except Exception:
                # Keep the thread and item identity until the saver can be read again.
                self._logger.debug("追加消息等待检查点对账 | session_id=%s", self.session_id, exc_info=True)
                defer_abandon = bool(self._abort_requested and ref and not ref.get("abandon_after_steer_reconciliation"))
                with self._follow_up_state_lock:
                    self._follow_up_reconciling = True
                    self.follow_ups_paused = bool(self.follow_ups)
                    if defer_abandon:
                        self.session_checkpoint = {**ref, "abandon_after_steer_reconciliation": True}
                    self._update_follow_up_version()
                await self._persist_and_publish_follow_ups(save=defer_abandon)
                return False
        await self._settle_steers_locked(committed, return_missing=True)
        return True

    async def _reconcile_loaded_follow_ups(self) -> None:
        try:
            async with self._invoke_lock:
                old_record = self.record
                async with self._follow_up_lock:
                    if not await self._reconcile_taken_follow_ups():
                        await self._persist_and_publish_follow_ups(save=False)
                        return
                    starting = [item for item in self.follow_ups if item["state"] == "starting"]
                # Starting entries cannot be withdrawn. Keep invocation ownership
                # while reading the saver, allowing new commands to see the block.
                decisions = [(item, *await self._starting_follow_up_decision(item)) for item in starting]
                async with self._follow_up_lock:
                    with self._follow_up_state_lock:
                        self._follow_up_reconciling = False
                        if (self.session_checkpoint or {}).get("abandon_after_steer_reconciliation"):
                            self.session_checkpoint = {**self.session_checkpoint, "abandoned": True}
                            self.session_checkpoint.pop("abandon_after_steer_reconciliation")
                        for item, entry, state in decisions:
                            self._apply_starting_follow_up_decision(item, entry, state)
                        self._queue_unread_follow_ups()
                        self._update_follow_up_version()
                        history_changed = old_record is not self.record
                    await self._persist_and_publish_follow_ups()
                if history_changed:
                    manager = getattr(self, "_checkpoint_manager", None)
                    if manager is not None:
                        manager._session_catalog.upsert_session(self)
                    from src.web.ws_handlers import publish_history_snapshot
                    await publish_history_snapshot(self)
        except Exception:
            self._logger.exception("会话跟进消息对账失败")
            with self._follow_up_state_lock:
                self._follow_up_reconciling = True
                self._update_follow_up_version()
        finally:
            self._follow_up_reconcile_task = None
            self._schedule_follow_ups()
