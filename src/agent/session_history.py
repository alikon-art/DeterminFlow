"""Editing and copying the linear history of a native chat session."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import re
from uuid import uuid4

from src.agent.checkpoint_branches import branch_error, message_id_number
from src.agent.session_final_save import drain_disk_save
from src.core.turn_inputs import is_steer_entry, is_turn_start_entry
from src.core.utils import is_visible_to_frontend


def history_restriction(session) -> str | None:
    from src.agent.checkpoint_branch_runtime import workflow_history_source
    from src.agent.session_checkpoint import checkpoint_kind

    if getattr(session, "runtime_kind", "native") != "native":
        return "CLI 会话"
    if session.runtime_scope == "workflow" or workflow_history_source(session):
        return "工作流会话"
    if checkpoint_kind(session) == "cron":
        return "Cron 会话"
    if session.session_type == "sub":
        return "子会话"
    if session.session_type != "main" or session.runtime_scope != "interactive":
        return "当前会话"
    return None


def history_cut(record, message_id, *, through_answer=False):
    """Locate the anchor and the exclusive end of the history to keep."""
    if isinstance(message_id, str) and re.fullmatch(r"msg_\d+", message_id):
        start_of_turn = None
        for index, entry in enumerate(record):
            is_user = is_turn_start_entry(entry)
            if is_user:
                start_of_turn = index
            if entry.get("id") != message_id:
                continue
            if is_steer_entry(entry):
                raise branch_error("追加消息不能作为历史操作的切点", code="invalid_message_type", status_code=400)
            if through_answer and not is_user and start_of_turn is not None:
                end = next((i for i in range(index + 1, len(record))
                            if is_turn_start_entry(record[i])), len(record))
                return entry, end
            if not through_answer and is_user and entry.get("source") in (None, "", "human"):
                name = entry.get("name")
                if not isinstance(name, str) or not name.startswith("agent_"):
                    return entry, index
            break
    message = "找不到这条回答中的消息" if through_answer else "找不到这条用户本人发出的消息"
    raise branch_error(message, code="message_not_found", status_code=404)


def restored_input(entry):
    return {"content": entry.get("content", ""), "attachments": deepcopy(entry.get("attachments") or [])}


def record_high_water(record) -> int:
    return max((message_id_number(entry.get("id")) or 0 for entry in record if isinstance(entry, dict)), default=0)


def stored_message_high_water(data: dict) -> int:
    value = data.get("message_id_high_water")
    high_water = value if type(value) is int else 0
    archives = data.get("rolled_back_turns")
    for archive in archives if isinstance(archives, list) else ():
        if isinstance(archive, dict) and isinstance(archive.get("entries"), list):
            high_water = max(high_water, record_high_water(archive["entries"]))
    ref = data.get("session_checkpoint") or {}
    branches = ref.get("branches") if isinstance(ref, dict) else None
    refs = branches.values() if isinstance(branches, dict) else ()
    for candidate in (ref, *refs):
        if isinstance(candidate, dict):
            high_water = max(high_water, message_id_number(candidate.get("last_message_id")) or 0)
            ids = candidate.get("message_ids")
            if isinstance(ids, dict):
                ids = (*ids, *ids.values())
            if isinstance(ids, (list, tuple)):
                high_water = max(high_water, max((message_id_number(mid) or 0 for mid in ids), default=0))
    for key in ("follow_ups", "follow_ups_taken", "merged_taken"):
        items = data.get(key)
        if isinstance(items, list):
            high_water = max(high_water, max((
                message_id_number(item.get("message_id")) or 0 for item in items if isinstance(item, dict)
            ), default=0))
    failed = data.get("failed_turn")
    steers = failed.get("steers") if isinstance(failed, dict) else None
    if isinstance(steers, list):
        high_water = max(high_water, max((message_id_number(item.get("message_id")) or 0
                                          for item in steers if isinstance(item, dict)), default=0))
    failed_turns = data.get("failed_turns")
    if isinstance(failed_turns, list):
        for failed_entry in failed_turns:
            entry_steers = failed_entry.get("steers") if isinstance(failed_entry, dict) else None
            if isinstance(entry_steers, list):
                high_water = max(high_water, max((message_id_number(item.get("message_id")) or 0
                                                  for item in entry_steers if isinstance(item, dict)), default=0))
    turn_failures = data.get("turn_failures")
    if isinstance(turn_failures, list):
        high_water = max(high_water, max((message_id_number(item.get("message_id")) or 0
                                          for item in turn_failures if isinstance(item, dict)), default=0))
    return max(high_water, record_high_water(data.get("record") or []))


def history_busy(session) -> bool:
    return (session.invocation_active or session.checkpoint_stopping or session.termination_requested
            or session.status in {"streaming", "stopping"})


def history_settled(session) -> bool:
    from src.agent.checkpoint_turns import result_saved

    ref = session.session_checkpoint or {}
    unfinished_native = (ref.get("thread_id") or ref.get("turn_id")) and not (
        ref.get("abandoned") is True or result_saved(session))
    pending_input = any(
        isinstance(receipt, dict) and receipt.get("state") == "preparing"
        for receipt in (entry.get("input_receipt") for entry in session.record if is_turn_start_entry(entry))
    )
    return not (unfinished_native or pending_input or session.pending_tool_resolutions)


async def settle_before_rewind(session) -> None:
    from src.agent.checkpoint_storage import CheckpointUnavailableError
    from src.agent.checkpoint_turns import before_new_turn, cleanup_saved_turn, result_saved
    from src.agent.session_checkpoint import CheckpointNotResumable, CheckpointResumeRequired, checkpoint_enabled

    confirmed = result_saved(session)
    try:
        if checkpoint_enabled(session):
            await session.refresh_input_receipts(persist=False)
            if not confirmed:
                await before_new_turn(session)
    except (CheckpointNotResumable, CheckpointResumeRequired, CheckpointUnavailableError) as exc:
        raise branch_error("会话有未确认的检查点，请先恢复本轮", code="checkpoint_resume_required") from exc
    except OSError as exc:
        raise branch_error("保存会话失败，请重新同步", code="save_failed", status_code=500) from exc
    if not history_settled(session):
        raise branch_error("会话有未确认的轮次、输入或工具批次", code="checkpoint_resume_required")
    if confirmed:
        await cleanup_saved_turn(session)


def read_saved_session(session_id):
    from src.agent.session import SESSIONS_DIR
    from src.session_index.journal import storage_revision

    try:
        saved = json.loads((SESSIONS_DIR / f"{session_id}.json").read_text(encoding="utf-8"))
        if isinstance(saved, dict) and saved.get("session_id") == session_id:
            storage_revision(saved)
            return saved
    except (OSError, ValueError):
        pass
    return None


_REWIND_STATE = (
    "record", "rolled_back_turns", "lc_messages", "context", "failed_turn", "failed_turns", "turn_failures",
    "last_error",
    "_safety_diagnostic_snapshot", "moderation_recovery",
    "session_checkpoint", "status", "updated_at",
    "pending_input", "awaiting_reply", "proposals", "task_plan",
)
_TURN_REFERENCE_FIELDS = {
    "thread_id", "turn_id", "record_offset", "message_offset", "result_saved_turn_id", "recipient",
}


class SessionHistoryMixin:
    _history_write_pending = False

    async def wait_for_history_write(self):
        """A detail or resync must not display a rewind still being saved."""
        if self._history_write_pending:
            async with self._save_lock:
                pass

    def _rewind_target(self, message_id):
        restriction = history_restriction(self)
        if restriction:
            raise branch_error(f"{restriction}不支持回退", code="rewind_not_allowed")
        target = history_cut(self.record, message_id)
        if history_busy(self):
            raise branch_error("会话正在执行或停止中", code="session_busy")
        return target

    @asynccontextmanager
    async def _rewind_scope(self, message_id):
        from src.agent.checkpoint_branch_access import assert_branch_entry

        assert_branch_entry(self)
        self._rewind_target(message_id)
        async with self._invocation_lock_scope():
            self._rewind_target(message_id)
            await settle_before_rewind(self)
            yield self._rewind_target(message_id)

    async def rewind_history(self, message_id):
        async with self._rewind_scope(message_id) as (target, index):
            return await self._commit_rewind(target, index)

    async def _commit_rewind(self, target, index):
        # Keep both locks owned until an uncertain disk write has been resolved.
        task = asyncio.create_task(self._save_and_publish_rewind(target, index))
        await drain_disk_save(task)
        return task.result()

    async def _save_and_publish_rewind(self, target, index):
        from src.web.ws_handlers import publish_history_snapshot

        async with self._save_lock:
            if self.termination_requested:
                raise branch_error("会话正在停止", code="session_busy")
            old_state = {field: getattr(self, field) for field in _REWIND_STATE}
            operation_id = uuid4().hex
            removed = self.record[index:]
            self._history_write_pending = True
            cancelled_pending = None
            cleared_awaiting_reply = False
            withdrawn_proposals: list[dict] = []
            try:
                try:
                    cancelled_pending, cleared_awaiting_reply, withdrawn_proposals = (
                        self._truncate_for_rewind(operation_id, index, removed)
                    )
                except Exception as error:
                    for field, value in old_state.items():
                        setattr(self, field, value)
                    raise branch_error("会话历史无法保存，请重新同步", code="save_failed", status_code=500) from error
                await self._persist_rewind(operation_id, old_state)
            finally:
                self._history_write_pending = False

        if cancelled_pending is not None or cleared_awaiting_reply:
            from src.core.user_input_manager import resolve_user_input_manager

            await resolve_user_input_manager(self).notify_rewind_cleanup(
                self,
                cancelled_pending=cancelled_pending,
                cleared_awaiting_reply=cleared_awaiting_reply,
            )
        if withdrawn_proposals:
            from src.agent.session_proposals import emit_proposal_updated

            for proposal in withdrawn_proposals:
                await emit_proposal_updated(self.session_id, proposal)

        manager = getattr(self, "_checkpoint_manager", None)
        if manager is not None:
            manager._session_catalog.upsert_session(self)
        revision = await publish_history_snapshot(self)
        await self._publish_follow_up_change()
        return {"success": True, "session_id": self.session_id, "removed_count": len(removed),
                "revision": revision, "restored_input": restored_input(target)}

    def _truncate_for_rewind(self, operation_id, index, removed):
        self.updated_at = datetime.now(timezone.utc).isoformat()
        self.rolled_back_turns = [*self.rolled_back_turns, {
            "operation_id": operation_id, "rolled_back_at": self.updated_at,
            "record_offset": index, "entries": removed,
        }]
        self._msg_counter = max(self._msg_counter, record_high_water(self.record))
        self.record = self.record[:index]
        self.context = dict(self.context)
        self._restore_lc_from_record()
        if self.record:
            self._sync_context_snapshot(force=True)
        else:
            self.context["messages"] = []
        self.failed_turn = self.last_error = self._safety_diagnostic_snapshot = None
        kept_visible_ids = {
            entry.get("id")
            for entry in self.record
            if isinstance(entry, dict) and is_visible_to_frontend(entry) and isinstance(entry.get("id"), str)
        }
        has_visible_record = any(
            isinstance(entry, dict) and is_visible_to_frontend(entry)
            for entry in self.record
        )
        self.failed_turns = [
            entry for entry in (self.failed_turns or [])
            if (
                (entry.get("after_message_id") is None and has_visible_record)
                or (entry.get("after_message_id") in kept_visible_ids)
            )
        ]
        # A marker belongs to one user message; it goes when that message goes.
        self.turn_failures = [
            entry for entry in (self.turn_failures or [])
            if entry.get("message_id") in kept_visible_ids
        ]
        self.moderation_recovery = None
        if self.status == "error":
            self.status = "running"
        remaining_ref = {key: value for key, value in (self.session_checkpoint or {}).items()
                         if key not in _TURN_REFERENCE_FIELDS}
        self.session_checkpoint = remaining_ref if (
            remaining_ref.keys() & {"origin", "independent_history", "branches"}
        ) else None

        cancelled_pending = deepcopy(self.pending_input) if isinstance(self.pending_input, dict) else None
        cleared_awaiting_reply = self.awaiting_reply is True
        self.pending_input = None
        self.awaiting_reply = False

        from src.agent.session_proposals import withdraw_proposals_after_rewind

        new_proposals, withdrawn_proposals = withdraw_proposals_after_rewind(
            self.proposals,
            rewind_index=index,
            removed_entries=removed,
            kept_entries=self.record,
        )
        self.proposals = new_proposals
        return cancelled_pending, cleared_awaiting_reply, withdrawn_proposals

    async def _persist_rewind(self, operation_id, old_state):
        from src.agent.session import _io_executor

        loop = asyncio.get_running_loop()
        self._save_dirty = False
        try:
            await loop.run_in_executor(_io_executor, self.save)
        except Exception as error:
            saved = await loop.run_in_executor(_io_executor, read_saved_session, self.session_id)
            archives = saved.get("rolled_back_turns") if saved is not None else None
            committed = isinstance(archives, list) and any(
                isinstance(item, dict) and item.get("operation_id") == operation_id
                for item in archives
            )
            # The save callback advances this writer's revision on rename.
            # The read-back only identifies our operation; a later revision
            # on disk may belong to another writer with newer history.
            if not committed:
                self._save_dirty = True
                for field, value in old_state.items():
                    setattr(self, field, value)
                raise branch_error("保存会话失败，请重新同步", code="save_failed", status_code=500) from error
            try:
                await loop.run_in_executor(_io_executor, self.save)
            except Exception as retry_error:
                self._save_dirty = True
                raise branch_error("保存会话失败，请重新同步", code="save_failed", status_code=500) from retry_error


@dataclass
class ForkHistory:
    source: dict
    title: str
    record: list[dict]
    model_params: dict
