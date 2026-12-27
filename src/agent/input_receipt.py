"""Optional user-record receipt metadata; native input remains authoritative."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.session_final_save import drain_disk_save
from src.core.turn_inputs import is_steer_entry, is_steer_message, is_turn_start_entry

NOT_RECEIVED_MESSAGE = "本次输入未被接收，需要重新发送"
UNCONFIRMED_MESSAGE = "输入接收状态尚未确认，请勿重新发送"


class InputNotReceivedError(RuntimeError):
    code = "input_not_received"
    status_code = 409

    def __init__(self, message_id):
        self.message_id = message_id
        super().__init__(NOT_RECEIVED_MESSAGE)


def parse_input_receipt(value):
    if (isinstance(value, dict) and value.get("state") in {"preparing", "received", "not_received"}
            and isinstance(value.get("turn_id"), str) and value["turn_id"]):
        return value
    return None


def unaccepted_input(entry) -> bool:
    if is_steer_entry(entry):
        return False
    marker = entry.get("input_receipt")
    receipt = parse_input_receipt(marker)
    return marker is not None and (receipt is None or receipt["state"] != "received")


def native_input_identity(saved):
    if saved is None:
        return None, None
    values = saved.checkpoint.get("channel_values", {})
    if saved.metadata.get("source") == "input":
        values = values.get("__start__", {})
    if not isinstance(values, dict):
        return None, None
    return values.get("session_id"), (values.get("metadata") or {}).get("checkpoint_turn_id")


class InputReceiptMixin:
    def _begin_input_scope(self):
        self._invocation_input_entry = None
        self._input_native_handoff = False
        self._input_receipt_event_sent = False

    async def _begin_input_receipt(self, content, *, source, source_name, attachments, agent_source=None):
        from src.agent.session_checkpoint import checkpoint_enabled
        if not checkpoint_enabled(self) or getattr(self, "_checkpoint_saver", None) is None:
            return None
        receipt = {"state": "preparing", "turn_id": uuid4().hex}
        extra = {"input_receipt": receipt}
        if source != "human":
            extra["source"] = source
        if source_name:
            extra["name"] = source_name
        if attachments:
            extra["attachments"] = deepcopy(attachments)
        if isinstance(agent_source, dict):
            extra["agent_source"] = deepcopy(agent_source)
        with self._follow_up_state_lock:
            item = self._starting_follow_up
            message_id = item["message_id"] if item is not None else self._next_message_id()
            entry = {"id": message_id, "type": "user", "content": content, **extra}
            self.record.append(entry)
            self.updated_at = datetime.now(timezone.utc).isoformat()
            self._invocation_input_entry = entry
        # The existing disk-save drain keeps its real writer owned after cancel.
        await drain_disk_save(asyncio.create_task(self.async_save(force=True, strict=True)))
        return entry

    def _reject_preparing_input(self) -> bool:
        entry = getattr(self, "_invocation_input_entry", None)
        if entry is None or self._input_native_handoff:
            return False
        entry["input_receipt"]["state"] = "not_received"
        self._restore_unreceived_model_history()
        return True

    def _restore_unreceived_model_history(self):
        checkpoint = self._invocation_checkpoint
        if checkpoint is not None:
            # Preserve the explicitly marked record and every usage field.
            self.lc_messages = list(checkpoint["lc_messages"])
            self.context = deepcopy(checkpoint["context"])

    def input_receipt_info(self):
        return [self._input_receipt_fields(entry) for entry in self.record
                if is_turn_start_entry(entry) and unaccepted_input(entry)]

    def _raise_unreceived_input(self):
        error = self.latest_input_not_received_error()
        if error is not None:
            raise error

    def latest_input_not_received_error(self):
        entry = next((item for item in reversed(self.record) if is_turn_start_entry(item)), {})
        if (parse_input_receipt(entry.get("input_receipt")) or {}).get("state") == "not_received":
            return InputNotReceivedError(entry.get("id"))
        return None

    def current_input_not_received_error(self):
        entry = getattr(self, "_invocation_input_entry", None)
        if entry is not None and (entry.get("input_receipt") or {}).get("state") == "not_received":
            return InputNotReceivedError(entry["id"])
        return None

    def _input_receipt_fields(self, entry):
        receipt = parse_input_receipt(entry.get("input_receipt")) or {}
        rejected = receipt.get("state") == "not_received"
        return {"message_id": entry.get("id"), "state": receipt.get("state", "preparing"),
                "code": "input_not_received" if rejected else "input_receipt_unconfirmed",
                "message": NOT_RECEIVED_MESSAGE if rejected else UNCONFIRMED_MESSAGE}

    def _model_receipt(self, message):
        if is_steer_message(message):
            return None
        receipt = parse_input_receipt(getattr(message, "additional_kwargs", {}).get("input_receipt"))
        if receipt is None:
            return None
        return next((entry["input_receipt"] for entry in self.record
                     if is_turn_start_entry(entry) and
                     (parse_input_receipt(entry.get("input_receipt")) or {}).get("turn_id") == receipt["turn_id"]), receipt)

    async def _read_input_receipt_states(self, pending):
        from src.agent.session_checkpoint import CheckpointNotResumable
        from src.agent.checkpoint_storage import require_checkpoint_available
        checkpoint_ref = self.session_checkpoint
        rewind_count = len(self.rolled_back_turns)
        try:
            saver = await require_checkpoint_available()
            if self.session_checkpoint is not checkpoint_ref or len(self.rolled_back_turns) != rewind_count:
                return {}
            identities = {}
            reference = checkpoint_ref or {}
            from src.agent.checkpoint_turns import result_saved
            for entry in pending:
                turn = entry["input_receipt"]["turn_id"]
                if result_saved(self) and turn == reference["turn_id"]:
                    identities[turn] = (self.session_id, turn)
                    continue
                thread = f"{self.session_id}:{turn}"
                if reference.get("turn_id") == turn:
                    thread = self._checkpoint_config()["configurable"]["thread_id"]
                saved = await saver.aget_tuple({"configurable": {"thread_id": thread}})
                if self.session_checkpoint is not checkpoint_ref or len(self.rolled_back_turns) != rewind_count:
                    return {}
                identities[turn] = native_input_identity(saved)
                if saved is not None and identities[turn] != (self.session_id, turn):
                    raise CheckpointNotResumable("原生输入与当前会话轮次身份不匹配")
        except CheckpointNotResumable:
            raise
        except Exception as error:
            raise CheckpointUnavailableError("checkpoint unavailable") from error
        return {turn: "received" if identity == (self.session_id, turn) else "not_received"
                for turn, identity in identities.items()}

    async def refresh_input_receipts(self, *, persist=True, allow_active=False):
        from src.agent.session_checkpoint import checkpoint_enabled
        pending = [entry for entry in self.record
                   if is_turn_start_entry(entry) and
                   (parse_input_receipt(entry.get("input_receipt")) or {}).get("state") == "preparing"]
        starting_ids = {item["message_id"] for item in self.follow_ups if item["state"] == "starting"}
        pending = [entry for entry in pending if entry.get("id") not in starting_ids]
        if (not pending or not checkpoint_enabled(self)
                or (self.invocation_active and not allow_active)):
            return False
        states = await self._read_input_receipt_states(pending)
        if not states:
            return False
        changed = False
        for entry in pending:
            receipt = entry["input_receipt"]
            received = states[receipt["turn_id"]] == "received"
            if not received and getattr(self, "_checkpoint_receipt_external_read", False):
                # A Controller replica cannot infer Executor liveness from its
                # own invocation_active flag or the absence of native input.
                continue
            receipt["state"] = "received" if received else "not_received"
            changed = True
        if not changed:
            return False
        from src.agent.checkpoint_turns import result_saved
        repaired_saved_turn = result_saved(self) and any(
            entry["input_receipt"]["turn_id"] == self.session_checkpoint["turn_id"]
            and entry["input_receipt"]["state"] == "received" for entry in pending)
        if not self.invocation_active or repaired_saved_turn:
            # A cold constructor excluded preparing inputs. An exact saved-turn
            # receipt can repair that history even before the next input begins.
            self._restore_lc_from_record()
        current = getattr(self, "_invocation_input_entry", None)
        if any(entry is current for entry in pending) and unaccepted_input(current):
            self._restore_unreceived_model_history()
        self._sync_context_snapshot(force=True)
        if persist and not getattr(self, "_checkpoint_receipt_external_read", False):
            await drain_disk_save(asyncio.create_task(self.async_save(force=True, strict=True)))
        return True

    async def _settle_input_receipt(self, events):
        entry = getattr(self, "_invocation_input_entry", None)
        if entry is None:
            return
        self._reject_preparing_input()
        error = None
        if entry["input_receipt"]["state"] == "preparing":
            try:
                await self.refresh_input_receipts(persist=False, allow_active=True)
            except CheckpointUnavailableError as failure:
                error = failure
        if unaccepted_input(entry) and events is not None and not self._input_receipt_event_sent:
            self._input_receipt_event_sent = True
            fields = self._input_receipt_fields(entry)
            if error:
                fields["code"] = "checkpoint_unavailable"
            await events({"type": "input_receipt", "session_id": self.session_id, **fields})
        self._sync_context_snapshot(force=True)
        await drain_disk_save(asyncio.create_task(self.async_save(force=True, strict=True)))
        if error:
            raise error
