"""会话间消息在下一次模型调用前并入当前回合，以及留存消息的送达。

与用户追加（session_follow_ups）并行，状态、落定和对账各走各的：
- 取出的消息记在 merged_taken，用户的 follow_ups、follow_ups_taken 里永远没有会话间消息。
- 落定只看图里已提交的消息。没落定的退回收件箱或 held_messages，不暂停用户的待发队列。
"""
from __future__ import annotations

import asyncio
import heapq
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage

from src.agent.checkpoint_storage import CheckpointUnavailableError
from src.agent.session_final_save import drain_disk_save
from src.agent.session_held import (
    REASON_RESTART,
    REASON_ROLLED_BACK,
    agent_header,
    drop_redelivered_originals,
    held_entry,
    manager_shutting_down,
    parse_held_messages,
    strip_agent_header,
)
from src.agent.session_message import SessionMessage
from src.core.turn_inputs import is_steer_message, restore_user_message

MERGE_SETTLEMENT = "df_merged_message_settlement"
_ABANDON_LATER = "abandon_after_merge_reconciliation"


def merge_available(session: Any) -> bool:
    """能并入会话间消息的会话：原生交互主会话，和有父会话的原生交互子会话。"""
    from src.agent.checkpoint_branch_runtime import workflow_history_source
    from src.agent.session_checkpoint import checkpoint_kind

    if (
        getattr(session, "runtime_kind", "native") != "native"
        or getattr(session, "runtime_scope", None) != "interactive"
        or getattr(session, "workflow_id", None)
        or workflow_history_source(session)
        or checkpoint_kind(session) == "cron"
    ):
        return False
    return session.session_type == "main" or bool(session.session_type == "sub" and session.parent_id)


def is_agent_input(message: Any) -> bool:
    source = getattr(message, "additional_kwargs", {}).get("source")
    return is_steer_message(message) and isinstance(source, str) and source.startswith("agent:")


def steer_source_fields(entry: dict) -> dict:
    """失败轮次保存回合中输入时要带上的来源。用户追加没有这些键。"""
    fields: dict[str, Any] = {
        key: entry[key] for key in ("source", "name") if isinstance(entry.get(key), str) and entry[key]
    }
    if isinstance(entry.get("agent_source"), dict):
        fields["agent_source"] = deepcopy(entry["agent_source"])
    return fields


def _timestamp(value: Any) -> float:
    try:
        return datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _arrival(item: dict) -> float:
    return _timestamp(item.get("created_at"))


def _parse_taken(raw: object) -> list[dict]:
    if not isinstance(raw, list):
        return []
    return [
        {**item, "held": next(iter(parse_held_messages([item.get("held")])), None)}
        for item in raw
        if isinstance(item, dict) and all(isinstance(item.get(key), str) for key in ("message_id", "content", "source"))
    ]


class SessionMergeMixin:
    def _init_merge(self) -> None:
        self._merge_lock = asyncio.Lock()
        # 已从收件箱或留存取出、还没有落定证据的会话间消息。随会话持久化。
        self.merged_taken: list[dict[str, Any]] = []
        # 本进程内的原消息对象，退回收件箱时要用它的事件回调。
        self._merged_inbox: dict[str, SessionMessage] = {}
        self._merge_open = False
        # 对账需要的检查点读不到。读到之前不开始新的一轮。
        self._merge_reconciling = False
        self._merge_reconcile_task: asyncio.Task | None = None
        self._stop_discarded = 0

    def _load_merged(self, data: dict) -> None:
        self.merged_taken = _parse_taken(data.get("merged_taken"))

    @property
    def merge_turn_open(self) -> bool:
        """当前回合还会在下一次模型调用前取件。"""
        return bool(
            self._merge_open and self.active_turn_id and not self._abort_requested
            and not self.checkpoint_stopping and not self.termination_requested
            and not manager_shutting_down(self)
        )

    async def _save_merged(self) -> None:
        await drain_disk_save(asyncio.create_task(self.async_save(force=True, strict=True)))

    # ------------------------------------------------------------ 取件

    def _pull_inbox(self, wanted) -> list[SessionMessage]:
        """取出收件箱和消费者手里符合条件的消息，其余原样放回。按原序号排列。"""
        pulled, kept = [], []
        while not self.inbox.empty():
            message = self.inbox.get_nowait()
            (pulled if wanted(message) else kept).append(message)
        for message in kept:
            self.inbox.put_nowait(message)
        # 放回之后再结清出队计数，计数不会中途归零而让 join() 提前返回。
        for _ in range(len(pulled) + len(kept)):
            self.inbox.task_done()
        waiting = self._inbox_waiting_message
        if waiting is not None and wanted(waiting):
            # 消费者拿到锁后看到 merged 会跳过它，出队计数仍由消费者结清。
            waiting.merged = True
            self._inbox_waiting_message = None
            pulled.append(waiting)
        return sorted(pulled, key=lambda message: message.seq)

    def _taken_item(self, content: str, *, source: str, source_name: str, agent_source: Any,
                    kind: str, seq: int | None, created_at: str, held: dict | None) -> dict:
        native = (self.session_checkpoint or {}).get("turn_id") if self._checkpoint_saver is not None else None
        return {
            "message_id": self._next_message_id(), "content": content, "source": source,
            "source_name": source_name, "agent_source": deepcopy(agent_source), "kind": kind,
            "seq": seq, "created_at": created_at, "held": held, "checkpoint_turn_id": native,
        }

    def _taken_from_held(self, entry: dict) -> dict:
        agent_source = entry["agent_source"]
        sender = (agent_source or {}).get("session_id") or "unknown"
        return self._taken_item(
            f"{agent_header(agent_source, entry['kind'])}\n\n{entry['content']}",
            source=f"agent:{sender}", source_name=f"agent_{sender}", agent_source=agent_source,
            kind=entry["kind"], seq=entry["seq"], created_at=entry["created_at"], held=entry,
        )

    def _taken_from_inbox(self, message: SessionMessage) -> dict:
        item = self._taken_item(
            message.content, source=message.source, source_name=message.source_name,
            agent_source=message.agent_source, kind=(message.agent_source or {}).get("kind") or "message",
            seq=message.seq, created_at=datetime.fromtimestamp(message.timestamp, timezone.utc).isoformat(),
            held=None,
        )
        self._merged_inbox[item["message_id"]] = message
        return item

    async def _take_session_messages(self) -> list[HumanMessage]:
        """每次模型调用前取出可并入的会话间消息和留存消息。"""
        turn = self.active_turn_id
        if not turn:
            return []
        async with self._merge_lock:
            if (turn != self.active_turn_id or not self._follow_up_receiving
                    or not self.merge_turn_open or self._merge_reconciling):
                return []
            with self._follow_up_state_lock:
                held, self.held_messages = self.held_messages, []
                items = list(heapq.merge(
                    # 留存列表按写入先后存放，不一定按到达时间，合并前先稳定排序。
                    sorted((self._taken_from_held(entry) for entry in held), key=_arrival),
                    [self._taken_from_inbox(message) for message in self._pull_inbox(lambda item: item.mergeable)],
                    key=_arrival,
                ))
                if not items:
                    return []
                self.merged_taken = [*self.merged_taken, *items]
            await self._save_merged()
        return [self._merged_input(item) for item in items]

    def _merged_input(self, item: dict) -> HumanMessage:
        from src.agent.session import _build_injection_content

        _, injection_meta = _build_injection_content()
        return restore_user_message({
            "id": item["message_id"], "type": "user", "input_kind": "steer",
            "source": item["source"], "name": item.get("source_name") or item.get("name"),
            "agent_source": item.get("agent_source"), "injection_meta": injection_meta,
        }, item["content"])

    def _order_turn_inputs(self, steers: list[HumanMessage], merged: list[HumanMessage]) -> list[HumanMessage]:
        """同一批里用户追加和会话间消息按到达时间排，各自内部的先后不变。"""
        arrivals = {
            item["message_id"]: _arrival(item) for item in [*self.follow_ups_taken, *self.merged_taken]
        }
        return list(heapq.merge(steers, merged, key=lambda message: arrivals.get(message.id, 0.0)))

    # ------------------------------------------------------------ 送达

    async def _deliver_turn_inputs(self, messages: list[HumanMessage]) -> int:
        """按图里的顺序写进记录。用户追加仍由它自己的函数写。"""
        count = 0
        index = 0
        while index < len(messages):
            agent = is_agent_input(messages[index])
            end = index + 1
            while end < len(messages) and is_agent_input(messages[end]) is agent:
                end += 1
            batch = messages[index:end]
            count += await (self._deliver_merged(batch) if agent else self._deliver_steers(batch))
            index = end
        return count

    async def _deliver_merged(self, messages: list[HumanMessage]) -> int:
        async with self._merge_lock:
            with self._follow_up_state_lock:
                known = {entry.get("id") for entry in self.record}
                entries = [self._checkpoint_record_entry(message) for message in messages if message.id not in known]
                self.record = [*self.record, *entries]
            for message in messages:
                source = message.additional_kwargs.get("agent_source")
                if isinstance(source, dict):
                    self._turn_agent_sources.append({**source, "merged": True})
            await self.async_save()
        for entry in entries:
            # 界面把它显示在进行中的一轮里。没有 follow_up_id，不产生待读气泡。
            await self._emit_steer("steer_delivered", turn_id=self.active_turn_id,
                                   follow_up_id=None, record_entry=entry)
        return len(entries)

    # ------------------------------------------------------------ 落定与退回

    async def _settle_merged(self, message_ids) -> None:
        settled = set(message_ids)
        async with self._merge_lock:
            previous = self.merged_taken
            remaining = [item for item in previous if item["message_id"] not in settled]
            if len(remaining) == len(previous):
                return
            with self._follow_up_state_lock:
                self.merged_taken = remaining
            try:
                await self._save_merged()
            except Exception:
                with self._follow_up_state_lock:
                    self.merged_taken = previous
                raise
            for message_id in settled:
                self._merged_inbox.pop(message_id, None)

    async def _settle_checkpoint_merged(self, snapshot, message_ids: set[str]) -> None:
        if not self.merged_taken or snapshot is None:
            return
        committed = {message.id for message in snapshot.values.get("messages", ())
                     if is_steer_message(message) and message.id in message_ids}
        await self._settle_merged(committed)
        message_ids.difference_update(committed)

    async def _finish_taken_merged(self) -> bool:
        """本轮停下后结清取出的消息。检查点读不到时返回 False，消息原样留着。"""
        if not self.merged_taken:
            self._merge_reconciling = False
            return True
        async with self._merge_lock:
            return await self._reconcile_taken_merged()

    async def _reconcile_taken_merged(self) -> bool:
        from src.agent.checkpoint_native_turns import read_native_turn
        from src.agent.checkpoint_turns import result_saved
        from src.agent.session_checkpoint import checkpoint_enabled

        taken = {item["message_id"] for item in self.merged_taken}
        turns = {item.get("checkpoint_turn_id") for item in self.merged_taken} - {None}
        committed: set[str] = set()
        try:
            if turns and not checkpoint_enabled(self):
                raise CheckpointUnavailableError()
            for turn in turns:
                # 按轮次 ID 直接读，会话当前的引用被放弃或换掉也有证据。
                snapshot = await read_native_turn(self, turn)
                if snapshot is not None:
                    committed |= {message.id for message in snapshot.values.get("messages", ())
                                  if is_steer_message(message) and message.id in taken}
            ref = self.session_checkpoint or {}
            if committed and ref.get("turn_id") in turns and not ref.get("abandoned") and not result_saved(self):
                # 进程可能在写记录之前退出，忘掉这些 ID 之前先按图的顺序补回条目。
                await self.refresh_checkpoint_projection(persist=False, allow_active=True)
        except Exception:
            self._logger.debug("并入的会话间消息等待检查点对账 | session_id=%s", self.session_id, exc_info=True)
            self._merge_reconciling = True
            return False
        await self._return_unsettled(committed)
        self._merge_reconciling = False
        return True

    async def _return_unsettled(self, committed: set[str]) -> None:
        returned = [item for item in self.merged_taken if item["message_id"] not in committed]
        ids = {item["message_id"] for item in returned}
        with self._follow_up_state_lock:
            self.merged_taken = []
            if ids:
                self.record = [entry for entry in self.record if entry.get("id") not in ids]
                self.lc_messages = [message for message in self.lc_messages
                                    if not (is_steer_message(message) and message.id in ids)]
                self._sync_context_snapshot(force=True)
            held = []
            for item in returned:
                message = self._merged_inbox.get(item["message_id"])
                if item["held"] is None and self._turn_stopped_by_tool:
                    self._stop_discarded += 1  # stop_session 清队列时它在回合里，一并作废。
                elif item["held"] is None and message is not None and self._inbox_accepts_return():
                    self.inbox.put_nowait(replace(message, merged=False))
                elif item["held"] is not None:
                    held.append(item["held"])
                elif not self.termination_requested or manager_shutting_down(self):
                    held.append(self._held_from_item(item))
                merged_source = {**(item["agent_source"] or {}), "merged": True}
                if merged_source in self._turn_agent_sources:
                    self._turn_agent_sources.remove(merged_source)
            self.held_messages = [*held, *self.held_messages]
            self._merged_inbox.clear()
        await self._save_merged()
        for item in returned:
            await self._emit_steer("steer_returned", turn_id=self.active_turn_id,
                                   follow_up_id=None, message_id=item["message_id"])

    def _inbox_accepts_return(self) -> bool:
        return (self._consumer_task is not None and not self._consumer_task.done()
                and not self._native_inbox_closed and not self.termination_requested
                and not manager_shutting_down(self))

    def _held_from_item(self, item: dict) -> dict:
        return held_entry(
            strip_agent_header(item["content"]), agent_source=item["agent_source"], kind=item["kind"],
            reason=REASON_RESTART if manager_shutting_down(self) or not self.invocation_active else REASON_ROLLED_BACK,
            seq=item["seq"], created_at=item["created_at"],
        )

    # ------------------------------------------------------------ 上一轮留下的未落定消息

    async def _prepare_merge_turn(self) -> bool:
        """新一轮记下历史基线之前，先结清以前留下的取件。"""
        if self.merged_taken and not await self._finish_taken_merged():
            return False
        self._settle_deferred_abandon()
        drop_redelivered_originals(self)
        return True

    def _settle_deferred_abandon(self) -> None:
        ref = self.session_checkpoint or {}
        if ref.get(_ABANDON_LATER) and not self.merged_taken:
            self.session_checkpoint = {key: value for key, value in ref.items() if key != _ABANDON_LATER}
            self.session_checkpoint["abandoned"] = True
            self._save_dirty = True

    def _defer_merge_abandon(self) -> None:
        self.session_checkpoint[_ABANDON_LATER] = True

    async def reconcile_merged_messages(self) -> None:
        """空闲时对账。正在跑的一轮自己负责结清。"""
        if not self.merged_taken or self.invocation_active or self._invoke_lock.locked():
            return
        async with self._invoke_lock:
            if not await self._finish_taken_merged():
                return
            self._settle_deferred_abandon()
            await self._save_merged()
        self.notify_inbox_ready()

    def schedule_merge_reconciliation(self) -> None:
        if self._merge_reconcile_task is not None and not self._merge_reconcile_task.done():
            return

        async def reconcile() -> None:
            try:
                await self.reconcile_merged_messages()
            except Exception:
                self._logger.exception("会话间消息对账失败")

        self._merge_reconcile_task = asyncio.create_task(reconcile())

    async def stop_merge_reconciliation(self) -> None:
        task = self._merge_reconcile_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    # ------------------------------------------------------------ 停止与关停

    def discard_returned_inbox(self, before_seq: int) -> int:
        """stop_session 在本轮结束后再清一次。停止之后才发来的新消息不受影响。"""
        dropped = self._pull_inbox(lambda message: message.seq < before_seq)
        for message in dropped:
            if message.result_future is not None and not message.result_future.done():
                message.result_future.cancel()
        count, self._stop_discarded = self._stop_discarded, 0
        return count + len(dropped)

    def hold_queued_messages(self) -> int:
        """正常关停时，把还没开始处理的会话间消息转进留存，下次启动后的第一轮送达。"""
        if not (merge_available(self) or self._delegate_holds_messages()):
            return 0
        queued = self._pull_inbox(lambda message: (
            message.source.startswith("agent:") and message.result_future is None
            and (message.checkpoint_recipient or {}).get("kind", "session") == "session"
        ))
        for message in queued:
            self.held_messages.append(held_entry(
                strip_agent_header(message.content), agent_source=message.agent_source,
                kind=(message.agent_source or {}).get("kind") or "message", reason=REASON_RESTART,
                seq=message.seq,
                created_at=datetime.fromtimestamp(message.timestamp, timezone.utc).isoformat(),
            ))
        if queued:
            self._save_dirty = True
        return len(queued)

    # ------------------------------------------------------------ CLI 持有方

    def _delegate_holds_messages(self) -> bool:
        return (self.runtime_kind != "native" and self.session_type == "main"
                and self.runtime_scope == "interactive")

    async def _deliver_held_to_delegate(self) -> None:
        """CLI 会话不能并入：触发这一轮的消息开始前，留存消息先各自跑一轮。调用方持有调用锁。"""
        if not self.held_messages or not self._delegate_holds_messages():
            return
        manager = getattr(self, "_checkpoint_manager", None)
        pending, self.held_messages = self.held_messages, []
        while pending:
            item = self._taken_from_held(pending[0])
            callback = (manager._make_main_auto_callback(self.session_id) if manager is not None
                        else self._default_event_callback)
            try:
                async with self._locked_invocation_scope(callback) as events:
                    await self._invoke_graph(
                        item["content"], events, None, item["source"], item["source_name"],
                        agent_source=item["agent_source"],
                    )
            except BaseException as error:
                self.held_messages = [*pending, *self.held_messages]
                await self.async_save()
                if not isinstance(error, Exception):
                    raise
                self._logger.warning("留存消息投递失败，留到下一轮 | session_id=%s", self.session_id, exc_info=True)
                return
            pending.pop(0)
