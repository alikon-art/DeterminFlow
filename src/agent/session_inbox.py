"""从 session.py 移出的收件箱消费循环。"""
import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime, timezone

from src.agent import turn_activity
from src.agent.input_receipt import InputNotReceivedError
from src.agent.session_message import SessionMessage, _InboxDeferred
from src.agent.session_stop import settle_checkpoint_cleanup
from src.agent.tool_resume import blocks_new_user_message


class SessionInboxMixin:
    # ============================================================

    # 消费循环（核心驱动机制）

    # ============================================================



    def start_consumer(self, *, clean_context: bool = False) -> None:

        """启动 inbox 消费循环。在 setup_graph 后调用。"""

        if self._consumer_task and not self._consumer_task.done():

            return  # 已在运行

        self._native_inbox_closed = False
        if clean_context:
            import contextvars
            from src.core.task_execution_budget import seed_execution_budget_context

            ctx = contextvars.Context()
            seed_execution_budget_context(ctx)
            self._consumer_task = asyncio.create_task(
                self._consume_loop(), name=f"consumer-{self.session_id}", context=ctx,
            )
        else:
            self._consumer_task = asyncio.create_task(
                self._consume_loop(), name=f"consumer-{self.session_id}"
            )

        self._logger.info("消费循环已启动")



    async def stop_consumer(self) -> None:

        """停止消费循环。增加超时保护：5s 内未停止则放弃等待，避免 shutdown 卡死。"""

        if self._delegate_host is not None:
            await self._delegate_host.close()

        if self.runtime_kind == "native":
            self._cancel_native_inbox()
        consumer = self._consumer_task
        if consumer is not None and not consumer.done():
            consumer.cancel()
            if consumer is asyncio.current_task():
                return
            try:

                await asyncio.wait_for(consumer, timeout=5.0)

            except (asyncio.CancelledError, asyncio.TimeoutError):

                pass

        if self._consumer_task is consumer:
            self._consumer_task = None

    def _cancel_native_inbox(self) -> None:
        self._native_inbox_closed = True
        while not self.inbox.empty():
            message = self.inbox.get_nowait()
            if message.result_future is not None and not message.result_future.done():
                message.result_future.cancel()
            self.inbox.task_done()

    def clear_pending_inbox(self) -> int:
        """清空待消费的 inbox 消息，但保持队列打开、不删界面待发消息（供 stop_session 用）。"""
        # stop_session 会先清队列再中止本轮。界面上的中止不会走这里，所以仍要通知。
        self._turn_stopped_by_tool = True
        cleared = 0
        while not self.inbox.empty():
            message = self.inbox.get_nowait()
            if message.result_future is not None and not message.result_future.done():
                message.result_future.cancel()
            self.inbox.task_done()
            cleared += 1
        # 已出队、还在等锁的那条也作废。消费者拿到锁后比对代次再丢弃。
        self._inbox_generation += 1
        waiting = self._inbox_waiting_message
        if waiting is not None:
            self._inbox_waiting_message = None
            if waiting.result_future is not None and not waiting.result_future.done():
                waiting.result_future.cancel()
            cleared += 1
        return cleared

    def notify_inbox_ready(self) -> None:
        """唤醒可能正在等待会话恢复的 inbox 消费循环。"""
        self._inbox_ready_event.set()

    def _pending_approval_event(self) -> asyncio.Event | None:
        manager = getattr(self, "_checkpoint_manager", None)
        approval_mgr = getattr(manager, "_approval_manager", None) if manager is not None else None
        if approval_mgr is None:
            return None
        for req in getattr(approval_mgr, "pending_approvals", {}).values():
            if getattr(req, "session_id", None) == self.session_id and getattr(req, "status", None) == "pending":
                return getattr(req, "_event", None)
        return None

    def _inbox_block_reason(self) -> str | None:
        from src.agent.checkpoint_turns import result_saved

        if blocks_new_user_message(self) or self.status == "awaiting_tool_resolution":
            return "tool_resolution"
        if not self.invocation_active:
            ref = getattr(self, "session_checkpoint", None) or {}
            if ref.get("thread_id") and not ref.get("abandoned") and not result_saved(self):
                return "checkpoint_pending"
            if self._merge_reconciling:
                return "merge_reconciling"
        if self._pending_approval_event() is not None:
            return "approval_pending"
        return None

    async def _wait_until_inbox_ready(self) -> None:
        """事件驱动等待会话恢复到可接收新消息的状态，不轮询空转。"""
        while True:
            self._inbox_ready_event.clear()
            if (
                self.termination_requested
                or self._native_inbox_closed
                or getattr(self, "runtime_deactivated_reason", None)
            ):
                return
            reason = self._inbox_block_reason()
            if reason is None:
                return
            if reason == "approval_pending":
                approval_event = self._pending_approval_event()
                if approval_event is not None and not approval_event.is_set():
                    ready_task = asyncio.create_task(self._inbox_ready_event.wait())
                    approval_task = asyncio.create_task(approval_event.wait())
                    try:
                        await asyncio.wait(
                            {ready_task, approval_task},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        for task in (ready_task, approval_task):
                            if not task.done():
                                task.cancel()
                    continue
            await self._inbox_ready_event.wait()

    async def _consume_loop(self) -> None:

        """持续消费 inbox 中的消息，一条处理完再取下一条。

        使用 300s 超时避免永久阻塞：超时后检查 consumer task 是否被取消，
        若未取消则继续等待，防止因异常导致无限挂起。
        """

        self._logger.info("消费循环开始运行")

        _IDLE_TIMEOUT = 300  # 无消息时最长等待秒数

        try:

            while True:
                if self._inbox_block_reason() is not None:
                    await self._wait_until_inbox_ready()
                    continue

                try:

                    # 由消费者直接出队，关停时不会有尚未交回消息的独立取件任务。
                    async with asyncio.timeout(_IDLE_TIMEOUT):
                        msg = await self.inbox.get()

                except asyncio.TimeoutError:

                    # 超时无消息，检查是否应退出
                    self._logger.debug(f"消费循环 {_IDLE_TIMEOUT}s 无消息，继续等待")
                    continue

                deferred = False
                try:
                    if self._inbox_block_reason() is not None:
                        await self.inbox.put(msg)
                        deferred = True
                    else:
                        reply = await self._process_message(msg)

                        # 如果调用方需要结果回传

                        if msg.result_future and not msg.result_future.done():

                            msg.result_future.set_result(reply)

                except _InboxDeferred:
                    await self.inbox.put(msg)
                    deferred = True

                except Exception as e:

                    self._logger.error(f"消费消息失败: {e}", exc_info=True)
                    from src.agent.session_turn_notice import notify_turn_failure
                    await notify_turn_failure(self, e, source=getattr(msg, "source", None))

                    if msg.result_future and not msg.result_future.done():

                        msg.result_future.set_exception(e)

                except asyncio.CancelledError:
                    current = asyncio.current_task()
                    if (
                        self._abort_requested
                        and not self._termination_requested
                        and (current is None or not current.cancelling())
                    ):
                        self._logger.info("会话 %s 本轮被中止，消费循环继续待命", self.session_id)
                        from src.agent.session_turn_notice import notify_turn_stopped
                        await notify_turn_stopped(self, source=getattr(msg, "source", None))
                        if msg.result_future is not None and not msg.result_future.done():
                            msg.result_future.set_result("")
                    else:
                        if msg.result_future is not None:
                            msg.result_future.cancel()
                        raise

                finally:

                    self.inbox.task_done()

                if deferred:
                    await self._wait_until_inbox_ready()

        except asyncio.CancelledError:

            self._logger.info("消费循环已停止")
        finally:
            if self.runtime_kind == "native":
                self._cancel_native_inbox()



    @property
    def invocation_active(self) -> bool:
        """是否存在包含消息准备阶段在内的会话调用。"""
        return self._invocation_active

    @property
    def termination_requested(self) -> bool:
        """会话是否已被生命周期管理器永久封闭。"""
        return self._termination_requested

    def request_termination(self) -> None:
        """封闭会话并请求中止当前调用，防止竞态中的新调用继续启动。"""
        self._termination_requested = True
        if self.runtime_kind == "native":
            self._abort_requested = True
            self._abort_event.set()
        self.notify_inbox_ready()

    async def cancel_active_invocation(self, timeout: float = 5.0) -> bool:
        """取消并等待当前调用完成清理；返回是否已安全停止。"""
        self.request_termination()
        task = self._invocation_task
        current = asyncio.current_task()
        if task and task is not current and not task.done():
            task.cancel()
        if self._invocation_done.is_set():
            return True
        try:
            await asyncio.wait_for(self._invocation_done.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return False
        return not self._invocation_active

    @asynccontextmanager
    async def _invocation_lock_scope(self):
        """Give waiting calls priority over an automatic queue dispatch."""
        try:
            self._invoke_waiters += 1
            try:
                await self._invoke_lock.acquire()
            finally:
                self._invoke_waiters -= 1
            try:
                yield
            finally:
                self._invoke_lock.release()
        finally:
            self._schedule_follow_ups()
            self.notify_inbox_ready()

    @asynccontextmanager
    async def _invocation_scope(self, event_callback=None, *, checkpoint_recipient=None):
        """串行化调用，并在任务取消时恢复完整的会话消息检查点。"""
        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(self)
        self._raise_if_checkpoint_stopping()
        async with self._invocation_lock_scope():
            async with self._locked_invocation_scope(event_callback, checkpoint_recipient=checkpoint_recipient) as events:
                yield events

    @asynccontextmanager
    async def _locked_invocation_scope(self, event_callback=None, *, checkpoint_recipient=None):
        from src.core.session_fingerprint import bind_session_fingerprint

        self._raise_if_checkpoint_stopping()
        delegated = self.runtime_kind != "native"
        if delegated:
            from src.session_runtime.deactivation import require_open_turn
            await require_open_turn(self, event_callback)
        elif self._termination_requested:
            raise RuntimeError(f"Session {self.session_id} 已终止，无法继续执行")

        if not await self._prepare_merge_turn():
            from src.agent.checkpoint_storage import CheckpointUnavailableError
            raise CheckpointUnavailableError("上一轮并入的会话间消息还在对账")
        self._refresh_invocation_checkpoint()
        from src.agent.checkpoint_native_turns import requested_recipient, turn_recipient
        self._invocation_recipient = requested_recipient(self, checkpoint_recipient or turn_recipient(self))
        self._abort_requested = False
        self._abort_event.clear()
        from src.agent.session_turn_notice import reset_turn_notice_state
        reset_turn_notice_state(self)
        # 每次模型调用都会等它。换新的而不是 clear()，避免绑在上一轮的事件循环上。
        self._model_wait_abort_event = asyncio.Event()
        self._turn_deferred_input_question = None
        self._turn_proposal_count = 0
        self._turn_wrap_up_recap = None
        self._turn_failure_tool_started = False
        self._turn_interrupted = False
        self._turn_outcome = {"rolled_back": False}
        self._resumed_checkpoint_turn_id = None
        self._invocation_active = True
        turn_activity.invocation_started(self)
        self._invocation_task = asyncio.current_task()
        self._invocation_done.clear()
        self._begin_checkpoint_run()
        self._begin_input_scope()
        from src.agent.invocation_events import InvocationEvents
        events = InvocationEvents(event_callback, delegated=delegated) if event_callback else None
        try:
            with bind_session_fingerprint(self.session_id, self.created_at):
                yield events
        except asyncio.CancelledError:
            self._follow_up_call_failed = True
            self._close_follow_up_receipt()
            if events:
                events.outcome = "cancelled"
            queued_input = self._starting_follow_up is not None
            if queued_input:
                await settle_checkpoint_cleanup(self._settle_starting_follow_up())
            rejected_input = ((queued_input and self._invocation_input_entry is None)
                              or self._follow_up_reconciling or self._merge_reconciling or self._reject_preparing_input())
            from src.agent.session_held import mark_turn_rolled_back, note_shutdown_interrupt
            if rejected_input and not (self._follow_up_reconciling or self._merge_reconciling):
                mark_turn_rolled_back(self)
            if not self.checkpoint_stopping and not rejected_input:
                if not await self._preserve_cancelled_checkpoint():
                    mark_turn_rolled_back(self)
                    self._restore_invocation_checkpoint()
                    await self.abandon_checkpoint()
                elif self.current_input_not_received_error() is not None:
                    mark_turn_rolled_back(self)
                if self._abort_requested and not self._termination_requested:
                    self.status = "running" if self.session_type == "main" else "completed"
            else:
                if self._abort_requested and not self._termination_requested:
                    self.status = "running" if self.session_type == "main" else "completed"
                else:
                    self.status = "running" if self._supports_interactive_main_recovery() else "error"
            self._current_event_callback = None
            self.updated_at = datetime.now(timezone.utc).isoformat()
            note_shutdown_interrupt(self)
            try:
                await asyncio.shield(self.async_save())
            except Exception:
                self._logger.warning("取消调用后保存会话检查点失败", exc_info=True)
            raise
        except Exception as error:
            self._follow_up_call_failed = True
            self._close_follow_up_receipt()
            await self._settle_starting_follow_up()
            if self._reject_preparing_input():
                if self._abort_requested:
                    from src.agent.session_held import mark_turn_rolled_back
                    mark_turn_rolled_back(self)
                rejected = InputNotReceivedError(self._invocation_input_entry["id"])
                message = self._record_terminal_error(rejected)
                self.status = "running" if self._supports_interactive_main_recovery() else "error"
                self._handled_invocation_error = rejected
                if events:
                    events.outcome = "failed"
                    await events(self._terminal_error_event(message, message_id=rejected.message_id))
                raise rejected from error
            if events:
                events.fail(error)
                if (getattr(self, "_handled_invocation_error", None) is not error
                        and self.status != "error" and self._current_event_callback is events):
                    # Preparation/callback failures can precede the graph's try.
                    message = self._record_terminal_error(error)
                    self.status = (
                        "running"
                        if self._supports_interactive_main_recovery()
                        else ("completed" if self._abort_requested and not self._termination_requested and self.session_type == "sub" else "error")
                    )
                    await self._rollback_on_error(sanitize_pairs=True)
                    await self._record_turn_failure(error)
                    await events(self._terminal_error_event(
                        message, session_status=self.status, **self._turn_failure_event_fields(),
                    ))
            if delegated:
                # 关停会先封住 CLI 宿主，运行中的一轮以异常结束，不走取消路径。
                from src.agent.session_held import note_shutdown_interrupt
                from src.session_runtime.errors import RuntimeUnavailableError
                if isinstance(error, RuntimeUnavailableError):
                    note_shutdown_interrupt(self)
            raise
        finally:
            if getattr(self, "_checkpoint_run", None) is not None:
                await settle_checkpoint_cleanup(self._finish_checkpoint_invocation(events))
            else:
                await self._finish_checkpoint_invocation(events)

    def _refresh_invocation_checkpoint(self) -> None:
        self._invocation_checkpoint = {
            "record": deepcopy(self.record),
            "lc_messages": list(self.lc_messages),
            "context": deepcopy(self.context),
            "status": self.status,
            "last_error": deepcopy(self.last_error),
        }

    def _restore_invocation_checkpoint(self) -> None:
        checkpoint = self._invocation_checkpoint
        if checkpoint is None:
            return
        self.record = deepcopy(checkpoint["record"])
        self.lc_messages = list(checkpoint["lc_messages"])
        self.context = deepcopy(checkpoint["context"])
        if "status" in checkpoint:
            self.status = checkpoint["status"]
        if "last_error" in checkpoint:
            self.last_error = deepcopy(checkpoint["last_error"])

    async def _process_message(self, msg: SessionMessage) -> str:

        """处理单条 inbox 消息：构造 HumanMessage 并 invoke graph。"""

        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(self)
        if self.runtime_kind == "native" and self.compiled_graph is None:

            raise RuntimeError(f"Session {self.session_id} 的 Graph 未初始化")

        assert_branch_entry(self)
        self._raise_if_checkpoint_stopping()

        from src.agent.checkpoint_native_turns import requested_recipient
        recipient = requested_recipient(self, msg.checkpoint_recipient)
        error = None
        deferred = False
        generation = self._inbox_generation
        self._inbox_waiting_message = msg
        try:
            async with self._invocation_lock_scope():
                if not msg.merged and generation == self._inbox_generation:
                    # 期间仍算等待：stop_session 能清掉触发这一轮的消息。
                    await self._deliver_held_to_delegate()
                self._inbox_waiting_message = None
                if msg.merged or generation != self._inbox_generation:
                    # 等锁期间已并入别的回合，或被 stop_session 清掉。不能再执行，也不能放回队列。
                    deferred = True
                    return ""
                if self._inbox_block_reason() is not None:
                    deferred = True
                    raise _InboxDeferred()
                if not await self._prepare_merge_turn():
                    deferred = True
                    raise _InboxDeferred()
                from src.agent.session_held import agent_turn_input
                self._turn_agent_input = agent_turn_input(msg)
                async with self._locked_invocation_scope(msg.event_callback, checkpoint_recipient=recipient) as callback:
                    return await self._invoke_graph(
                        content=msg.content,
                        event_callback=callback,
                        max_rounds=msg.max_rounds,
                        source=msg.source,
                        source_name=msg.source_name,
                        agent_source=msg.agent_source,
                    )
        except _InboxDeferred:
            raise
        except BaseException as exc:
            error = exc
            raise
        finally:
            if self._inbox_waiting_message is msg:
                self._inbox_waiting_message = None
            self._turn_agent_input = None
            if not deferred and recipient["kind"] == "workflow":
                from src.workflow.checkpoint_results import notify_auto_completion
                notify_auto_completion(self, exception=error)


