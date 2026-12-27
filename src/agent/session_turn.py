"""从 session.py 移出的入队、发送、重试、中止和手动压缩。"""
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
from typing import Awaitable, Callable

from src.agent.session_message import SessionMessage
from src.agent.session_title import start_naming
from src.agent.tool_resume import blocks_new_user_message
from src.core.message_attachments import retain_message_attachments


class SessionTurnMixin:
    # ============================================================

    # 消息入队接口

    # ============================================================



    async def enqueue(

        self,

        content: str,

        priority: int = 0,

        source: str = "human",

        source_name: str = "",

        event_callback: Callable[[dict], Awaitable[None]] | None = None,

        max_rounds: int | None = None,

        wait_reply: bool = False,
        checkpoint_recipient: dict | None = None,
        agent_source: dict | None = None,
        mergeable: bool = False,

    ) -> str | None:

        """向 inbox 投递消息。



        Args:

            content: 消息文本

            priority: 优先级（0=人类, 1=agent, 2=system）

            source: 来源标识

            source_name: OpenAI name 字段

            event_callback: 流式事件回调

            max_rounds: 最大工具调用轮次

            wait_reply: 是否等待处理完成并返回回复



        Returns:

            wait_reply=True 时返回 assistant 回复文本，否则返回 None

        """

        from src.agent.checkpoint_branch_access import assert_branch_entry
        from src.session_runtime.activation import prepare_turn_entry
        assert_branch_entry(self)
        self._raise_if_checkpoint_stopping()
        self = await prepare_turn_entry(self, queued=True)
        manager = getattr(self, "_checkpoint_manager", None)
        if self.runtime_kind == "native" and (
            self._native_inbox_closed or self.termination_requested
            or getattr(manager, "_runtime_shutting_down", False)
        ):
            from src.session_runtime.errors import RuntimeUnavailableError
            raise RuntimeUnavailableError("会话消息消费循环已停止")
        from src.agent.checkpoint_native_turns import requested_recipient
        checkpoint_recipient = requested_recipient(self, checkpoint_recipient)
        from src.core.user_input_manager import resolve_user_input_manager
        content = await resolve_user_input_manager(self).consume_human_message(
            self, content, source=source,
        )
        future = asyncio.get_running_loop().create_future() if wait_reply else None

        msg = SessionMessage(

            priority=priority,

            content=content,

            source=source,

            source_name=source_name,

            event_callback=event_callback or self._default_event_callback,

            max_rounds=max_rounds,

            result_future=future,
            checkpoint_recipient=checkpoint_recipient,
            agent_source=agent_source,
            mergeable=mergeable,

        )

        await self.inbox.put(msg)

        self._logger.debug(f"消息已入队: priority={priority}, source={source}, len={len(content)}")



        if future:

            return await future

        return None



    # ============================================================

    # 兼容接口（保留 send_message 供直接调用场景使用）

    # ============================================================



    async def send_message(

        self,

        content: str,

        event_callback: Callable[[dict], Awaitable[None]] | None = None,

        max_rounds: int | None = None,

        source: str = "human",

        source_name: str = "",

        attachments: list[dict[str, str]] | None = None,

        checkpoint_recipient: dict | None = None,

    ) -> str:

        """

        直接发送消息（不经过 inbox 队列）。



        适用于调用方自行管理并发控制的场景（如 ws_handlers 的同步等待、

        子会话的 _auto_first_message）。



        新增 source/source_name 参数用于消息来源标识。

        """

        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(self)
        from src.session_runtime.activation import prepare_turn_entry
        self = await prepare_turn_entry(self)
        self._require_graph_for_send()
        self._raise_if_checkpoint_stopping()
        assert_branch_entry(self)
        async with self._invocation_lock_scope():
            return await self._send_message_locked(
                content, event_callback, max_rounds, source, source_name, attachments,
                checkpoint_recipient,
            )

    def _require_graph_for_send(self):
        if self.compiled_graph is None:
            raise RuntimeError(f"Session {self.session_id} 的 Graph 未初始化，请先调用 setup_graph()")

    async def _send_message_locked(
        self, content, event_callback=None, max_rounds=None, source="human",
        source_name="", attachments=None, checkpoint_recipient=None,
    ):
        """Send with the caller already owning the invocation lock."""
        if blocks_new_user_message(self):
            raise RuntimeError("Session 正在等待外部工具结果，不能追加新消息")
        from src.core.user_input_manager import resolve_user_input_manager
        content = await resolve_user_input_manager(self).consume_human_message(
            self, content, source=source,
        )

        callback = event_callback or self._default_event_callback
        from src.agent.checkpoint_native_turns import requested_recipient
        await self._deliver_held_to_delegate()
        async with self._locked_invocation_scope(
            callback, checkpoint_recipient=requested_recipient(self, checkpoint_recipient),
        ) as callback:
            if source == "human":
                start_naming(self, content, attachments)
            return await self._invoke_graph(content, callback, max_rounds, source, source_name, attachments)

    async def retry_failed_turn(
        self,
        failure_id: str,
        event_callback: Callable[[dict], Awaitable[None]] | None = None,
    ) -> str:
        """Explicitly retry the latest safe failed turn of an interactive Main."""
        from src.session_runtime.activation import prepare_turn_entry
        self = await prepare_turn_entry(self)
        if not self._supports_interactive_main_recovery():
            raise RuntimeError("仅交互式 Main 会话支持重试本轮")
        if self.compiled_graph is None:
            raise RuntimeError(f"Session {self.session_id} 的 Graph 未初始化")

        callback = event_callback or self._default_event_callback
        async with self._invocation_scope(callback) as callback:
            failed_turn = deepcopy(self.failed_turn)
            if not failed_turn:
                raise ValueError("当前没有可重试的失败轮次")
            if failed_turn.get("failure_id") != failure_id:
                raise ValueError("失败轮次已更新，请刷新会话后重试")
            if failed_turn.get("retryable") is not True:
                block_reason = failed_turn.get("retry_block_reason")
                if block_reason == "tool_started":
                    raise ValueError("本轮已启动工具，为避免重复副作用，不能直接重试")
                if block_reason == "permanent_error":
                    raise ValueError("这个错误重试不会恢复，请换模型或检查账号后再发送")
                raise ValueError("本轮重试状态未确认，为避免重复执行，不能直接重试")

            content = failed_turn.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("失败轮次缺少可重试的用户消息")
            attachments = failed_turn.get("attachments")
            if not isinstance(attachments, list):
                attachments = []
            max_rounds = failed_turn.get("max_rounds")
            if not isinstance(max_rounds, int):
                max_rounds = None
            attempt_count = failed_turn.get("attempt_count")
            if not isinstance(attempt_count, int) or attempt_count < 1:
                attempt_count = 1

            # Fail closed across a process crash between the retry click and
            # the next terminal event. A cold restore must never expose the
            # previous retry token again when a tool may already have run.
            self.failed_turn = {
                **failed_turn,
                "retryable": False,
                "retry_block_reason": "retry_in_progress",
            }
            self.updated_at = datetime.now(timezone.utc).isoformat()
            await self.async_save(force=True)

            follow_up_ids = self._failed_steer_follow_up_ids
            retry_steers = [
                self._merged_input(entry) if str(entry.get("source") or "").startswith("agent:")
                else self._steer_input({**entry, "id": follow_up_ids.get(entry["message_id"])})
                for entry in failed_turn.get("steers", [])
            ]
            self._retry_steers = retry_steers
            self._retrying_failure_id = failure_id
            try:
                return await self._invoke_graph(
                    content=content,
                    event_callback=callback,
                    max_rounds=max_rounds,
                    source="human",
                    source_name="",
                    attachments=deepcopy(attachments),
                    retry_attempt_count=attempt_count + 1,
                    retry_steers=retry_steers,
                )
            finally:
                self._retry_steers = []
                self._retrying_failure_id = None
                self._retry_record_baseline = None



    async def abort(self) -> dict:
        """
        请求中止当前流式输出。

        设置 _abort_requested 标志位，_invoke_graph 中的 astream_events
        循环会在每次迭代后检查此标志并提前退出。正在等模型回复时没有事件，
        由 _model_wait_abort_event 直接打断这次等待。
        """
        self._abort_requested = True
        self._abort_event.set()
        self._model_wait_abort_event.set()
        self._close_follow_up_receipt()
        if self._delegate_host is not None and self.invocation_active:
            await self._delegate_host.interrupt()
        self._logger.info(f"会话 {self.session_id} 已请求中止")
        return {"success": True, "message": f"会话 {self.session_id} 已请求中止"}

    async def edit_message_and_resend(
        self,
        message_id: str,
        new_content: str,
        event_callback: Callable[[dict], Awaitable[None]] | None = None,
    ) -> str:
        """Commit the same-session rewind before creating the next invocation baseline."""
        from src.session_runtime.availability import check_saved_native_model

        async with self._rewind_scope(message_id) as (target, index):
            check_saved_native_model(self)
            if self.compiled_graph is None or self.termination_requested:
                from src.session_runtime.errors import RuntimeUnavailableError
                raise RuntimeUnavailableError("会话当前无法发送消息")
            attachments = retain_message_attachments(
                target.get("attachments"), new_content, workspace_path=self.workspace_path,
            )
            await self._commit_rewind(target, index)
            callback = event_callback or self._default_event_callback
            async with self._locked_invocation_scope(callback) as events:
                return await self._invoke_graph(
                    new_content, events, max_rounds=None,
                    attachments=attachments,
                )

    async def compress(self) -> dict:
        """
        手动触发上下文压缩。

        仅在会话非 streaming 状态时执行，使用 _invoke_lock 保护
        防止与 send_message 并发冲突。
        
        手动压缩强制执行 FullCompact 策略，不受阈值限制。
        """
        from src.session_runtime.availability import operation_failure
        failure = operation_failure(self, "CLI 会话尚未挂接，无法压缩")
        if failure is not None:
            return failure
        if self.status == "streaming":
            return {"success": False, "message": "会话正在流式输出中，无法压缩"}
        if self.runtime_kind != "native":
            return {"success": False, "message": "CLI 委托运行时会话的上下文由 CLI 持有，不支持压缩"}
        if self.disable_compression:
            return {"success": False, "message": "该会话已关闭压缩"}

        async with self._invocation_scope():
            await self._check_and_compress_messages(force_full=True)
            self._logger.info(f"会话 {self.session_id} 手动压缩完成")
            return {"success": True, "message": "压缩完成"}
