"""SessionManager 的会话消息发送与路由。"""
import logging
from typing import Awaitable, Callable

logger = logging.getLogger("src.agent.session_manager")


class SessionManagerRoutingMixin:
    # ============================================================
    # 统一消息发送入口
    # ============================================================

    async def send_message_to_session(
        self,
        session_id: str,
        message: str,
        event_callback: Callable[[dict], Awaitable[None]] | None = None,
        max_rounds: int | None = None,
    ) -> dict:
        """
        向任意会话发送消息（统一入口）。

        无论目标是 main session 还是 sub session，
        都通过 session.send_message() 走相同的 graph invoke 流程。

        Args:
            session_id: 目标会话 ID
            message: 消息内容
            event_callback: 可选的流式事件回调
            max_rounds: 可选的最大工具调用轮次

        Returns:
            {"success": bool, "message": str, "reply": str}
        """
        if not session_id:
            return {"success": False, "code": "session_required", "message": "请指定目标会话", "status_code": 400}
        session = self.sessions.get(session_id)
        if session is not None:
            session._raise_if_checkpoint_stopping()
        forked = await self.fork_workflow_message(session_id, message, max_rounds=max_rounds)
        if forked is not None:
            return forked
        try:
            async with self.session_runtime(session_id) as session:
                if not session:
                    return {"success": False, "message": f"未找到会话 {session_id}"}
                if session.compiled_graph is None:
                    return {"success": False, "message": f"会话 {session_id} 的 Graph 未初始化"}
                if session.status == "error":
                    return {"success": False, "message": f"会话 {session_id} 状态为 error，无法发送消息"}
                if session.status == "streaming":
                    return {"success": False, "message": f"会话 {session_id} 正在处理中，请稍后再试"}

                # 所有会话走同一事件回调协议。
                cb = event_callback or self._make_event_callback(session_id)
                reply = await session.send_message(
                    content=message,
                    event_callback=cb,
                    max_rounds=max_rounds,
                )
                return {"success": True, "message": "消息已处理", "reply": reply[:500]}
        except Exception as e:
            from src.extension_api import CliRuntimeError

            if isinstance(e, CliRuntimeError):
                from src.session_runtime.errors import session_runtime_failure

                return session_runtime_failure(e)
            if getattr(e, "code", None) == "input_not_received":
                logger.error("Session preparation rejected | session_id=%s | code=%s | message_id=%s",
                             session_id, e.code, e.message_id)
                raise
            logger.error(f"向会话 {session_id} 发送消息失败: {e}", exc_info=True)
            if getattr(e, "code", None) in {"checkpoint_unavailable", "checkpoint_stopping"}:
                raise
            return {"success": False, "message": f"消息处理失败: {str(e)}"}

    async def edit_message_to_session(
        self,
        session_id: str,
        message_id: str,
        new_content: str,
        event_callback: Callable[[dict], Awaitable[None]] | None = None,
    ) -> dict:
        """
        编辑会话中的指定消息并重新发送。

        Args:
            session_id: 目标会话 ID
            message_id: 要编辑的消息 ID（如 "msg_00003"）
            new_content: 编辑后的消息内容
            event_callback: 可选的流式事件回调

        Returns:
            {"success": bool, "message": str, "reply": str}
        """
        from src.agent.checkpoint_branches import CheckpointBranchError
        from src.session_runtime.availability import operation_failure

        session = self.get_session(session_id)
        if session is None:
            return {"success": False, "message": f"未找到会话 {session_id}"}
        failure = operation_failure(session, "CLI 会话尚未挂接，无法编辑消息")
        if failure is not None:
            return failure
        try:
            reply = await session.edit_message_and_resend(
                message_id, new_content, event_callback or self._make_event_callback(session_id),
            )
        except CheckpointBranchError as error:
            return {"success": False, "code": error.code, "message": str(error)}
        except Exception as error:
            logger.exception("编辑会话 %s 的消息 %s 失败", session_id, message_id)
            return {"success": False, "message": f"编辑消息失败: {error}"}
        return {"success": True, "message": "消息已编辑并重新处理", "reply": reply[:500] if reply else ""}

    # ============================================================
    # 统一消息路由
    # ============================================================

    def _format_agent_header(self, from_session_id: str, task: str = "") -> str:
        """使用可配置模板格式化 Agent 间消息标头。"""
        from src.config import AGENT_MESSAGE_HEADER
        session = self.sessions.get(from_session_id)
        task_info = f" | 任务: {task}" if task else ""
        return AGENT_MESSAGE_HEADER.format(
            source_type="会话",
            source_id=from_session_id,
            task_info=task_info,
        )

    def _is_ancestor_or_self(self, session_id: str, target_id: str) -> bool:
        """判断 target_id 是否位于 session_id 的父级链路上（含自身）。"""
        visited: set[str] = set()
        current: str | None = session_id
        while current and current not in visited:
            if current == target_id:
                return True
            visited.add(current)
            node = self.sessions.get(current) or self._session_catalog.get(current)
            if node is None:
                return False
            parent_id = getattr(node, "parent_id", None)
            if parent_id == target_id:
                return True
            current = parent_id
        return False

    def _is_direct_origin_pair(self, from_session_id: str, to_session_id: str) -> bool:
        """判断两个会话是否为直接发起方与被发起会话本身（不含其子代理或更远链路）。"""
        from_node = self.sessions.get(from_session_id) or self._get_session_metadata(from_session_id)
        if from_node is not None and getattr(from_node, "origin_session_id", None) == to_session_id:
            return True
        to_node = self.sessions.get(to_session_id) or self._get_session_metadata(to_session_id)
        if to_node is not None and getattr(to_node, "origin_session_id", None) == from_session_id:
            return True
        return False

    async def route_message(self, from_session_id: str, to_session_id: str, content: str) -> dict:
        """统一消息路由：将消息从 from_session 发送到 to_session。

        所有 session 平等对待，不做方向校验（Main/Sub 区分）。
        仅负责格式化消息头并入队到目标 session。

        Args:
            from_session_id: 发送方 session_id
            to_session_id: 接收方 session_id
            content: 消息内容

        Returns:
            {"success": bool, "message": str}
        """
        if not from_session_id or not to_session_id:
            return {"success": False, "code": "session_required", "message": "请指定发送方和目标会话"}
        from_session = self.sessions.get(from_session_id)
        if not from_session:
            return {"success": False, "message": f"未找到发送方会话 {from_session_id}"}

        can_activate_cold_main = (
            self._is_ancestor_or_self(from_session_id, to_session_id)
            or self._is_direct_origin_pair(from_session_id, to_session_id)
        )
        to_session = self.sessions.get(to_session_id)
        if to_session is None:
            if to_session_id not in self._storage_hold and can_activate_cold_main:
                await self.activate_main_session(to_session_id)
                to_session = self.sessions.get(to_session_id)
            if to_session is None:
                from src.session_runtime.activation import load_delegate_route_target
                to_session = load_delegate_route_target(self, to_session_id)
            if to_session is None:
                logger.info(
                    "消息路由丢弃：目标会话 %s 不存在或已删除 (from=%s)",
                    to_session_id,
                    from_session_id,
                )
                return {"success": False, "message": f"未找到目标会话 {to_session_id}"}
        elif (
            to_session_id in self._cold_session_lru
            and to_session.runtime_kind == "native"
            and to_session.compiled_graph is None
            and to_session.session_type == "main"
            and to_session.runtime_scope == "interactive"
            and not to_session.termination_requested
            and can_activate_cold_main
        ):
            if await self.activate_main_session(to_session_id):
                to_session = self.sessions.get(to_session_id) or to_session

        if to_session.runtime_kind == "native" and to_session.compiled_graph is None:
            return {"success": False, "message": f"目标会话 {to_session_id} 的 Graph 未初始化"}

        # Scope 隔离：校验两个 session 是否在同一棵委派树内，或为直接发起关系本身
        from_root = self._get_delegation_root(from_session_id)
        to_root = self._get_delegation_root(to_session_id)
        same_tree = from_root is not None and from_root == to_root
        if not same_tree and not self._is_direct_origin_pair(from_session_id, to_session_id):
            return {"success": False, "message": f"跨委派会话树通信不被允许 ({from_session_id[:8]} 与 {to_session_id[:8]} 不在同一棵树)"}

        # 格式化消息头 + 内容
        task = from_session.task_description[:100] if from_session.task_description else ""
        header = self._format_agent_header(from_session_id, task)
        full_content = f"{header}\n\n{content}"

        recipient = None
        if to_session.runtime_kind == "native" and all(
            getattr(to_session, key, "") for key in ("workflow_id", "task_id", "node_id")
        ):
            from src.workflow.checkpoint_results import workflow_state
            state = workflow_state(to_session)
            if state is None:
                return {"success": False, "message": "目标工作流会话没有匹配的 Task 节点"}
            recipient = {
                "kind": "workflow", "workflow_id": to_session.workflow_id,
                "task_id": to_session.task_id, "node_id": to_session.node_id,
                "attempt_count": state.attempt_count, "rejection_count": state.rejection_count,
            }

        # 入队到目标 session（按目标类型选择事件通道：main→chat，sub→events）
        from src.session_runtime.errors import RuntimeUnavailableError, session_runtime_failure
        try:
            await to_session.enqueue(
                content=full_content,
                priority=1,
                source=f"agent:{from_session_id}",
                source_name=f"agent_{from_session_id}",
                checkpoint_recipient=recipient,
                event_callback=(
                    self._make_main_auto_callback(to_session_id)
                    if to_session.session_type == "main"
                    else self._make_event_callback(to_session_id)
                ),
            )
        except RuntimeUnavailableError as error:
            return session_runtime_failure(error)

        logger.info(f"{from_session_id[:8]} -> {to_session_id[:8]}: {content[:80]}")
        return {"success": True, "message": f"消息已发送到会话 {to_session_id}"}

    # ============================================================
    # 废弃接口（保留兼容，内部转发到 route_message）
    # ============================================================

    async def send_to_sub(self, session_id: str, message: str) -> dict:
        """[废弃] 向子会话发送消息，请使用 route_message()。"""
        import warnings
        warnings.warn("send_to_sub is deprecated, use route_message() instead", DeprecationWarning, stacklevel=2)
        from src.session.context import get_session_context

        return await self.route_message(
            from_session_id=get_session_context().get("session_id") or "",
            to_session_id=session_id,
            content=message,
        )

    async def report_to_main(self, from_session_id: str, content: str, status: str = "progress") -> dict:
        """[废弃] 向主代理上报进展，请使用 route_message()。"""
        import warnings
        warnings.warn("report_to_main is deprecated, use route_message() instead", DeprecationWarning, stacklevel=2)
        sender = self.sessions.get(from_session_id)
        return await self.route_message(
            from_session_id=from_session_id,
            to_session_id=(sender.parent_id or "") if sender else "",
            content=content,
        )

    async def send_to_main(self, from_session_id: str, message: str) -> dict:
        """[废弃] 向主代理发送消息，请使用 route_message()。"""
        import warnings
        warnings.warn("send_to_main is deprecated, use route_message() instead", DeprecationWarning, stacklevel=2)
        sender = self.sessions.get(from_session_id)
        return await self.route_message(
            from_session_id=from_session_id,
            to_session_id=(sender.parent_id or "") if sender else "",
            content=message,
        )

    def _make_main_auto_callback(self, session_id: str) -> Callable[[dict], Awaitable[None]]:
        """为 Agent 间自动触发的 main session 对话创建事件回调。

        事件通过 event_bus 广播，前端能实时看到目标 main session 的自动回复。
        
        Args:
            session_id: 目标 main session ID
        """
        if not session_id:
            raise ValueError("请指定目标会话")
        target_session = self.sessions.get(session_id)

        async def callback(event: dict):
            from src.web.event_bus import event_bus
            event["session_id"] = session_id
            event_type = event.get("type", "")
            if event_type in {"stream_start", "stream_end", "error"}:
                self._signal_session_update(session_id)
            if event_type == "stream_end" and target_session:
                from src.agent.invocation_events import forward_stream_end
                await forward_stream_end(event_bus, session_id, target_session, event)
                return
            # 推送到 chat 通道（前端 chat WS 能收到）
            await event_bus.emit_chat(event)
            # 状态事件也推送到 events 通道
            if event_type == "stream_start":
                await event_bus.emit_event({
                    "type": "session_update", "action": "status_changed",
                    "session_id": session_id, "status": "streaming",
                })
        return callback
