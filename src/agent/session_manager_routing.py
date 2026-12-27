"""SessionManager 的会话消息发送与路由。"""
import logging
from typing import Awaitable, Callable

from src.agent.session_held import ROUTE_KIND_LABELS, agent_header
from src.agent.session_merge import merge_available

logger = logging.getLogger("src.agent.session_manager")

_ROUTE_DELIVERIES = frozenset({"auto", "queue"})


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

    def _route_node(self, session_id: str):
        """热会话优先，否则读目录里的冷会话。"""
        hot = self.sessions.get(session_id)
        if hot is not None:
            return hot
        getter = getattr(self, "_get_session_metadata", None)
        if getter is not None:
            return getter(session_id)
        catalog = getattr(self, "_session_catalog", None)
        if catalog is None:
            return None
        return catalog.get(session_id)

    def _route_parent_reaches(self, start_id: str, target_id: str) -> bool:
        """从 start_id 沿父会话往上走，是否能走到 target_id。不含起点自身。"""
        visited: set[str] = set()
        current: str | None = start_id
        while current and current not in visited:
            visited.add(current)
            node = self._route_node(current)
            if node is None:
                return False
            parent_id = getattr(node, "parent_id", None) or None
            if parent_id == target_id:
                return True
            current = parent_id
        return False

    def _route_origin(self, session_id: str) -> str | None:
        node = self._route_node(session_id)
        if node is None:
            return None
        origin = getattr(node, "origin_session_id", None)
        return origin or None

    def _route_relation(self, from_session_id: str, to_session_id: str) -> str:
        """接收方眼中的发送方关系。祖先关系优先于发起关系。"""
        if self._route_parent_reaches(from_session_id, to_session_id):
            return "子代理"
        if self._route_parent_reaches(to_session_id, from_session_id):
            return "父会话"
        if self._route_origin(from_session_id) == to_session_id:
            return "你发起的会话"
        if self._route_origin(to_session_id) == from_session_id:
            return "发起方"
        # 同一棵树里既不是祖先也不是发起关系的会话，标头只有这五个词，用同级子代理。
        return "同级子代理"

    def _route_title(self, session) -> str:
        """会话标题。没有标题时用任务描述前 30 字。"""
        for attr in ("custom_title", "auto_title"):
            value = getattr(session, attr, None)
            if isinstance(value, str) and value.strip():
                return value.strip()
        task = getattr(session, "task_description", None)
        if isinstance(task, str) and task.strip():
            return task.strip()[:30]
        return ""

    def _route_agent_header(self, from_session, from_session_id: str, to_session_id: str, kind: str) -> tuple[str, dict]:
        relation = self._route_relation(from_session_id, to_session_id)
        title = self._route_title(from_session)
        agent_source = {
            "session_id": from_session_id,
            "relation": relation,
            "title": title,
            "kind": kind,
        }
        return agent_header(agent_source, kind), agent_source

    def _route_target_busy(self, session) -> bool:
        if session._inbox_block_reason() is not None:
            return True
        if session.invocation_active:
            return True
        lock = getattr(session, "_invoke_lock", None)
        if lock is not None and lock.locked():
            return True
        if getattr(session, "_invoke_waiters", 0):
            return True
        if getattr(session, "status", None) == "streaming":
            return True
        inbox = getattr(session, "inbox", None)
        if inbox is not None and not inbox.empty():
            return True
        return False

    def _route_delivery_result(self, session, *, mergeable: bool = False) -> str:
        """started 表示对方空闲；merged 表示已排入对方当前回合；其余情况是 queued。"""
        if mergeable and session.merge_turn_open:
            return "merged"
        if self._route_target_busy(session):
            return "queued"
        if getattr(session, "runtime_kind", "native") == "native":
            consumer = getattr(session, "_consumer_task", None)
            if consumer is None or consumer.done():
                return "queued"
        return "started"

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

    async def _load_cold_sub_target(self, from_session_id: str, to_session_id: str) -> dict | None:
        """目标是可发消息范围内的冷原生子代理时先装载。返回错误，或返回 None 继续路由。"""
        from src.agent.session_cold_sub import activate_cold_sub, is_cold_native_sub

        if not is_cold_native_sub(self, to_session_id):
            return None
        root = self._get_delegation_root(from_session_id)
        same_tree = root is not None and root == self._get_delegation_root(to_session_id)
        if not same_tree and not self._is_direct_origin_pair(from_session_id, to_session_id):
            return {"success": False, "message": f"跨委派会话树通信不被允许 ({from_session_id[:8]} 与 {to_session_id[:8]} 不在同一棵树)"}
        return await activate_cold_sub(self, to_session_id)

    async def route_message(
        self,
        from_session_id: str,
        to_session_id: str,
        content: str,
        *,
        kind: str = "message",
        delivery: str = "auto",
    ) -> dict:
        """统一消息路由：将消息从 from_session 发送到 to_session。

        标头在这里生成。调用方传入的 content 是不带前缀的正文。
        delivery="auto" 时，对方在忙就在它下一次模型调用前并入当前回合；"queue" 排到本轮之后。
        CLI、工作流、定时任务和插件会话不支持并入，一律排队。

        Returns:
            成功时 {"success", "session_id", "delivery", "message"}；失败时带 code。
        """
        if not from_session_id or not to_session_id:
            return {"success": False, "code": "session_required", "message": "请指定发送方和目标会话"}
        if kind not in ROUTE_KIND_LABELS:
            return {"success": False, "code": "invalid_kind", "message": "不支持的消息类型"}
        if delivery not in _ROUTE_DELIVERIES:
            return {"success": False, "code": "invalid_delivery", "message": "不支持的投递方式"}
        from_session = self.sessions.get(from_session_id)
        if not from_session:
            return {"success": False, "message": f"未找到发送方会话 {from_session_id}"}

        cold_error = await self._load_cold_sub_target(from_session_id, to_session_id)
        if cold_error is not None:
            return cold_error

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
                if to_session_id not in self._storage_hold and self._route_node(to_session_id) is not None:
                    return {"success": False, "code": "runtime_unavailable",
                            "message": f"目标会话 {to_session_id} 当前无法装载，不能接收消息"}
                return {"success": False, "code": "session_not_found", "message": f"未找到目标会话 {to_session_id}"}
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
            return {"success": False, "code": "runtime_unavailable",
                    "message": f"目标会话 {to_session_id} 当前无法装载，不能接收消息"}

        # Scope 隔离：校验两个 session 是否在同一棵委派树内，或为直接发起关系本身
        from_root = self._get_delegation_root(from_session_id)
        to_root = self._get_delegation_root(to_session_id)
        same_tree = from_root is not None and from_root == to_root
        if not same_tree and not self._is_direct_origin_pair(from_session_id, to_session_id):
            return {"success": False, "message": f"跨委派会话树通信不被允许 ({from_session_id[:8]} 与 {to_session_id[:8]} 不在同一棵树)"}

        header, agent_source = self._route_agent_header(from_session, from_session_id, to_session_id, kind)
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

        mergeable = delivery == "auto" and recipient is None and merge_available(to_session)
        routed_delivery = self._route_delivery_result(to_session, mergeable=mergeable)

        # 入队到目标 session（按目标类型选择事件通道：main→chat，sub→events）
        from src.session_runtime.errors import RuntimeUnavailableError, session_runtime_failure
        try:
            await to_session.enqueue(
                content=full_content,
                priority=1,
                source=f"agent:{from_session_id}",
                source_name=f"agent_{from_session_id}",
                checkpoint_recipient=recipient,
                agent_source=agent_source,
                mergeable=mergeable,
                event_callback=(
                    self._make_main_auto_callback(to_session_id)
                    if to_session.session_type == "main"
                    else self._make_event_callback(to_session_id)
                ),
            )
        except RuntimeUnavailableError as error:
            return session_runtime_failure(error)

        logger.info(f"{from_session_id[:8]} -> {to_session_id[:8]}: {content[:80]}")
        return {
            "success": True,
            "session_id": to_session_id,
            "delivery": routed_delivery,
            "message": f"消息已发送到会话 {to_session_id}",
        }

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
