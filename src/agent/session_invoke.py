"""从 session.py 移出的事件发送和一轮 graph 调用入口。"""
import asyncio
import uuid
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from langchain_core.messages import HumanMessage, ToolMessage

import src.config as config
from src.agent.message_context import compose_user_model_content
from src.agent.session_checkpoint import checkpoint_enabled, checkpoint_graph_recursion_limit
from src.agent.session_merge import steer_source_fields
from src.agent.session_errors import keeps_running_after_recoverable_interrupt
from src.core.model_call_metering import bind_model_usage_observer
from src.core.provider_errors import is_permanent_provider_error
from src.core.turn_inputs import is_steer_entry
from src.core.utils import _sanitize_tool_pairs, is_visible_to_frontend, trim_langchain_messages

_PERMANENT_FAILURE_ERROR_CODES = frozenset(
    {
        "model_unavailable",
        "bad_request",
        "quota_exhausted",
        "authentication_failed",
        "provider_model_unavailable",
        "provider_bad_request",
        "provider_quota_exhausted",
        "provider_auth_failed",
        "provider_permission_denied",
    }
)
_MAX_FAILED_TURNS = 20


def _last_visible_message_id(record: list[dict[str, Any]]) -> str | None:
    for entry in reversed(record):
        if isinstance(entry, dict) and is_visible_to_frontend(entry):
            message_id = entry.get("id")
            if isinstance(message_id, str) and message_id:
                return message_id
            return None
    return None


def _failed_turn_history_error(error: Any) -> dict[str, str | None] | None:
    if not isinstance(error, dict):
        return None
    return {
        "code": error["code"] if isinstance(error.get("code"), str) else None,
        "message": error["message"] if isinstance(error.get("message"), str) else None,
        "occurred_at": error["occurred_at"] if isinstance(error.get("occurred_at"), str) else None,
    }


def _build_failed_turn_history_entry(
    failed_turn: dict[str, Any],
    *,
    after_message_id: str | None,
    failed_at: str,
) -> dict[str, Any]:
    return {
        "failure_id": failed_turn["failure_id"],
        "after_message_id": after_message_id,
        "content": failed_turn["content"],
        "attachments": deepcopy(failed_turn.get("attachments") or []),
        "steers": deepcopy(failed_turn.get("steers") or []),
        "error": _failed_turn_history_error(failed_turn.get("error")),
        "failed_at": failed_at,
        **({"agent_source": deepcopy(failed_turn["agent_source"])} if "agent_source" in failed_turn else {}),
    }


class SessionInvokeMixin:
    async def _emit_event(self, event: dict, await_send: bool = False):
        """同步推送事件（直接 await 回调，不创建 Task）。

        事件回调内部通过 EventBus 队列投递（put_nowait），
        整个链路没有实际 I/O，直接 await 不会阻塞事件循环。
        """
        cb = self._current_event_callback
        if not cb:
            return

        await cb(event)

    async def _finish_tool_run(
        self,
        *,
        event_callback: Callable[[dict], Awaitable[None]] | None,
        tool_name: str,
        result: str,
        run_id: str,
        tool_status: str,
        tool_call_id: str,
    ) -> None:
        """Emit and persist one terminal tool event through the shared protocol."""
        if event_callback:
            await self._emit_event({
                "type": "tool_end",
                "session_id": self.session_id,
                "name": tool_name,
                "result": result[:2000],
                "run_id": run_id,
                "status": tool_status,
            })
        tool_msg = ToolMessage(
            content=result,
            tool_call_id=tool_call_id,
            status="error" if tool_status in {"failed", "cancelled"} else "success",
            additional_kwargs={"tool_status": tool_status},
        )
        await self._append_to_record(tool_msg)
        self._sync_context_snapshot()
        self.updated_at = datetime.now(timezone.utc).isoformat()
        await self.async_save()

    def _visible_record(self) -> list[dict]:
        """Return an isolated authoritative history for terminal events."""
        return [
            deepcopy(message)
            for message in self.record
            if is_visible_to_frontend(message)
        ]

    async def _finish_pre_stream_abort(self, phase: str) -> str:
        """Rollback a preparation-stage abort without creating a stream lifecycle."""
        self._logger.info(f"会话 {self.session_id} 在{phase}被手动中止")
        self.status = "running" if self.session_type == "main" else "completed"
        await self._rollback_on_error()
        self._current_event_callback = None
        return self.get_last_assistant_message()

    def _supports_interactive_main_recovery(self) -> bool:
        return self.session_type == "main" and self.runtime_scope == "interactive"

    def _keeps_running_after_recoverable_interrupt(self) -> bool:
        return keeps_running_after_recoverable_interrupt(
            session_type=self.session_type,
            runtime_scope=self.runtime_scope,
        )

    async def _invoke_graph(
        self,
        content: str,
        event_callback: Callable[[dict], Awaitable[None]] | None,
        max_rounds: int | None,
        source: str = "human",
        source_name: str = "",
        attachments: list[dict[str, str]] | None = None,
        retry_attempt_count: int = 1,
        retry_steers: list[HumanMessage] | None = None,
        agent_source: dict | None = None,
    ) -> str:
        """Run one turn and recover interactive Main to its stable checkpoint."""
        observer_token = bind_model_usage_observer(self._record_direct_model_attempt)
        try:
            return await self._invoke_graph_with_recovery(
                content,
                event_callback,
                max_rounds,
                source,
                source_name,
                attachments,
                retry_attempt_count,
                retry_steers,
                agent_source,
            )
        finally:
            self._usage_rows_awaiting_output.clear()
            import src.agent.session as session_module
            session_module.reset_model_usage_observer(observer_token)

    async def _invoke_graph_with_recovery(

        self,

        content: str,

        event_callback: Callable[[dict], Awaitable[None]] | None,

        max_rounds: int | None,

        source: str = "human",

        source_name: str = "",

        attachments: list[dict[str, str]] | None = None,

        retry_attempt_count: int = 1,
        retry_steers: list[HumanMessage] | None = None,
        agent_source: dict | None = None,

    ) -> str:
        """Run one turn and recover interactive Main to its stable checkpoint."""
        if (checkpoint_enabled(self) and self._checkpoint_graph_builder is not None) or not self._supports_interactive_main_recovery():
            return await self._invoke_graph_once(
                content,
                event_callback,
                max_rounds,
                source,
                source_name,
                attachments,
                agent_source=agent_source,
            )

        record_checkpoint = deepcopy(self.record)
        lc_checkpoint = list(self.lc_messages)
        context_checkpoint = deepcopy(self.context)
        previous_failed_turn = self.failed_turn
        self.failed_turn = None
        self._active_turn_tool_started = False
        self._handled_invocation_error = None
        is_retry_turn = (
            isinstance(previous_failed_turn, dict)
            and retry_attempt_count > 1
            and isinstance(previous_failed_turn.get("failure_id"), str)
            and bool(previous_failed_turn.get("failure_id"))
        )
        retrying_failure_id = (
            previous_failed_turn["failure_id"] if is_retry_turn else None
        )
        invoke_callback = event_callback
        invocation_events = None
        if retrying_failure_id is not None:
            self._retrying_failure_id = retrying_failure_id
            self._retry_record_baseline = len(record_checkpoint)
            from src.agent.invocation_events import InvocationEvents

            if isinstance(event_callback, InvocationEvents):
                invocation_events = event_callback
                invocation_events.retrying_failure_id = retrying_failure_id
            elif event_callback is not None:
                async def _retry_stream_start_callback(event: dict) -> None:
                    if event.get("type") == "stream_start" and "retrying_failure_id" not in event:
                        event = {**event, "retrying_failure_id": retrying_failure_id}
                    await event_callback(event)

                invoke_callback = _retry_stream_start_callback

        try:
            result = await self._invoke_graph_once(
                content,
                invoke_callback,
                max_rounds,
                source,
                source_name,
                attachments,
                agent_source=agent_source,
            )
        except Exception as error:
            if self._starting_follow_up is not None:
                raise
            provider_turn = {}
            if self.runtime_kind != "native":
                # 用户消息即将回滚，先把厂商轮次 ID 转入失败记录。
                from src.session_runtime.host import provider_turn_metadata
                turn_start = len(record_checkpoint)
                current = self.record[turn_start] if turn_start < len(self.record) else None
                provider_turn = provider_turn_metadata(
                    current, previous_failed_turn if retry_attempt_count > 1 else None,
                )
            previous_ids = {entry.get("id") for entry in record_checkpoint}
            taken_ids = {item["message_id"] for item in [*self.follow_ups_taken, *self.merged_taken]}
            steers = {message.id: self._checkpoint_record_entry(message) for message in retry_steers or []}
            excluded = previous_ids | taken_ids
            steers.update((entry["id"], entry) for entry in self.record if is_steer_entry(entry)
                          and entry["id"] not in excluded)
            self._failed_steer_follow_up_ids = {mid: entry["follow_up_id"] for mid, entry in steers.items()
                                               if isinstance(entry.get("follow_up_id"), str)}
            self.record = record_checkpoint
            self.lc_messages = lc_checkpoint
            self.context = context_checkpoint
            error_message = self._record_terminal_error(error)
            last_error_code = (
                self.last_error.get("code")
                if isinstance(self.last_error, dict)
                else None
            )
            last_provider_code = (
                self.last_error.get("provider_error_code")
                if isinstance(self.last_error, dict)
                else None
            )
            is_permanent_failure = (
                is_permanent_provider_error(error)
                or last_error_code in _PERMANENT_FAILURE_ERROR_CODES
                or last_provider_code in _PERMANENT_FAILURE_ERROR_CODES
            )
            retry_block_reason = None
            if self._active_turn_tool_started:
                retry_block_reason = "tool_started"
            elif is_permanent_failure:
                retry_block_reason = "permanent_error"
            elif source != "human":
                retry_block_reason = "non_user_invocation"
            retryable = retry_block_reason is None
            self.failed_turn = {
                "failure_id": uuid.uuid4().hex,
                "content": content,
                "attachments": deepcopy(attachments or []),
                "source": source,
                "source_name": source_name,
                "max_rounds": max_rounds,
                "retryable": retryable,
                "retry_block_reason": retry_block_reason,
                "tool_started": self._active_turn_tool_started,
                "attempt_count": max(1, retry_attempt_count),
                "model_id": self.model_id,
                "error": deepcopy(self.last_error),
                **provider_turn,
                **({"agent_source": deepcopy(agent_source)} if isinstance(agent_source, dict) else {}),
            }
            if steers:
                self.failed_turn["steers"] = [
                    {"message_id": message_id, "content": entry["content"],
                     "attachments": deepcopy(entry.get("attachments", [])), **steer_source_fields(entry)}
                    for message_id, entry in steers.items()
                ]
            failed_at = datetime.now(timezone.utc).isoformat()
            history_entry = _build_failed_turn_history_entry(
                self.failed_turn,
                after_message_id=_last_visible_message_id(record_checkpoint),
                failed_at=failed_at,
            )
            if retrying_failure_id is not None:
                replaced = False
                updated_history: list[dict[str, Any]] = []
                for item in self.failed_turns:
                    if not replaced and item.get("failure_id") == retrying_failure_id:
                        updated_history.append(history_entry)
                        replaced = True
                    else:
                        updated_history.append(item)
                if not replaced:
                    updated_history.append(history_entry)
                self.failed_turns = updated_history[-_MAX_FAILED_TURNS:]
            else:
                self.failed_turns = [*self.failed_turns, history_entry][-_MAX_FAILED_TURNS:]
            self.status = "running"
            self._current_event_callback = None
            self._handled_invocation_error = error
            self.updated_at = failed_at
            await self.async_save(force=True)

            if event_callback:
                try:
                    await event_callback(self._terminal_error_event(
                        error_message,
                        session_status=self.status,
                        last_error=deepcopy(self.last_error),
                        failed_turn=deepcopy(self.failed_turn),
                        failed_turns=deepcopy(self.failed_turns),
                    ))
                except Exception:
                    pass
            raise
        else:
            self.failed_turn = None
            self.last_error = None
            if retrying_failure_id is not None and len(self.record) > len(record_checkpoint):
                self.failed_turns = [
                    item for item in self.failed_turns
                    if item.get("failure_id") != retrying_failure_id
                ]
            if previous_failed_turn is not None:
                self.updated_at = datetime.now(timezone.utc).isoformat()
                await self.async_save(force=True)
            return result
        finally:
            self._active_turn_tool_started = False
            if retrying_failure_id is not None:
                self._retrying_failure_id = None
                self._retry_record_baseline = None
            if invocation_events is not None:
                invocation_events.retrying_failure_id = None

    def remember_creation_max_turns(self, max_turns: int) -> None:
        """记住创建这个会话时的 max_turns。

        值只留在内存里。会话文件不增加字段，已有文件也不改变格式。
        """
        if isinstance(max_turns, int) and not isinstance(max_turns, bool):
            self._creation_max_turns = max_turns

    def _resolve_tool_rounds(self, max_rounds: int | None) -> int:
        """决定这一轮工具调用上限。

        调用方传入的 max_rounds 优先。没有传入时，使用创建时记住的
        max_turns。没有这份内存记录时，仍读取当前 Agent 定义；定义不存在
        时使用 config.MAX_TOOL_ROUNDS。
        """
        if max_rounds is not None:
            return max_rounds
        if isinstance(self._creation_max_turns, int) and not isinstance(
            self._creation_max_turns, bool
        ):
            return self._creation_max_turns
        from src.agent.definition import get_agent_definition
        agent_def = get_agent_definition(self.agent_type)
        return agent_def.max_turns if agent_def else config.MAX_TOOL_ROUNDS

    async def _record_delegated_agent_source(self, content: str, agent_source: dict, record_before: int) -> None:
        """把来源写到委托运行时刚追加的用户条目上。宿主自己写记录，这里只补这个键。"""
        stamped = False
        for entry in reversed(self.record[record_before:]):
            if not isinstance(entry, dict):
                continue
            role = entry.get("type") or entry.get("role")
            if role == "user" and entry.get("content") == content:
                entry["agent_source"] = deepcopy(agent_source)
                stamped = True
                break
        if stamped:
            await self.async_save()

    async def _invoke_graph_once(

        self,

        content: str,

        event_callback: Callable[[dict], Awaitable[None]] | None,

        max_rounds: int | None,

        source: str = "human",

        source_name: str = "",

        attachments: list[dict[str, str]] | None = None,

        append_input: bool = True,
        resume_checkpoint: bool = False,
        checkpoint_resume_next: tuple[str, ...] | None = None,
        agent_source: dict | None = None,

    ) -> str:

        """内部：执行一轮 graph invoke。"""

        from src.agent.session_turn_notice import begin_turn_sources
        begin_turn_sources(self, agent_source, resumed=not append_input)

        if self.runtime_kind != "native":
            self._current_event_callback = event_callback
            if self._delegate_host is None:
                from src.session_runtime.errors import RuntimeUnavailableError
                raise RuntimeUnavailableError(self.runtime_deactivated_reason or "会话运行时尚未挂接")
            record_before = len(self.record)
            turn_error: BaseException | None = None
            try:
                result = await self._delegate_host.run_turn(
                    content, source=source, source_name=source_name, attachments=attachments,
                )
            except BaseException as exc:
                turn_error = exc
                raise
            finally:
                if isinstance(agent_source, dict):
                    try:
                        await self._record_delegated_agent_source(content, agent_source, record_before)
                    except Exception:
                        if turn_error is None:
                            raise
            return result

        self._begin_follow_up_turn()
        self._safety_diagnostic_request = None

        # ---- 非阻塞事件推送：fire-and-forget ----
        # 高并发时 event_callback 会经过 event_bus.emit 串行发送到所有 WS 客户端，
        # 如果 await 等待发送完成，LLM 流式输出速度会被 WS 发送速度制约。
        # 事件通过 EventBus 队列投递（put_nowait），不再需要 gather 等待
        self._current_event_callback = event_callback
        await self._ensure_checkpoint_graph()
        if await self.refresh_input_receipts(allow_active=True):
            await self.refresh_checkpoint_projection(allow_active=True)
            self._refresh_invocation_checkpoint()
        import src.agent.session as session_module
        graph_recursion_limit = session_module.LANGGRAPH_RECURSION_LIMIT
        if self._checkpoint_saver is not None:
            graph_recursion_limit = checkpoint_graph_recursion_limit(
                session_module.LANGGRAPH_RECURSION_LIMIT,
                resume_next=checkpoint_resume_next if resume_checkpoint else None,
            )
        if not resume_checkpoint and append_input:
            from src.agent.checkpoint_turns import before_new_turn
            await before_new_turn(self)

        self._logger.debug(
            "[SESSION] _invoke_graph 开始: session=%s, agent=%s, max_rounds=%s, source=%s",
            self.session_id, self.agent_type,
            max_rounds, source,
        )

        # 运行时上下文注入（工具通过 get_session_context() 读取）
        from src.session.context import set_session_context
        def on_node_complete(*args, **kwargs):
            if not self.checkpoint_stopping and self._on_node_complete is not None:
                return self._on_node_complete(*args, **kwargs)
        set_session_context(
            session=self,
            session_id=self.session_id,
            session_type=self.session_type,
            runtime_scope=self.runtime_scope,
            workspace_path=self.workspace_path or "",
            execution_target=self.execution_target,
            parent_id=self.parent_id,
            agent_type=self.agent_type,
            workflow_id=self.workflow_id or "",
            task_id=self.task_id or "",
            lifecycle_profile=self.lifecycle_profile,
            resource_owner=self.resource_owner,
            external_ref=self.external_ref,
            scope_hash=self.scope_hash,
            model_id=self.model_id,
            on_node_complete=(on_node_complete if self._invocation_recipient["kind"] == "workflow"
                              and self._on_node_complete is not None else None),
            on_reject_upstream=(self._on_reject_upstream if self._invocation_recipient["kind"] == "workflow" else None),
        )

        rounds = self._resolve_tool_rounds(max_rounds)

        input_entry = (await self._begin_input_receipt(
            content, source=source, source_name=source_name, attachments=attachments,
            agent_source=agent_source,
        )) if append_input else None



        # 构造 HumanMessage，附加 name 和 source 元数据

        msg_kwargs: dict[str, Any] = {}

        if source_name:

            msg_kwargs["name"] = source_name

        if source != "human":

            msg_kwargs["additional_kwargs"] = {"source": source}

        if isinstance(agent_source, dict):
            msg_kwargs.setdefault("additional_kwargs", {})["agent_source"] = deepcopy(agent_source)

        # 用户消息注入：仅影响入模内容；展示正文始终保留用户原话。
        _injection_content, injection_meta = session_module._build_injection_content() if append_input else ("", [])
        model_content = content
        if append_input:
            model_content = compose_user_model_content(
                content,
                injection_meta=injection_meta,
            )
            if injection_meta:
                if "additional_kwargs" not in msg_kwargs:
                    msg_kwargs["additional_kwargs"] = {}
                msg_kwargs["additional_kwargs"]["display_content"] = content
                msg_kwargs["additional_kwargs"]["injection_meta"] = deepcopy(
                    injection_meta
                )

        if append_input:
            if input_entry is not None:
                msg_kwargs.setdefault("additional_kwargs", {})["input_receipt"] = deepcopy(input_entry["input_receipt"])
                msg_kwargs["additional_kwargs"]["record_message_id"] = input_entry["id"]
                if attachments:
                    msg_kwargs["additional_kwargs"]["attachments"] = deepcopy(attachments)
            if self._starting_follow_up is not None:
                msg_kwargs["id"] = self._starting_follow_up["message_id"]
            human_msg = HumanMessage(content=model_content, **msg_kwargs)
            self.lc_messages.append(human_msg)

        # 序列化消息也附加 name/source

        add_extra = {}

        if source_name:

            add_extra["name"] = source_name

        if source != "human":

            add_extra["source"] = source

        if isinstance(agent_source, dict):
            add_extra["agent_source"] = deepcopy(agent_source)

        if attachments:

            add_extra["attachments"] = deepcopy(attachments)
        
        # 序列化消息也附加注入元信息
        if injection_meta:
            add_extra["injection_meta"] = injection_meta

        if append_input:
            if input_entry is None:
                item = self._starting_follow_up
                if item is not None:
                    add_extra["id"] = item["message_id"]
                input_entry = await self.add_message("user", content, **add_extra)
                if item is not None:
                    async with self._follow_up_lock:
                        await self._persist_and_publish_follow_ups()
            else:
                with self._follow_up_state_lock:
                    enriched_input = {**input_entry, **add_extra}
                    self.record = [enriched_input if entry is input_entry else entry for entry in self.record]
                    self._invocation_input_entry = input_entry = enriched_input

        if self._abort_requested:
            return await self._finish_pre_stream_abort("准备阶段")



        # 压缩检查（API调用前，先于截断执行）
        if append_input:
            await self._check_and_compress_messages()

        if self._abort_requested:
            return await self._finish_pre_stream_abort("压缩阶段")

        # 截断过长上下文（压缩后的兜底机制）。compressor 只能裁剪工具结果，
        # 不允许倒序丢弃历史，否则会形成递归压缩语义。关闭压缩的会话不截断，
        # 超过模型窗口时由 LLM 节点直接失败。
        if self.disable_compression and not resume_checkpoint:
            self.lc_messages = _sanitize_tool_pairs(list(self.lc_messages))
        elif self.agent_type != "compressor" and not resume_checkpoint:
            self.lc_messages = trim_langchain_messages(
                self.lc_messages,
                self._model_context_window(),
                model=self.model_id,
            )

        # 构建初始状态

        graph_message_start = len(self.lc_messages)
        initial_state = {

            "messages": list(self.lc_messages),

            "session_id": self.session_id,

            "status": "running",

            "remaining_rounds": rounds,

            "metadata": {
                "max_rounds": rounds,
                "model_id": self.model_id,
            },

            "agent_type": self.agent_type,

        }

        if resume_checkpoint:
            graph_message_start = len(self.lc_messages)
            initial_state = None
        else:
            initial_state = await self._prepare_checkpoint_input(initial_state)

        if self._abort_requested:
            return await self._finish_pre_stream_abort("流开始前")
        if self.checkpoint_stopping:
            raise asyncio.CancelledError



        return await self._invoke_graph_once_stream(
            event_callback=event_callback,
            source=source,
            resume_checkpoint=resume_checkpoint,
            graph_recursion_limit=graph_recursion_limit,
            rounds=rounds,
            input_entry=input_entry,
            human_msg=human_msg if append_input else None,
            initial_state=initial_state,
            graph_message_start=graph_message_start,
        )
