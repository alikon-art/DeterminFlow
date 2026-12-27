"""从 session.py 移出的一轮 graph 事件循环。原方法后半段保持原语句。"""
import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import ToolMessage
from langgraph.errors import GraphRecursionError
from openai import BadRequestError, ContentFilterFinishReasonError
from pydantic import ValidationError

from src.agent.input_receipt import unaccepted_input
from src.agent.session_errors import is_content_exists_risk_error
from src.agent.session_follow_ups import STEER_DELIVERY, STEER_SETTLEMENT
from src.agent.session_merge import MERGE_SETTLEMENT
from src.agent.session_tool_match import (
    _build_tool_call_slots,
    _resolve_pending_tool_run_id,
    _resolve_tool_start_slot,
)
from src.core.model_step_retry import (
    MODEL_RETRY,
    ModelRetryAborted,
    bind_model_retry_budget,
    build_model_retry_resumed_event,
    build_model_retry_wire_event,
    create_turn_retry_budget,
    is_model_retry_aborted,
    reset_model_retry_budget,
    should_enable_model_step_retry,
)
from src.core.task_execution_budget import note_stream_usage, stream_usage_metadata
from src.core.tool_errors import stopped_call_content
from src.core.tool_resolution import pending_tool_resolution_metadata
from src.core.turn_inputs import is_steer_message
from src.core.utils import _sanitize_tool_pairs, message_content_reasoning, message_content_text


class SessionInvokeStreamMixin:
    async def _invoke_graph_once_stream(
        self,
        *,
        event_callback,
        source,
        resume_checkpoint,
        graph_recursion_limit,
        rounds,
        input_entry,
        human_msg,
        initial_state,
        graph_message_start,
    ):
        import src.agent.session as session_module
        abort_triggered = False



        # A retained first input also participates in the prefix check.
        includes_input = bool(input_entry and self.lc_messages and self.lc_messages[-1] is human_msg)
        record_start_index = self.record.index(input_entry) if includes_input else len(self.record)

        # 通知流开始

        self.last_error = None
        self.moderation_recovery = None
        self.status = "streaming"
        self._open_follow_up_turn()

        if event_callback:

            await event_callback({
                "type": "stream_start",
                "session_id": self.session_id,
                "baseline_record_length": len(self.record),
                **self._stream_follow_up_fields(input_entry),
                **({"checkpoint_recovery": self._checkpoint_recovery_info} if resume_checkpoint else {}),
            })
        await self._publish_follow_up_change()
        self._turn_source = source if isinstance(source, str) else "human"
        if self._abort_requested:
            text = await self._finish_pre_stream_abort("模型调用前")
            from src.agent.session_turn_notice import notify_turn_stopped
            await notify_turn_stopped(self, source=source)
            return text
        if self.checkpoint_stopping:
            raise asyncio.CancelledError

        checkpoint_steer_ids = set()
        checkpoint_merged_ids: set[str] = set()
        tool_calls_pending: dict[str, dict] = {}

        final_messages = None
        final_remaining_rounds = rounds
        tool_rounds_executed = 0  # 本轮工具调用次数（用于错误追踪）
        incremental_saved_count = int(includes_input)  # 已写入 record 的本轮入模条数
        tool_call_streaming: dict[int, dict] = {}  # index → {id, name, args, complete}
        tool_delta_count = 0  # 已发送 tool_call_delta 事件的 tool 索引计数
        tool_call_delta_slots: list[dict[str, Any]] = []
        claimed_tool_call_indices: set[int] = set()
        pending_tool_run_ids_by_call_id: dict[str, str] = {}
        pending_tool_run_ids_by_node_run_id: dict[str, str] = {}
        llm_call_started_at: dict[str, str] = {}
        stream_usage_by_run: dict[str, Any] = {}
        settled_tool_call_ids: set[str] = set()
        reported_to_parent = False
        reported_to_origin = False
        from src.session_runtime.host import _REPORTING_TOOLS

        async def finish_unsettled_tools(code: str, status: str = "failed"):
            nonlocal incremental_saved_count
            calls = {
                str(slot.get("id")): slot for slot in tool_call_delta_slots if slot.get("id")
            }
            for run_id, pending in tool_calls_pending.items():
                calls[pending.get("tool_call_id") or run_id] = {**pending, "id": run_id}
            for call_id, call in calls.items():
                if call_id in settled_tool_call_ids:
                    continue
                await self._finish_tool_run(
                    event_callback=event_callback, tool_name=call.get("name", "unknown"),
                    result=stopped_call_content(code),
                    run_id=call.get("id") or call_id, tool_status=status, tool_call_id=call_id,
                )
                settled_tool_call_ids.add(call_id)
                incremental_saved_count += 1
            tool_calls_pending.clear()

        streamed_model_parts: list[str] = []
        graph_events = self.compiled_graph.astream_events(
            initial_state,
            config={"recursion_limit": graph_recursion_limit,
                    **(self._checkpoint_config() if self._checkpoint_saver is not None else {})},
            version="v2",
            **({"durability": "sync"} if self._checkpoint_saver is not None else {}),
        )

        async def finish_steer_stream():
            if self.active_turn_id is not None:
                # Stop the producer before interpreting taken state. The
                # event iterator otherwise stays alive after an early break.
                try:
                    await graph_events.aclose()
                except Exception as error:
                    # The graph may have ended on this stop before the loop
                    # broke; closing the iterator raises its result again.
                    if not is_model_retry_aborted(error):
                        raise
                try:
                    await self._finish_taken_follow_ups()
                finally:
                    await self._finish_taken_merged()

        waiting_retry_payload: dict[str, Any] | None = None
        retry_budget_token = None

        async def emit_pending_retry_resumed():
            nonlocal waiting_retry_payload
            if waiting_retry_payload is not None:
                payload = waiting_retry_payload
                waiting_retry_payload = None
                if event_callback:
                    await self._emit_event(
                        build_model_retry_resumed_event(self.session_id, payload)
                    )

        try:
            if should_enable_model_step_retry(self):
                retry_budget_token = bind_model_retry_budget(create_turn_retry_budget())
            self._input_native_handoff = True
            async for event in graph_events:

                # 每次迭代检查是否请求了中止

                kind = event.get("event", "")
                name = event.get("name", "")
                if self._abort_requested:
                    if (
                        kind == "on_custom_event"
                        and name == MODEL_RETRY
                        and isinstance(event.get("data"), dict)
                        and event["data"].get("phase") == "resumed"
                    ):
                        waiting_retry_payload = None
                        if event_callback:
                            await self._emit_event(
                                build_model_retry_wire_event(self.session_id, event["data"])
                            )
                    else:
                        await emit_pending_retry_resumed()

                    self._logger.info(f"会话 {self.session_id} 流式输出被手动中止")

                    abort_triggered = True

                    break

                parents = event.get("parent_ids", ())
                if (checkpoint_steer_ids or checkpoint_merged_ids) and (
                    (kind == "on_chain_start" and len(parents) == 1 and name in {"tools", "tools_complete", "llm"})
                    or (kind == "on_chain_end" and not parents)
                ):
                    snapshot = await self._checkpoint_snapshot()
                    await self._settle_checkpoint_steers(snapshot, checkpoint_steer_ids)
                    await self._settle_checkpoint_merged(snapshot, checkpoint_merged_ids)

                if kind == "on_custom_event" and name == STEER_DELIVERY:
                    incremental_saved_count += await self._deliver_turn_inputs(event["data"])

                elif kind == "on_custom_event" and name in {STEER_SETTLEMENT, MERGE_SETTLEMENT}:
                    taken, response, confirmed = event["data"]
                    last_steer = taken[-1].id
                    last_entry = next((entry for entry in reversed(self.record)
                                       if entry.get("id") == last_steer or entry.get("type") == "assistant"), None)
                    if last_entry is None or last_entry.get("id") == last_steer:
                        await self._append_to_record(response)
                        incremental_saved_count += 1
                    settle = self._settle_steers if name == STEER_SETTLEMENT else self._settle_merged
                    await settle(message.id for message in taken)
                    if not confirmed.done():
                        confirmed.set_result(None)

                elif kind == "on_custom_event" and name == MODEL_RETRY:
                    retry_data = event.get("data") if isinstance(event.get("data"), dict) else {}
                    if retry_data.get("phase") == "waiting":
                        waiting_retry_payload = retry_data
                        tool_call_streaming.clear()
                        streamed_model_parts.clear()
                        await self._settle_unfinished_model_attempts(
                            llm_call_started_at,
                            stream_usage_by_run,
                            event_callback,
                        )
                    else:
                        waiting_retry_payload = None
                    if event_callback:
                        await self._emit_event(
                            build_model_retry_wire_event(self.session_id, retry_data)
                        )

                elif kind == "on_chat_model_start":
                    run_id = str(event.get("run_id", ""))
                    if run_id:
                        llm_call_started_at[run_id] = datetime.now(timezone.utc).isoformat()

                elif kind == "on_chat_model_stream":

                    chunk = event.get("data", {}).get("chunk")

                    if chunk:
                        run_id = str(event.get("run_id", "") or "")
                        if run_id:
                            updated_usage = note_stream_usage(
                                stream_usage_by_run.get(run_id),
                                chunk,
                            )
                            if updated_usage is not None:
                                stream_usage_by_run[run_id] = updated_usage
                        # 处理思维链内容（reasoning_content）
                        # DeepSeek V4 在流式响应中直接返回 reasoning_content 字段（不在 additional_kwargs 中）
                        reasoning_content = None
                        if hasattr(chunk, "reasoning_content") and chunk.reasoning_content:
                            reasoning_content = chunk.reasoning_content
                        elif hasattr(chunk, "additional_kwargs"):
                            reasoning_content = chunk.additional_kwargs.get("reasoning_content")
                        if not reasoning_content:
                            reasoning_content = message_content_reasoning(
                                getattr(chunk, "content", None)
                            )
                        
                        if reasoning_content and event_callback:
                            await self._emit_event({
                                "type": "reasoning_token",
                                "session_id": self.session_id,
                                "content": reasoning_content,
                            })
                        
                        # 处理普通内容
                        if hasattr(chunk, "content") and chunk.content:

                            token = message_content_text(chunk.content)

                            if token:
                                streamed_model_parts.append(token)

                            if token and event_callback:

                                await self._emit_event({

                                    "type": "token",

                                    "session_id": self.session_id,

                                    "content": token,

                                })

                        # 处理 tool_call 流式增量（LLM 逐字生成工具调用参数）
                        if hasattr(chunk, "tool_call_chunks") and chunk.tool_call_chunks:
                            for tc_chunk in chunk.tool_call_chunks:
                                value = tc_chunk.get if isinstance(tc_chunk, dict) else lambda key, default=None: getattr(tc_chunk, key, default)
                                idx = value("index", 0) or 0
                                tc_id = value("id")
                                tc_name = value("name")
                                tc_args_delta = value("args", "")

                                if idx not in tool_call_streaming:
                                    tool_call_streaming[idx] = {
                                        "id": tc_id,
                                        "name": tc_name or "",
                                        "args": "",
                                        "complete": False,
                                    }
                                    tool_delta_count += 1
                                else:
                                    if tc_id and not tool_call_streaming[idx]["id"]:
                                        tool_call_streaming[idx]["id"] = tc_id
                                    if tc_name and not tool_call_streaming[idx]["name"]:
                                        tool_call_streaming[idx]["name"] = tc_name

                                if tc_args_delta:
                                    tool_call_streaming[idx]["args"] += tc_args_delta

                                if event_callback:
                                    await self._emit_event({
                                        "type": "tool_call_delta",
                                        "session_id": self.session_id,
                                        "index": idx,
                                        "id": tc_id,
                                        "name": tc_name,
                                        "args_delta": tc_args_delta,
                                    })



                elif kind == "on_chat_model_end":
                    run_id = str(event.get("run_id", "") or "")
                    already_recorded = bool(run_id) and any(
                        item.get("run_id") == run_id
                        for item in self._token_usage_calls
                    )
                    awaiting_output = run_id in self._usage_rows_awaiting_output
                    # 用量行可能已经由本轮内存回调写入。
                    # 进程重启后的重放没有这组内存标记，仍跳过整段消息和工具路由。
                    # 本轮刚写入的行只跳过重复记账，消息和工具路由继续执行。
                    if already_recorded and not awaiting_output:
                        llm_call_started_at.pop(run_id, None)
                        continue
                    if awaiting_output:
                        self._usage_rows_awaiting_output.discard(run_id)
                        started_at = llm_call_started_at.pop(run_id, None)
                        if started_at:
                            for item in self._token_usage_calls:
                                if item.get("run_id") == run_id:
                                    item["timestamp"] = started_at
                                    break
                    # LLM 完成生成：提取完整 AIMessage（含 tool_calls）追加到 record
                    output = event.get("data", {}).get("output")
                    streamed_model_parts.clear()
                    if output and hasattr(output, "content"):
                        # 从 DeepSeek 等模型的流式响应中提取 reasoning_content
                        # reasoning_content 在 on_chat_model_stream 中已逐步收集，
                        # 此处从最终 AIMessage 的 additional_kwargs 提取完整版本
                        await self._append_to_record(output)
                        incremental_saved_count += 1

                        # 提取 API token usage 并构建监控数据
                        # Native graphs wait until ainvoke returns: this event
                        # precedes the provider wrapper's HTTP metadata stamp.
                        if not already_recorded and self._checkpoint_saver is None:
                            override = stream_usage_metadata(stream_usage_by_run.get(run_id))
                            await self._extract_and_broadcast_token_usage(
                                output,
                                event_callback,
                                call_timestamp=llm_call_started_at.pop(run_id, None),
                                run_id=run_id or None,
                                usage_override=override,
                                prefer_override=override is not None,
                            )

                        self._sync_context_snapshot()
                        self.updated_at = datetime.now(timezone.utc).isoformat()
                        await self.async_save()
                        # 保存模型 tool call 的稳定 ID/index，用于把并行 tool_end
                        # 精确关联回对应的实时气泡，而不是依赖完成顺序。
                        tool_call_delta_slots = _build_tool_call_slots(
                            output,
                            tool_call_streaming,
                        )
                        tool_call_streaming.clear()
                        claimed_tool_call_indices.clear()
                    else:
                        llm_call_started_at.pop(run_id, None)

                elif kind == "on_tool_start":

                    tool_input = event.get("data", {}).get("input", {})

                    tool_name = event.get("name", "unknown")

                    self._active_turn_tool_started = True
                    self._turn_failure_tool_started = True

                    node_run_id = str(event.get("run_id", "") or "")
                    slot = _resolve_tool_start_slot(
                        event,
                        tool_call_delta_slots,
                        claimed_tool_call_indices,
                    )
                    model_call_id = str(slot.get("id") or "")
                    unique_run_id = model_call_id or f"{node_run_id}_{uuid.uuid4().hex[:8]}"
                    if model_call_id:
                        pending_tool_run_ids_by_call_id[model_call_id] = unique_run_id
                    if node_run_id:
                        pending_tool_run_ids_by_node_run_id[node_run_id] = unique_run_id

                    tool_rounds_executed += 1

                    tool_calls_pending[unique_run_id] = {

                        "name": tool_name,

                        "args": tool_input if isinstance(tool_input, dict) else {},

                        "tool_call_id": model_call_id,

                    }

                    if event_callback:

                        await self._emit_event({

                            "type": "tool_start",

                            "session_id": self.session_id,

                            "name": tool_name,

                            "args": tool_input if isinstance(tool_input, dict) else {},

                            "run_id": unique_run_id,

                            "index": int(slot.get("index", 0)),

                        })



                elif kind == "on_tool_error":

                    node_run_id = str(event.get("run_id", "") or "")
                    data = event.get("data", {})
                    if not isinstance(data, dict):
                        data = {}
                    # ToolNode wraps validation errors into safe, filtered field
                    # feedback. Wait for its canonical output instead of leaking
                    # raw input/injected fields from the BaseTool callback.
                    if isinstance(data.get("error"), ValidationError):
                        continue
                    actual_tool_call_id = str(data.get("tool_call_id") or "")
                    event_tool_name = str(event.get("name", "unknown"))
                    unique_run_id = _resolve_pending_tool_run_id(
                        actual_tool_call_id=actual_tool_call_id,
                        node_run_id=node_run_id,
                        tool_name=event_tool_name,
                        pending_by_call_id=pending_tool_run_ids_by_call_id,
                        pending_by_node_run_id=pending_tool_run_ids_by_node_run_id,
                        pending_calls=tool_calls_pending,
                    )
                    pending = tool_calls_pending.pop(unique_run_id, None)
                    tool_name = pending["name"] if pending else event_tool_name
                    error = data.get("error", "工具执行失败")
                    result_str = str(error)
                    actual_tool_call_id = actual_tool_call_id or str(
                        (pending or {}).get("tool_call_id")
                        or node_run_id
                        or unique_run_id
                    )
                    if actual_tool_call_id in settled_tool_call_ids:
                        continue
                    settled_tool_call_ids.add(actual_tool_call_id)
                    await self._finish_tool_run(
                        event_callback=event_callback,
                        tool_name=tool_name,
                        result=result_str,
                        run_id=unique_run_id,
                        tool_status="failed",
                        tool_call_id=actual_tool_call_id,
                    )
                    incremental_saved_count += 1

                elif kind == "on_tool_end":

                    node_run_id = str(event.get("run_id", "") or "")

                    output = event.get("data", {}).get("output", "")

                    pending_metadata = pending_tool_resolution_metadata(output)

                    if hasattr(output, "content"):

                        result_str = output.content

                    elif isinstance(output, str):

                        result_str = output

                    else:

                        result_str = str(output)

                    actual_tool_call_id = str(getattr(output, "tool_call_id", "") or "")
                    event_tool_name = str(event.get("name", "unknown"))
                    unique_run_id = _resolve_pending_tool_run_id(
                        actual_tool_call_id=actual_tool_call_id,
                        node_run_id=node_run_id,
                        tool_name=event_tool_name,
                        pending_by_call_id=pending_tool_run_ids_by_call_id,
                        pending_by_node_run_id=pending_tool_run_ids_by_node_run_id,
                        pending_calls=tool_calls_pending,
                    )

                    pending = tool_calls_pending.pop(unique_run_id, None)

                    tool_name = pending["name"] if pending else event.get("name", "unknown")
                    from src.core.tool_outcome import tool_result_status
                    tool_status = tool_result_status(output)



                    actual_tool_call_id = actual_tool_call_id or str(
                        (pending or {}).get("tool_call_id")
                        or node_run_id
                        or unique_run_id
                    )
                    if pending_metadata is not None:
                        settled_tool_call_ids.add(actual_tool_call_id)
                        self.pending_tool_resolutions[actual_tool_call_id] = {
                            "name": tool_name,
                            "run_id": unique_run_id,
                            "metadata": pending_metadata,
                        }
                        if event_callback:
                            await self._emit_event({
                                "type": "tool_pending",
                                "session_id": self.session_id,
                                "name": tool_name,
                                "run_id": unique_run_id,
                                "tool_call_id": actual_tool_call_id,
                                "metadata": pending_metadata,
                            })
                        continue
                    if actual_tool_call_id in settled_tool_call_ids:
                        continue
                    settled_tool_call_ids.add(actual_tool_call_id)
                    if tool_name in _REPORTING_TOOLS and tool_status == "completed":
                        from src.agent.session_turn_notice import note_native_report, resolve_message_target
                        tool_args = (pending or {}).get("args")
                        target_id = tool_args.get("session_id") if isinstance(tool_args, dict) else None
                        target_id = resolve_message_target(target_id, self.parent_id)
                        reported_to_parent, reported_to_origin = note_native_report(
                            self, tool_name, target_id, reported_to_parent, reported_to_origin,
                        )
                    await self._finish_tool_run(
                        event_callback=event_callback,
                        tool_name=tool_name,
                        result=result_str,
                        run_id=unique_run_id,
                        tool_status=tool_status,
                        tool_call_id=actual_tool_call_id,
                    )
                    incremental_saved_count += 1

                elif kind == "on_chain_end":
                    output = event.get("data", {}).get("output")
                    if not isinstance(output, dict) or "messages" not in output:
                        continue
                    if self._checkpoint_saver is not None and self.follow_ups_taken and name == "llm" and len(parents) == 1:
                        taken_ids = {item["message_id"] for item in self.follow_ups_taken}
                        checkpoint_steer_ids.update(message.id for message in output["messages"]
                                                    if is_steer_message(message) and message.id in taken_ids)
                    if self._checkpoint_saver is not None and self.merged_taken and name == "llm" and len(parents) == 1:
                        taken_ids = {item["message_id"] for item in self.merged_taken}
                        checkpoint_merged_ids.update(message.id for message in output["messages"]
                                                     if is_steer_message(message) and message.id in taken_ids)
                    # Guarded/skipped calls do not run BaseTool callbacks. Settle
                    # their canonical ToolMessages from the graph node output.
                    known = {slot["id"] for slot in tool_call_delta_slots}
                    for message in output["messages"]:
                        if not isinstance(message, ToolMessage):
                            continue
                        call_id = message.tool_call_id
                        if call_id not in known or call_id in settled_tool_call_ids:
                            continue
                        if pending_tool_resolution_metadata(message) is not None:
                            continue
                        tool_status = "failed" if message.status == "error" else "completed"
                        if (message.name or "") in _REPORTING_TOOLS and tool_status == "completed":
                            from src.agent.session_turn_notice import note_native_report, resolve_message_target
                            slot = next((s for s in tool_call_delta_slots if s.get("id") == call_id), None)
                            slot_args = slot.get("args") if isinstance(slot, dict) else None
                            target_id = slot_args.get("session_id") if isinstance(slot_args, dict) else None
                            target_id = resolve_message_target(target_id, self.parent_id)
                            reported_to_parent, reported_to_origin = note_native_report(
                                self, message.name or "", target_id, reported_to_parent, reported_to_origin,
                            )
                        await self._finish_tool_run(
                            event_callback=event_callback,
                            tool_name=message.name or "unknown", result=message_content_text(message.content),
                            run_id=call_id, tool_call_id=call_id,
                            tool_status=tool_status,
                        )
                        settled_tool_call_ids.add(call_id)
                        incremental_saved_count += 1
                    # v2 events identify the root by parent_ids; node tags are not
                    # a reliable root marker and can contain partial message lists.
                    if event.get("parent_ids"):
                        continue
                    final_messages = output["messages"]
                    value = output.get("remaining_rounds")
                    if isinstance(value, int):
                        final_remaining_rounds = value



        except ModelRetryAborted:
            await emit_pending_retry_resumed()
            self._logger.info(f"会话 {self.session_id} 在等待模型回复或重试时被中止")
            abort_triggered = True

        except GraphRecursionError as e:
            await finish_steer_stream()
            await finish_unsettled_tools("tool_round_limit")
            # 业务层追踪：打印上下文信息而非代码堆栈
            self._logger.warning(
                f"会话 {self.session_id} 达到递归上限: "
                f"limit={session_module.LANGGRAPH_RECURSION_LIMIT}, "
                f"native_limit={graph_recursion_limit}, "
                f"agent={self.agent_type}, "
                f"task={self.task_description[:100] if self.task_description else '无'}, "
                f"tool_rounds={tool_rounds_executed}, "
                f"msg_count={len(self.lc_messages)}, "
                f"record_len={len(self.record)}"
            )
            if not self._keeps_running_after_recoverable_interrupt():
                await self._fail_closed_on_recoverable_interrupt(e, event_callback)
                raise

            # 追加递归上限提示消息到 record（仅前端展示，不进入 lc_messages）
            await self._add_display_message(
                "recursion_limit_reached",
                content=f"当前对话已达递归上限（已执行 {tool_rounds_executed} 次工具调用），部分结果可能不完整。您可以继续发送消息继续对话。",
                tool_rounds=tool_rounds_executed,
                limit=session_module.LANGGRAPH_RECURSION_LIMIT,
            )

            # 保持会话状态为 running，允许用户继续操作
            self.status = "running"
            self._turn_interrupted = True
            await self._rollback_on_error()

            # 事件已通过非阻塞队列投递，无需等待

            if event_callback:
                try:
                    await event_callback({"type": "stream_end", "session_id": self.session_id,
                                          "outcome": "failed", "error": {"code": "execution_limit"}})
                except Exception:
                    pass

            # 返回空字符串，不抛出异常，让 ws_handlers 正常推送 chain_end
            from src.agent.session_turn_notice import REASON_EXECUTION_LIMIT, notify_turn_failure
            await notify_turn_failure(self, e, source=source, reason=REASON_EXECUTION_LIMIT, code="execution_limit")
            return ""

        except BadRequestError as e:
            await finish_steer_stream()
            await finish_unsettled_tools("tool_call_interrupted")
            if is_content_exists_risk_error(e):
                # Content Exists Risk 专项处理：保存消息快照、追加警告 record、不中断会话
                self._logger.warning(
                    f"会话 {self.session_id} 触发 Content Exists Risk 审查拦截 | "
                    f"agent={self.agent_type}"
                )

                # 保存触发审查时的完整消息快照（用于后续诊断）
                self._safety_diagnostic_snapshot = list(
                    self._safety_diagnostic_request[1] if self._safety_diagnostic_request
                    and self._safety_diagnostic_request[0] is e else self.lc_messages
                )
                if not self._keeps_running_after_recoverable_interrupt():
                    await self._fail_closed_on_recoverable_interrupt(e, event_callback)
                    raise

                # 追加警告消息到 record（仅前端展示，不进入 lc_messages）
                await self._add_display_message(
                    "content_safety_warning",
                    content="您的请求被 DeepSeek 安全审查拦截（Content Exists Risk），可能是消息内容触发了审查机制。",
                    detail="您可以点击下方按钮运行详细诊断，定位触发审查的具体消息类别。",
                    session_id=self.session_id,
                )

                # 保持会话状态为 running，允许用户继续操作
                self.status = "running"
                self._turn_interrupted = True
                await self._rollback_on_error(rollback_record=False)

                # 事件已通过非阻塞队列投递，无需等待

                if event_callback:
                    try:
                        await event_callback({
                            "type": "stream_end",
                            "session_id": self.session_id,
                            "outcome": "failed", "error": {"code": "content_safety"},
                        })
                    except Exception:
                        pass

                # 返回空字符串，不抛出异常，让 ws_handlers 正常推送 chain_end
                from src.agent.session_turn_notice import REASON_CONTENT_SAFETY, notify_turn_failure
                await notify_turn_failure(self, e, source=source, reason=REASON_CONTENT_SAFETY, code="content_safety")
                return ""
            else:
                self._note_moderation_failure(e, streamed_model_parts)
                # 其他 BadRequestError，按通用异常处理
                self._logger.debug(
                    "[SESSION] _invoke_graph BadRequestError: session=%s, error=%s",
                    self.session_id, type(e).__name__,
                )
                self._logger.error(f"Graph invoke BadRequestError: {e}", exc_info=True)
                if self._supports_interactive_main_recovery():
                    raise
                error_message = self._record_terminal_error(e)
                self.status = "error"
                await self._rollback_on_error(sanitize_pairs=True, sync_snapshot=False)
                await self._record_turn_failure(e)
                if event_callback:
                    try:
                        await event_callback(self._terminal_error_event(
                            error_message, **self._turn_failure_event_fields(),
                        ))
                    except Exception:
                        pass
                raise

        except ContentFilterFinishReasonError as e:
            await finish_steer_stream()
            await finish_unsettled_tools("tool_call_interrupted")
            # 流式响应被内容过滤中断（模型生成过程中被审查拦截）
            self._logger.warning(
                f"会话 {self.session_id} 触发流式内容过滤拦截 | "
                f"agent={self.agent_type} | "
                f"error={e}"
            )

            # 保存触发审查时的完整消息快照（用于后续诊断）
            self._safety_diagnostic_snapshot = list(
                    self._safety_diagnostic_request[1] if self._safety_diagnostic_request
                    and self._safety_diagnostic_request[0] is e else self.lc_messages
                )
            self._note_moderation_failure(e, streamed_model_parts)
            if not self._keeps_running_after_recoverable_interrupt():
                await self._fail_closed_on_recoverable_interrupt(e, event_callback)
                raise

            # 追加警告消息到 record（仅前端展示，不进入 lc_messages）
            await self._add_display_message(
                "content_filter_warning",
                content="AI 生成内容被安全审查中途拦截（Content Filter），可能是生成的内容触发了审查机制。",
                detail="生成内容被安全审查拦截（content_filter）",
                session_id=self.session_id,
            )

            # 保持会话状态为 running，允许用户继续操作
            self.status = "running"
            self._turn_interrupted = True
            await self._rollback_on_error(rollback_record=False)

            if event_callback:
                try:
                    await event_callback({
                        "type": "stream_end",
                        "session_id": self.session_id,
                        "outcome": "failed", "error": {"code": "content_filter"},
                    })
                except Exception:
                    pass

            # 返回空字符串，不抛出异常
            from src.agent.session_turn_notice import REASON_CONTENT_FILTER, notify_turn_failure
            await notify_turn_failure(self, e, source=source, reason=REASON_CONTENT_FILTER, code="content_filter")
            return ""

        except Exception as e:
            if is_model_retry_aborted(e):
                await emit_pending_retry_resumed()
                self._logger.info(f"会话 {self.session_id} 在等待模型回复或重试时被中止")
                abort_triggered = True
            else:
                await finish_steer_stream()
                await finish_unsettled_tools("tool_call_interrupted")
                self._note_moderation_failure(e, streamed_model_parts)

                self._logger.debug(
                    "[SESSION] _invoke_graph 异常: session=%s, error=%s",
                    self.session_id, type(e).__name__,
                )
                self._logger.error(f"Graph invoke 错误: {e}", exc_info=True)

                if self._supports_interactive_main_recovery():
                    raise

                error_message = self._record_terminal_error(e)
                self.status = "error"

                await self._rollback_on_error(sanitize_pairs=True)
                await self._record_turn_failure(e)

                # 事件已通过非阻塞队列投递，无需等待

                if event_callback:
                    try:
                        await event_callback(self._terminal_error_event(
                            error_message, **self._turn_failure_event_fields(),
                        ))
                    except Exception:
                        pass  # event_callback 可能因 WS 断线失败，不影响主流程

                raise
        finally:
            if retry_budget_token is not None:
                reset_model_retry_budget(retry_budget_token)
            self._close_follow_up_receipt()
            try:
                await finish_steer_stream()
            finally:
                self._safety_diagnostic_request = None
                await self._settle_unfinished_model_attempts(
                    llm_call_started_at,
                    stream_usage_by_run,
                    event_callback,
                )

        await finish_unsettled_tools(
            "tool_call_cancelled" if abort_triggered else "tool_call_incomplete",
            "cancelled" if abort_triggered else "failed",
        )

        if abort_triggered:
            if not final_messages and not self.follow_ups_taken and not self.merged_taken:
                # The graph may stop before its final state even though the
                # record already contains output. Keep the prepared prefix
                # and let native receipt settlement handle unconfirmed input.
                replace_input = includes_input and not unaccepted_input(input_entry)
                self._restore_lc_from_record(
                    record_offset=record_start_index,
                    message_offset=graph_message_start - int(replace_input),
                )
            await self._rollback_on_error()

        # 同步消息（先清理不完整的 tool_calls/tool 配对，避免下轮 API 400 错误）

        if final_messages:
            final_messages = [
                message
                for message in final_messages
                if pending_tool_resolution_metadata(message) is None
            ]
            if not self.pending_tool_resolutions:
                final_messages = _sanitize_tool_pairs(final_messages)
            await self._sync_messages(
                final_messages,
                skip_count=incremental_saved_count,
                new_start_index=graph_message_start - int(includes_input),
                record_start_index=record_start_index,
                first_input=input_entry if includes_input else None,
            )

        # [兜底层] 对 self.lc_messages 最终清理，确保无论 final_messages 是否可用，
        # 都不会残留悬空的 tool_calls 配对
        if not self.pending_tool_resolutions:
            self.lc_messages = _sanitize_tool_pairs(self.lc_messages)



        # 恢复状态

        if self.pending_tool_resolutions:
            self.pending_tool_remaining_rounds = final_remaining_rounds
            self.status = "awaiting_tool_resolution"
        elif self.status == "streaming":
            self.status = "running" if self.session_type == "main" else "completed"



        self.updated_at = datetime.now(timezone.utc).isoformat()

        msg_count = len(self.record) if self.record else 0
        self._logger.debug(
            "[SESSION] _invoke_graph 正常完成: session=%s, msg_count=%s",
            self.session_id, msg_count,
        )
        await self.async_save()

        # 事件已通过非阻塞队列投递，各 WS 连接的独立消费者负责按序发送。
        # chain_end 在 stream_end 后推送，消费者 FIFO 保证顺序。

        # 通知流结束（必须在 _sync_messages 之后，
        # 因为 event_callback 中可能读取 self.record 构造 chain_end，
        # 需要确保 record 已包含本轮完整的对话内容）

        if event_callback:

            await event_callback({"type": "stream_end", "session_id": self.session_id})

        self._follow_up_finished_graph = bool(final_messages) and not abort_triggered

        # 清理当前调用的上下文
        self._current_event_callback = None

        final_text = self.get_last_assistant_message()
        if abort_triggered:
            from src.agent.session_turn_notice import notify_turn_stopped
            await notify_turn_stopped(self, source=source)
        elif not self.pending_tool_resolutions:
            await self._route_unreported_native_text(
                final_text,
                reported_to_parent=reported_to_parent,
                reported_to_origin=reported_to_origin,
                source=source,
            )

        return final_text
