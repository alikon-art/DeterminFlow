"""从 session.py 移出的用量记账、压缩和模型消息序列化。"""
import asyncio
import json
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

import src.config as config
from src.core.model_call_metering import bind_model_usage_observer
from src.core.task_execution_budget import stream_usage_metadata
from src.core.turn_inputs import is_steer_message, steer_message_fields
from src.core.utils import message_content_text

def _usage_int(value: Any) -> int | None:
    """严格解析供应商 Usage 字段；无效值留给完整性状态处理。"""
    if isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    if not parsed.is_finite() or parsed < 0 or parsed != parsed.to_integral_value():
        return None
    return int(parsed)


def _usage_field(
    sources: list[tuple[str, dict[str, Any]]],
    field: str,
) -> tuple[int | None, str | None]:
    """按来源优先级逐字段取首个有效 Usage 值。"""
    for source_name, values in sources:
        if field not in values:
            continue
        parsed = _usage_int(values[field])
        if parsed is not None:
            return parsed, source_name
    return None, None


def _serialize_tool_calls(msg: BaseMessage) -> list[dict] | None:
    """
    将 AIMessage 的 tool_calls 序列化为 OpenAI 标准格式。

    Returns:
        tool_calls 列表（OpenAI 格式），无 tool_calls 时返回 None
    """
    if not hasattr(msg, "tool_calls") or not msg.tool_calls:
        return None
    return [
        {
            "id": tc.get("id", ""),
            "type": "function",
            "function": {
                "name": tc.get("name", ""),
                "arguments": json.dumps(tc.get("args", {}), ensure_ascii=False),
            },
        }
        for tc in msg.tool_calls
    ]


class SessionUsageMixin:
    def _compute_token_estimates(self) -> dict:
        """按统一计数（o200k × 当前模型中位系数）估算会话的 token 用量。

        与压缩系统使用同一套数法：
        - system_prompt_tokens: 系统提示词
        - tool_result_tokens: 所有 ToolMessage
        - total_tokens: 所有 lc_messages（含 SystemMessage 与 tool_calls）

        Returns:
            dict: {"system_prompt_tokens", "tool_result_tokens", "total_tokens"}
        """
        from src.core.token_count import (
            apply_coefficient,
            coefficient_for,
            count_message,
            count_messages,
            count_text,
        )

        coefficient = coefficient_for(self.model_id)
        system_prompt_tokens = (
            apply_coefficient(count_text(self._system_prompt), coefficient)
            if self._system_prompt else 0
        )
        tool_result_tokens = apply_coefficient(
            sum(count_message(msg) for msg in self.lc_messages if isinstance(msg, ToolMessage)),
            coefficient,
        )
        total_tokens = apply_coefficient(count_messages(self.lc_messages), coefficient)
        return {
            "system_prompt_tokens": system_prompt_tokens,
            "tool_result_tokens": tool_result_tokens,
            "total_tokens": total_tokens,
        }

    async def _record_direct_model_attempt(self, payload: dict) -> None:
        """把本轮内存回调中的一次模型尝试写入现有调用账本。

        用量行可能早于图的 on_chat_model_end。这里只记账。
        消息追加和工具路由仍由结束事件执行。
        """
        if not isinstance(payload, dict):
            return
        run_id = str(payload.get("run_id") or "")
        if run_id and any(item.get("run_id") == run_id for item in self._token_usage_calls):
            return
        usage_metadata = payload.get("usage_metadata")
        if not isinstance(usage_metadata, dict):
            usage_metadata = None
        response_metadata = payload.get("response_metadata")
        if not isinstance(response_metadata, dict):
            response_metadata = {}

        class _AttemptOutput:
            def __init__(self, metadata, response):
                self.usage_metadata = metadata
                self.response_metadata = response

        before = len(self._token_usage_calls)
        await self._extract_and_broadcast_token_usage(
            _AttemptOutput(usage_metadata, response_metadata),
            self._current_event_callback,
            run_id=run_id or None,
            usage_override=usage_metadata,
            prefer_override=True,
        )
        if run_id and len(self._token_usage_calls) > before:
            self._usage_rows_awaiting_output.add(run_id)

    async def _settle_unfinished_model_attempts(
        self,
        started: dict[str, str],
        stream_usage_by_run: dict[str, Any],
        event_callback,
    ) -> None:
        """图没有发出结束事件时，把已经开始的模型尝试补进现有账本。"""

        class _AttemptOutput:
            def __init__(self, metadata):
                self.usage_metadata = metadata
                self.response_metadata: dict[str, Any] = {}

        for run_id, started_at in list(started.items()):
            try:
                if any(item.get("run_id") == run_id for item in self._token_usage_calls):
                    continue
                override = stream_usage_metadata(stream_usage_by_run.get(run_id))
                await self._extract_and_broadcast_token_usage(
                    _AttemptOutput(override),
                    event_callback,
                    call_timestamp=started_at,
                    run_id=run_id,
                    usage_override=override,
                    prefer_override=True,
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                self._logger.warning("补记未结束的模型调用用量失败，run_id=%s", run_id)
            finally:
                started.pop(run_id, None)
                stream_usage_by_run.pop(run_id, None)

    async def _extract_and_broadcast_token_usage(
        self,
        output,
        event_callback,
        call_timestamp: str | None = None,
        run_id: str | None = None,
        usage_override: dict | None = None,
        prefer_override: bool = False,
    ) -> None:
        """从 LLM 响应中提取 token usage 数据并广播给前端。
        
        Args:
            output: LangChain AIMessage 对象
            event_callback: 事件回调函数
            call_timestamp: 请求开始时间；缺失时回退为响应完成时间
            run_id: LangGraph 模型调用 ID，用于事件重放去重
            usage_override: 本轮流式帧合并后的 usage_metadata
            prefer_override: 为真时不读取输出消息上可能被相加的 token 字段
        """
        try:
            if run_id and any(
                item.get("run_id") == run_id for item in self._token_usage_calls
            ):
                return

            # LangChain 可能同时提供 response_metadata 和 usage_metadata。
            # 两者描述同一次调用，必须逐字段补齐，不能整包覆盖或相加。
            response_usage: dict[str, Any] = {}
            resp_meta = getattr(output, "response_metadata", None) or {}
            token_usage = (
                resp_meta.get("token_usage", {})
                if isinstance(resp_meta, dict)
                else {}
            )
            if isinstance(token_usage, dict):
                for source_field, target_field in (
                    ("prompt_tokens", "prompt_tokens"),
                    ("completion_tokens", "completion_tokens"),
                    ("total_tokens", "total_tokens"),
                ):
                    if source_field in token_usage:
                        response_usage[target_field] = token_usage[source_field]
                prompt_details = token_usage.get("prompt_tokens_details", {})
                if "prompt_cache_hit_tokens" in token_usage:
                    response_usage["cached_tokens"] = token_usage[
                        "prompt_cache_hit_tokens"
                    ]
                elif (
                    isinstance(prompt_details, dict)
                    and "cached_tokens" in prompt_details
                ):
                    response_usage["cached_tokens"] = prompt_details["cached_tokens"]
                elif "cached_tokens" in token_usage:
                    response_usage["cached_tokens"] = token_usage["cached_tokens"]
                completion_details = token_usage.get("completion_tokens_details", {})
                if "reasoning_tokens" in token_usage:
                    response_usage["reasoning_tokens"] = token_usage[
                        "reasoning_tokens"
                    ]
                elif (
                    isinstance(completion_details, dict)
                    and "reasoning_tokens" in completion_details
                ):
                    response_usage["reasoning_tokens"] = completion_details[
                        "reasoning_tokens"
                    ]

            metadata_usage: dict[str, Any] = {}
            usage_meta = getattr(output, "usage_metadata", None) or {}
            if isinstance(usage_meta, dict):
                for source_field, target_field in (
                    ("input_tokens", "prompt_tokens"),
                    ("output_tokens", "completion_tokens"),
                    ("total_tokens", "total_tokens"),
                ):
                    if source_field in usage_meta:
                        metadata_usage[target_field] = usage_meta[source_field]
                input_details = usage_meta.get("input_token_details", {})
                if isinstance(input_details, dict) and "cache_read" in input_details:
                    metadata_usage["cached_tokens"] = input_details["cache_read"]
                output_details = usage_meta.get("output_token_details", {})
                if isinstance(output_details, dict) and "reasoning" in output_details:
                    metadata_usage["reasoning_tokens"] = output_details["reasoning"]

            if prefer_override:
                # 流式帧已经合并过。这里不再读取结束消息上可能被相加的 usage。
                response_usage = {}
                metadata_usage = {}
                usage_meta = usage_override if isinstance(usage_override, dict) else {}
                for source_field, target_field in (
                    ("input_tokens", "prompt_tokens"),
                    ("output_tokens", "completion_tokens"),
                    ("total_tokens", "total_tokens"),
                ):
                    if source_field in usage_meta:
                        metadata_usage[target_field] = usage_meta[source_field]
                input_details = usage_meta.get("input_token_details", {})
                if isinstance(input_details, dict) and "cache_read" in input_details:
                    metadata_usage["cached_tokens"] = input_details["cache_read"]
                output_details = usage_meta.get("output_token_details", {})
                if isinstance(output_details, dict) and "reasoning" in output_details:
                    metadata_usage["reasoning_tokens"] = output_details["reasoning"]

            sources = [
                ("response_metadata.token_usage", response_usage),
                ("usage_metadata", metadata_usage),
            ]
            normalized_usage: dict[str, int] = {}
            usage_sources: dict[str, str] = {}
            missing_usage_fields: list[str] = []
            for field in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "cached_tokens",
                "reasoning_tokens",
            ):
                value, source_name = _usage_field(sources, field)
                if value is None:
                    if field in {"prompt_tokens", "completion_tokens"}:
                        missing_usage_fields.append(field)
                    continue
                normalized_usage[field] = value
                usage_sources[field] = source_name

            normalized_usage.setdefault("prompt_tokens", 0)
            normalized_usage.setdefault("completion_tokens", 0)
            normalized_usage.setdefault("cached_tokens", 0)
            normalized_usage.setdefault("reasoning_tokens", 0)
            if "total_tokens" not in normalized_usage:
                normalized_usage["total_tokens"] = (
                    normalized_usage["prompt_tokens"]
                    + normalized_usage["completion_tokens"]
                )
                if not missing_usage_fields:
                    usage_sources["total_tokens"] = "derived"
            usage_errors: list[str] = []
            if not missing_usage_fields:
                if normalized_usage["total_tokens"] != (
                    normalized_usage["prompt_tokens"]
                    + normalized_usage["completion_tokens"]
                ):
                    usage_errors.append("total_tokens_mismatch")
                if normalized_usage["cached_tokens"] > normalized_usage["prompt_tokens"]:
                    usage_errors.append("cached_tokens_exceed_prompt")
                if (
                    normalized_usage["reasoning_tokens"]
                    > normalized_usage["completion_tokens"]
                ):
                    usage_errors.append("reasoning_tokens_exceed_completion")
            usage_status = (
                "incomplete"
                if missing_usage_fields or usage_errors
                else "complete"
            )

            # 规范化 provider/model，账本不能只依赖可变的展示名称。
            model_id = self.effective_model_id or "unknown"
            if ":" in model_id:
                provider_id, model_name = model_id.split(":", 1)
            else:
                provider_id, model_name = "unknown", model_id

            call_completed_at = datetime.now(timezone.utc).isoformat()
            call_timestamp = call_timestamp or call_completed_at
            self._llm_call_count += 1
            call_index = self._llm_call_count

            # 获取 maxContextTokens
            from src.core.model_manager import DEFAULT_MAX_CONTEXT_TOKENS

            max_context_tokens = DEFAULT_MAX_CONTEXT_TOKENS
            if self.model_id:
                try:
                    from src.core.model_manager import get_model_manager
                    model_info = get_model_manager().get_model_info(self.model_id)
                    max_context_tokens = model_info.get(
                        "maxContextTokens", DEFAULT_MAX_CONTEXT_TOKENS
                    )
                except Exception:
                    pass
            
            # 计算估算值
            estimates = self._compute_token_estimates()
            
            # 构建 token_usage 数据（最后一次调用，供前端实时展示）
            self.token_usage = {
                "api": {
                    **normalized_usage,
                    "usage_status": usage_status,
                    "missing_usage_fields": missing_usage_fields,
                    "usage_errors": usage_errors,
                },
                "estimated": {
                    "system_prompt_tokens": estimates["system_prompt_tokens"],
                    "tool_result_tokens": estimates["tool_result_tokens"],
                    "total_tokens": estimates["total_tokens"],
                },
                "max_context_tokens": max_context_tokens,
                "model_id": self.model_id or "",
                "llm_call_count": self._llm_call_count,
                "updated_at": call_completed_at,
            }

            call_entry = {
                "call_id": f"{self.session_id}:{self._llm_call_count}",
                "timestamp": call_timestamp,
                "completed_at": call_completed_at,
                "provider": provider_id,
                "model": model_name,
                "model_id": model_id,
                **normalized_usage,
                "usage_status": usage_status,
                "missing_usage_fields": missing_usage_fields,
                "usage_errors": usage_errors,
                "usage_sources": usage_sources,
                "call_count": 1,
                "call_index": call_index,
                "session_id": self.session_id,
                "workflow_id": self.workflow_id or "",
                "task_id": self.task_id or "",
                "node_id": self.node_id,
                "agent_type": self.agent_type,
            }
            if run_id:
                call_entry["run_id"] = run_id
            http_request_id = resp_meta.get("http_request_id") if isinstance(resp_meta, dict) else None
            if isinstance(http_request_id, str) and http_request_id.strip():
                call_entry["http_request_id"] = http_request_id.strip()
                header_name = resp_meta.get("http_request_id_header")
                if isinstance(header_name, str) and header_name.strip().lower() in {
                    "x-oneapi-request-id",
                    "x-request-id",
                }:
                    call_entry["http_request_id_header"] = header_name.strip().lower()
            completion_id = resp_meta.get("id") if isinstance(resp_meta, dict) else None
            if isinstance(completion_id, str) and completion_id.strip():
                call_entry["provider_completion_id"] = completion_id.strip()
            # call_id 在 Session 内稳定，避免恢复或异常事件重放时重复入账。
            is_new_call = not any(
                item.get("call_id") == call_entry["call_id"]
                for item in self._token_usage_calls
            )
            if is_new_call:
                self._token_usage_calls.append(call_entry)

            # 缺 prompt 或 completion 时，调用行仍保留 incomplete 和 0 占位。
            # 这些未知值不是实测 0，不能加进累计统计。
            if is_new_call and not missing_usage_fields:
                model_key = model_id
                if model_key not in self._token_usage_cumulative:
                    self._token_usage_cumulative[model_key] = {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "cached_tokens": 0,
                        "reasoning_tokens": 0,
                        "call_count": 0,
                    }
                cum = self._token_usage_cumulative[model_key]
                cum["prompt_tokens"] += normalized_usage["prompt_tokens"]
                cum["completion_tokens"] += normalized_usage["completion_tokens"]
                cum["total_tokens"] += normalized_usage["total_tokens"]
                cum["cached_tokens"] += normalized_usage["cached_tokens"]
                cum["reasoning_tokens"] += normalized_usage["reasoning_tokens"]
                cum["call_count"] += 1

            # 日志记录（仅摘要，不泄露完整内容）
            api = self.token_usage["api"]
            self._logger.debug(
                f"Token usage: prompt={api['prompt_tokens']}, "
                f"completion={api['completion_tokens']}, "
                f"cached={api['cached_tokens']}, "
                f"reasoning={api['reasoning_tokens']}, "
                f"call=#{self._llm_call_count}, "
                f"max_context={max_context_tokens}"
            )
            
            # 广播给前端
            if event_callback:
                await self._emit_event({
                    "type": "llm_usage",
                    "session_id": self.session_id,
                    "data": self.token_usage,
                })
                
        except Exception as e:
            self._logger.warning(f"提取 token usage 失败: {e}")

    def get_cumulative_token_usage(self) -> dict[str, dict[str, int]]:
        """返回按 model_id 分组的累计 token 使用数据。

        Returns:
            dict: key = model_id, value = {
                "prompt_tokens", "completion_tokens", "total_tokens",
                "cached_tokens", "reasoning_tokens", "call_count"
            }
        """
        return dict(self._token_usage_cumulative)

    def get_token_usage_calls(self) -> list[dict[str, Any]]:
        """返回调用级 Token 账本的浅拷贝，供 Workflow 节点持久化。"""
        return [dict(item) for item in self._token_usage_calls]

    def _model_context_window(self) -> int:
        """当前模型的上下文窗口；取不到模型信息时回退到全局上限。"""
        if self.model_id:
            try:
                from src.core.model_manager import get_model_manager

                window = get_model_manager().get_model_info(self.model_id).get(
                    "maxContextTokens"
                )
                if isinstance(window, int) and not isinstance(window, bool) and window > 0:
                    return window
            except Exception:
                self._logger.debug("读取模型上下文窗口失败，使用全局上限", exc_info=True)
        return config.MAX_CONTEXT_TOKENS

    async def _check_and_compress_messages(self, force_full: bool = False) -> None:
        """
        检查并执行上下文压缩
        
        在每次API调用前执行，根据压缩检查器的决策执行相应的压缩策略。
        
        Args:
            force_full: 是否强制执行 FullCompact（用于手动压缩）
        """
        if self.disable_compression:
            return
        awaiting_before = set(self._usage_rows_awaiting_output)
        observer_token = bind_model_usage_observer(self._record_direct_model_attempt)
        try:
            await self._compress_messages_now(force_full=force_full)
        finally:
            added = self._usage_rows_awaiting_output - awaiting_before
            self._usage_rows_awaiting_output.difference_update(added)
            import src.agent.session as session_module
            session_module.reset_model_usage_observer(observer_token)

    async def _compress_messages_now(self, force_full: bool = False) -> None:
        """执行压缩检查。调用方负责绑定本轮用量观察者。"""
        try:
            # 获取压缩检查器和调度器
            import src.agent.session as session_module
            checker = session_module.get_compression_checker()
            scheduler = session_module.get_compression_scheduler()
            
            from src.compression.checker import CompressionStrategy, CompressionDecision
            is_compressor = self.agent_type == "compressor"
            original_count = len(self.lc_messages)
            applied_strategies: list[str] = []

            async def _apply(decision: CompressionDecision) -> bool:
                if decision.strategy.value == CompressionStrategy.NONE.value:
                    return False
                self._logger.info(
                    "触发压缩: %s, 原因: %s",
                    decision.strategy.value,
                    decision.reason,
                )
                before = self.lc_messages
                after = await scheduler.execute(
                    decision=decision,
                    messages=before,
                    session_id=self.session_id,
                    agent_id=self.agent_type,
                    model_override=self.model_id,
                    model_params=self.model_params,
                    request_fingerprint=self.request_fingerprint,
                )
                if after == before:
                    return False
                self.lc_messages = after
                applied_strategies.append(decision.strategy.value)
                return True

            if force_full:
                if is_compressor:
                    self._logger.warning("compressor 不允许触发 FullCompact")
                else:
                    await _apply(CompressionDecision(
                        strategy=CompressionStrategy.FULL,
                        reason="手动触发全量压缩",
                    ))
            else:
                decision = checker.pre_check(
                    messages=self.lc_messages,
                    model_override=self.model_id,
                )

                if decision.strategy.value == CompressionStrategy.MICRO.value:
                    await _apply(decision)
                    if not is_compressor:
                        decision = checker.full_check(
                            messages=self.lc_messages,
                            model_override=self.model_id,
                        )

                if (
                    not is_compressor
                    and decision.strategy.value == CompressionStrategy.FULL.value
                ):
                    await _apply(decision)

            # 硬窗口兜底：先允许最近工具结果做紧急保头保尾裁剪；普通 Agent
            # 再逐轮丢弃 checkpoint 后最旧的完整轮次。compressor 到此为止，
            # 绝不进入 Reactive/Full，防止递归压缩。
            hard_limit_exceeded = getattr(checker, "hard_limit_exceeded", None)
            if hard_limit_exceeded and hard_limit_exceeded(
                messages=self.lc_messages,
                model_override=self.model_id,
            ):
                stats = checker.get_context_stats(
                    self.lc_messages,
                    model_override=self.model_id,
                )
                request_messages = scheduler.compact_tool_results_for_request(
                    self.lc_messages,
                    max_context_tokens=stats["max_tokens"],
                    model=self.model_id,
                )
                if request_messages != self.lc_messages:
                    self.lc_messages = request_messages
                    applied_strategies.append("micro")

                if not is_compressor:
                    max_retries = (
                        scheduler.config_manager.get_reactive_compact_config().get(
                            "maxRetryCount", 5
                        )
                    )
                    for _ in range(max_retries):
                        if not checker.hard_limit_exceeded(
                            messages=self.lc_messages,
                            model_override=self.model_id,
                        ):
                            break
                        changed = await _apply(CompressionDecision(
                            strategy=CompressionStrategy.REACTIVE,
                            reason="摘要及工具裁剪后仍超过模型硬窗口",
                        ))
                        if not changed:
                            break

            if applied_strategies:
                compressed_count = len(self.lc_messages)
                self._logger.info(
                    "渐进式压缩完成: 消息数量从 %s 更新为 %s, strategies=%s",
                    original_count,
                    compressed_count,
                    applied_strategies,
                )
                self._sync_context_snapshot(force=True)
                marker_strategy = (
                    "full" if "full" in applied_strategies
                    else applied_strategies[-1]
                )
                await self._insert_compression_marker(
                    strategy=marker_strategy,
                    original_count=original_count,
                    compressed_count=compressed_count,
                )
                await self.async_save()
                
        except Exception as e:
            self._logger.error(f"压缩检查失败: {e}", exc_info=True)
            # 压缩失败不影响正常流程

    def _serialize_lc_messages(
        self,
        lc_msgs: list[BaseMessage],
        *,
        use_display_content: bool = True,
    ) -> list[dict]:
        """将 LangChain 消息列表序列化为 OpenAI 标准 dict 列表。"""
        result = []
        for msg in lc_msgs:
            receipt = self._model_receipt(msg)
            if receipt is not None and receipt["state"] != "received":
                continue
            if isinstance(msg, SystemMessage):
                result.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                kwargs = getattr(msg, "additional_kwargs", {})
                entry = {
                    "role": "user",
                    "content": (
                        kwargs.get("display_content", msg.content)
                        if use_display_content
                        else msg.content
                    ),
                }
                if hasattr(msg, "name") and msg.name:
                    entry["name"] = msg.name
                if use_display_content:
                    for key in ("source", "injection_meta"):
                        if key in kwargs:
                            entry[key] = deepcopy(kwargs[key])
                    if is_steer_message(msg):
                        entry.update(steer_message_fields(msg))
                if receipt is not None:
                    entry["input_receipt"] = deepcopy(receipt)
                result.append(entry)
            elif isinstance(msg, AIMessage):
                entry = {"role": "assistant", "content": msg.content}
                if hasattr(msg, "name") and msg.name:
                    entry["name"] = msg.name
                tc = _serialize_tool_calls(msg)
                if tc:
                    entry["tool_calls"] = tc
                result.append(entry)
            elif isinstance(msg, ToolMessage):
                entry = {
                    "role": "tool",
                    "content": msg.content,
                }
                if hasattr(msg, "tool_call_id") and msg.tool_call_id:
                    entry["tool_call_id"] = msg.tool_call_id
                if use_display_content:
                    if getattr(msg, "status", None):
                        entry["status"] = msg.status
                    tool_status = getattr(msg, "additional_kwargs", {}).get(
                        "tool_status"
                    )
                    if tool_status:
                        entry["tool_status"] = tool_status
                result.append(entry)
        return result

    def get_model_input_messages(self) -> list[dict]:
        """返回当前会话下一次模型调用会使用的真实 LangChain 消息快照。"""
        return self._serialize_lc_messages(
            list(self.lc_messages),
            use_display_content=False,
        )

    def _sync_context_snapshot(self, force: bool = False) -> None:
        """
        将当前 lc_messages 序列化为 context.messages 快照（OpenAI 标准格式）。
        仅在压缩后或对话结束后调用，用于持久化和重启恢复。
        record 不受影响（永不压缩）。
        
        Args:
            force: 是否强制更新（用于压缩后正常的缩短场景）
        """
        if force:
            self.context["messages"] = self._serialize_lc_messages(self.lc_messages)
            return
        
        # 只增不减：只有当 lc_messages 比现有 context 更长时才更新
        # 防止异常导致的截断被固化
        current_ctx_count = len(self.context.get("messages", []))
        new_count = len([m for m in self.lc_messages if not isinstance(m, SystemMessage)])
        if new_count >= current_ctx_count:
            self.context["messages"] = self._serialize_lc_messages(self.lc_messages)

    async def _insert_compression_marker(
        self,
        strategy: str,
        original_count: int,
        compressed_count: int
    ) -> None:
        """
        在 record 末尾追加压缩标记消息（仅前端可见，不影响 lc_messages）。
        位置为触发压缩的时间线末尾，新对话自然出现在分隔线之下。

        Args:
            strategy: 压缩策略名 ("full" / "micro" / "reactive")
            original_count: 压缩前 lc_messages 消息数
            compressed_count: 压缩后 lc_messages 消息数
        """
        import re
        
        # 构建 event 数据
        event_data: dict = {
            "original_count": original_count,
            "compressed_count": compressed_count,
        }
        
        # FullCompact: 从 lc_messages 中提取摘要内容
        if strategy == "full":
            for msg in self.lc_messages:
                if isinstance(msg, AIMessage):
                    match = re.search(
                        r'<summary>(.*?)</summary>',
                        message_content_text(msg.content),
                        re.DOTALL,
                    )
                    if match:
                        event_data["summary"] = match.group(1).strip()
                    break
        
        await self._add_display_message("compression_divider",
                                        event=event_data,
                                        strategy=strategy)

