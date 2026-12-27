"""
LangGraph 图构建器 - 构建统一的 Agent StateGraph

所有 Agent（Main/Sub）共用 llm ↔ tools 图；检查点模式按工具分派原生任务后汇合。
鉴权层通过 ToolNode 的 awrap_tool_call 机制实现。
"""
import asyncio
import logging
import warnings
from typing import Literal

from langchain_core.callbacks.manager import adispatch_custom_event
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.types import Send

from src.core.model_output_integrity import (
    ModelOutputIntegrityError,
    require_routable_model_output,
)
from src.core.portable_model_history import assistant_replay_metadata
from src.core.state import AgentState
from src.core.tool_guard import RoundsGuard, make_guarded_wrapper
from src.core.tool_resolution import route_after_tools
from src.core.tool_schema import bind_agent_tools
from src.core.tool_errors import (
    handle_tool_validation_error, last_batch_repeated_invalid, stopped_tool_response,
)

# 导入 llm_client 以确保 monkey patch 被应用（必须在使用 ChatOpenAI 之前）
import src.core.llm_client  # noqa: F401

logger = logging.getLogger(__name__)


# ============================================================
# 条件路由函数
# ============================================================

def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    """
    条件路由：检查 LLM 是否返回了 tool_calls，且轮次未耗尽。

    当 remaining_rounds <= 0 时，即使 LLM 返回 tool_calls 也直接终止，
    避免 Guard 拦截 → LLM 重试 → 再拦截的无限循环导致触发 recursion_limit。
    """
    messages = state["messages"]

    if not messages:
        return "__end__"

    last_message = messages[-1]

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        remaining = state.get("remaining_rounds") or 0
        if remaining <= 0:
            # 提取详细的追踪信息
            session_id = state.get("session_id", "unknown")
            agent_type = state.get("agent_type", "unknown")
            tool_names = [tc.get("name", "unknown") for tc in last_message.tool_calls]
            metadata = state.get("metadata", {})
            max_rounds = metadata.get("max_rounds", "unknown")
            
            logger.warning(
                f"轮次已耗尽，终止工具调用循环 | "
                f"session_id={session_id} | "
                f"agent_type={agent_type} | "
                f"max_rounds={max_rounds} | "
                f"remaining_rounds={remaining} | "
                f"pending_tools={tool_names}"
            )
            return "__end__"
        return "tools"

    return "__end__"


# ============================================================
# 节点函数工厂
# ============================================================

_MAX_TOOL_CALL_REPAIRS = 2


def _warn_invalid_calls(calls: list, session_id: str, model_id: str | None, attempt: int, code: str) -> None:
    logger.warning(
        "模型工具调用格式错误 | session_id=%s | model_id=%s | repair_attempt=%d | code=%s | calls=%s",
        session_id, model_id, attempt, code,
        [{
            "name": call.get("name"), "id": call.get("id"),
            "error": (call.get("error") or "")[:300],
            "args": (call.get("args") or "")[:500],
            "args_length": len(call.get("args") or ""),
        } for call in calls],
    )


def _tool_call_feedback(response: AIMessage, attempt: int) -> list:
    """只回放可配对的占位调用，避免把供应商原始 tool_calls 再发回去。"""
    calls = []
    errors = []
    for index, invalid in enumerate(response.invalid_tool_calls):
        name = invalid.get("name") or "unknown"
        call_id = invalid.get("id") or f"invalid_{attempt}_{index}"
        calls.append({"id": call_id, "name": name, "args": {}})
        detail = (invalid.get("error") or "")[:300]
        errors.append(ToolMessage(
            tool_call_id=call_id, name=name, status="error",
            content=f"工具 {name} 参数不是合法 JSON，未执行。解析错误：{detail}\n"
                    "请重新发起该调用，并给出完整合法的 JSON 参数。",
        ))
    return [
        AIMessage(
            content=response.content,
            additional_kwargs=assistant_replay_metadata(response.additional_kwargs),
            tool_calls=calls,
        ),
        *errors,
    ]


def _make_llm_node(llm: BaseChatModel, tools: list[BaseTool]):
    """创建 LLM 节点函数。

    注意：流式 token 推送不再在此处通过 event_bus 硬编码，
    而是由上层 session.send_message() 通过 astream_events 统一处理。
    此节点仅负责调用 LLM 并返回完整响应。
    """
    llm_with_tools = bind_agent_tools(llm, tools)

    async def llm_node(state: AgentState) -> dict:
        from src.agent.session_checkpoint import checkpoint_enabled
        from src.session.context import get_session_context
        session = get_session_context().get("session")
        checkpoint_active = checkpoint_enabled(session)
        if checkpoint_active:
            from src.agent.checkpoint_storage import require_checkpoint_available
            await require_checkpoint_available()
        messages = state["messages"]
        session_id = state.get("session_id", "unknown")
        from src.agent.session_follow_ups import STEER_DELIVERY, STEER_SETTLEMENT
        owner = session if session_id == getattr(session, "session_id", None) else None
        taken = await owner._take_steers() if getattr(owner, "active_turn_id", None) else []
        # 会话间消息与用户追加在同一个取件点取出，状态各自保存。
        merged = await owner._take_session_messages() if getattr(owner, "active_turn_id", None) else []
        replay = getattr(owner, "_retry_steers", [])
        if replay:
            owner._retry_steers = []
        steers = [*replay, *(owner._order_turn_inputs(taken, merged) if merged else taken)]
        if steers:
            await adispatch_custom_event(STEER_DELIVERY, steers)
            messages = [*messages, *steers]
        agent_type = state.get("agent_type", "unknown")
        from src.core.tool_scope import available_session_tools
        current_llm_with_tools = llm_with_tools
        current_tools = available_session_tools(tools, get_session_context())
        if len(current_tools) != len(tools):
            current_llm_with_tools = bind_agent_tools(llm, current_tools)

        # [防御层] 调用 LLM 前清理不完整的 tool_calls/tool 配对。
        # 注意：_sanitize_tool_pairs 仅处理「全局 ID 匹配」——即 AIMessage 的 tool_call_id
        # 在整个消息列表中是否至少有一个对应的 ToolMessage。但它不检查「ToolMessage 是否紧跟在
        # 对应的 AIMessage 之后」——OpenAI API 严格要求 tool 消息必须直接跟在有 tool_calls 的
        # assistant 消息之后，中间不能插入其他 AIMessage 或 HumanMessage。
        # 因此此处还需要额外做顺序校验 + 修复。
        from src.core.utils import _sanitize_tool_pairs, _sanitize_tool_pairs_strict, _diff_sanitize
        messages_before = messages
        messages = _sanitize_tool_pairs_strict(messages)
        # 诊断：记录首次 sanitize 触发（同一 session 只记录一次详情，避免刷屏）
        removed_count = len(messages_before) - len(messages)
        if removed_count > 0:
            warn_key = f"_sanitize_warned_{session_id}"
            if not getattr(_make_llm_node, warn_key, False):
                setattr(_make_llm_node, warn_key, True)
                removed_desc = _diff_sanitize(messages_before, messages)
                logger.warning(
                    f"[防御层] strict sanitize 移除了 {removed_count} 条消息（后续同类告警仅计数）| "
                    f"session_id={session_id} | agent_type={agent_type} | "
                    f"removed={removed_desc}"
                )
            else:
                logger.debug(
                    f"[防御层] strict sanitize 移除了 {removed_count} 条消息 | "
                    f"session_id={session_id} | agent_type={agent_type}"
                )

        from src.compression.checker import CompressionStrategy, get_compression_checker
        from src.compression.errors import ContextWindowExceededError
        from src.compression.config import get_compression_config_manager
        from src.compression.strategies.micro import MicroCompactStrategy
        from src.compression.strategies.reactive import ReactiveCompactStrategy
        from src.compression.utils import estimate_messages_tokens
        from src.core.model_manager import DEFAULT_MAX_CONTEXT_TOKENS, get_model_manager

        metadata = state.get("metadata", {})
        model_override = metadata.get("model_id")
        model_info = get_model_manager().get_model_info(model_override)
        max_context_tokens = model_info.get(
            "maxContextTokens", DEFAULT_MAX_CONTEXT_TOKENS
        )
        micro_strategy = MicroCompactStrategy()
        reactive_strategy = ReactiveCompactStrategy()
        checker = get_compression_checker()

        is_compressor = agent_type == "compressor"
        # 关闭压缩的会话：超过窗口直接失败，不做请求级裁剪或丢轮重试。
        compression_disabled = bool(getattr(session, "disable_compression", False))

        def _fail_if_over_window(candidate: list) -> None:
            estimated = estimate_messages_tokens(candidate, model=model_override)
            if estimated > max_context_tokens:
                raise ContextWindowExceededError(estimated, max_context_tokens)

        def _fit_request(candidate: list) -> list:
            if compression_disabled:
                _fail_if_over_window(candidate)
            elif estimate_messages_tokens(candidate, model=model_override) > max_context_tokens:
                return micro_strategy.compact_for_request(
                    candidate, max_context_tokens=max_context_tokens, model=model_override,
                )
            return candidate

        request_messages = list(messages)
        recovery_final = last_batch_repeated_invalid(messages)
        request_messages = _fit_request(request_messages)

        from src.core.llm_client import suppress_llm_wrapper_retry
        from src.core.model_step_retry import (
            ModelRetryAborted,
            active_model_retry_budget,
            create_turn_retry_budget,
            handle_llm_node_retry_error,
            run_unless_aborted,
            should_enable_model_step_retry,
        )

        max_retries = get_compression_config_manager().get_reactive_compact_config().get(
            "maxRetryCount", 5
        )
        retry_count = 0
        node_retry_enabled = should_enable_model_step_retry(session, agent_type=agent_type)
        retry_budget = active_model_retry_budget() if node_retry_enabled else None
        if node_retry_enabled and retry_budget is None:
            retry_budget = create_turn_retry_budget()
        model_retry_attempt = 0
        repair_attempt = 0
        while True:
            sent_messages = None
            model_invoked = False
            attempt_started = 0.0
            try:
                # Reserve the last model round for an answer, without advertising
                # tools that the graph no longer has budget to execute.
                selected_llm = (
                    llm if recovery_final or (state.get("remaining_rounds") or 0) <= 1 else current_llm_with_tools
                )
                from src.core.image_delivery import hydrate_images_for_request
                # Image bytes stay off the persisted/compressed transcript. Budget
                # them, then hydrate only the request copy sent to this model.
                sent_messages = await hydrate_images_for_request(
                    request_messages, model_override=model_override,
                )
                call_kwargs = {}
                checkpoint_usage = None
                checkpoint_session = get_session_context().get("session") if checkpoint_active else None
                if checkpoint_session is not None:
                    from langchain_core.runnables.config import ensure_config, merge_configs
                    from src.agent.session_checkpoint import CheckpointUsageCallback
                    checkpoint_usage = CheckpointUsageCallback()
                    call_kwargs["config"] = merge_configs(
                        ensure_config(), {"callbacks": [checkpoint_usage]},
                    )
                from src.core.tool_execution import run_managed_async
                attempt_started = retry_budget.now() if retry_budget is not None else 0.0
                model_invoked = True
                # 压缩在主循环处理 ModelRetryAborted 的范围之外，不参与打断。
                abort_signal = None if is_compressor else getattr(session, "_model_wait_abort_event", None)
                with suppress_llm_wrapper_retry(node_retry_enabled):
                    response = await run_unless_aborted(
                        abort_signal, run_managed_async,
                        selected_llm.ainvoke, sent_messages, operation="__model__", is_model=True, **call_kwargs,
                    )
                model_invoked = False
                if retry_budget is not None:
                    retry_budget.record_success()
                if checkpoint_session is not None:
                    # The provider wrapper has now stamped request IDs and run
                    # its existing observer. Dedupe that row, or record an
                    # unwrapped model, before the native state is committed.
                    await checkpoint_session._record_direct_model_attempt({
                        "run_id": checkpoint_usage.run_id,
                        "usage_metadata": getattr(response, "usage_metadata", None),
                        "response_metadata": getattr(response, "response_metadata", {}),
                    })
            except Exception as exc:
                if isinstance(exc, ModelRetryAborted):
                    raise
                if sent_messages is not None and hasattr(session, "_safety_diagnostic_request"):
                    session._safety_diagnostic_request = (exc, sent_messages)
                if isinstance(exc, ContextWindowExceededError):
                    raise
                decision = checker.error_check(exc, request_messages)
                if compression_disabled and decision.strategy == CompressionStrategy.REACTIVE:
                    raise ContextWindowExceededError(
                        estimate_messages_tokens(request_messages, model=model_override),
                        max_context_tokens,
                    ) from exc
                if decision.strategy != CompressionStrategy.REACTIVE:
                    if model_invoked and node_retry_enabled and retry_budget is not None:
                        retried = await handle_llm_node_retry_error(
                            exc,
                            budget=retry_budget,
                            consecutive_attempt=model_retry_attempt + 1,
                            attempt_started=attempt_started,
                            session=session,
                            session_id=session_id,
                            agent_type=agent_type,
                        )
                        if retried:
                            model_retry_attempt += 1
                            continue
                    raise
                if is_compressor or retry_count >= max_retries:
                    raise

                # 错误后的第一优先级仍是工具结果裁剪；只有没有更多工具内容
                # 可裁时，才从 checkpoint 后逐次丢弃一个完整历史轮次。
                next_messages = micro_strategy.compact_for_request(
                    request_messages,
                    max_context_tokens=max_context_tokens,
                    model=model_override,
                )
                if next_messages == request_messages:
                    next_messages = reactive_strategy.discard_oldest_round(
                        request_messages
                    )
                if next_messages == request_messages:
                    raise

                retry_count += 1
                request_messages = next_messages
                logger.warning(
                    "LLM 上下文超限，仅重试当前请求: session_id=%s "
                    "agent_type=%s retry=%s/%s messages=%s",
                    session_id,
                    agent_type,
                    retry_count,
                    max_retries,
                    len(request_messages),
                )
                continue

            # 在传输重试之外检查每次已计量的回复，保留截断和异常结束的优先级。
            invalid_calls = getattr(response, "invalid_tool_calls", None)
            try:
                require_routable_model_output(response)
            except ModelOutputIntegrityError as exc:
                if invalid_calls:
                    _warn_invalid_calls(invalid_calls, session_id, model_override, repair_attempt, exc.code)
                else:
                    logger.warning("模型输出未进入路由 | session_id=%s | code=%s", session_id, exc.code)
                if exc.code == "model_output_invalid_tool_call" and repair_attempt < _MAX_TOOL_CALL_REPAIRS:
                    repair_attempt += 1
                    request_messages = _fit_request([
                        *request_messages, *_tool_call_feedback(response, repair_attempt),
                    ])
                    continue
                raise
            if invalid_calls:
                _warn_invalid_calls(invalid_calls, session_id, model_override, repair_attempt, "mixed")
            if repair_attempt:
                logger.info("模型工具调用修正成功 | session_id=%s | repair_attempt=%d", session_id, repair_attempt)
            break

        if taken and getattr(session, "_checkpoint_saver", None) is None:
            confirmed = asyncio.get_running_loop().create_future()
            await adispatch_custom_event(STEER_SETTLEMENT, (taken, response, confirmed))
            await confirmed
        if merged and getattr(session, "_checkpoint_saver", None) is None:
            from src.agent.session_merge import MERGE_SETTLEMENT
            confirmed = asyncio.get_running_loop().create_future()
            await adispatch_custom_event(MERGE_SETTLEMENT, (merged, response, confirmed))
            await confirmed

        remaining = state.get("remaining_rounds") or 0
        if isinstance(response, AIMessage) and response.tool_calls:
            stop_code = None
            if recovery_final:
                stop_code = "tool_recovery_stopped"
            elif remaining <= 1:
                stop_code = "tool_round_limit"
            if stop_code:
                logger.warning("工具调用停止 | session_id=%s | reason=%s", session_id, stop_code)
                return {
                    "messages": [*steers, *stopped_tool_response(response, stop_code)],
                    "remaining_rounds": 0,
                    **({"session_usage": checkpoint_session.checkpoint_usage_snapshot()} if checkpoint_session is not None else {}),
                }
            remaining -= 1

        return {
            "messages": [*steers, response],
            "remaining_rounds": remaining,
            **({"session_usage": checkpoint_session.checkpoint_usage_snapshot()} if checkpoint_session is not None else {}),
        }

    return llm_node


# ============================================================
# 统一 Graph 构建
# ============================================================

def build_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    max_rounds: int = 10,
    *,
    checkpointed: bool | None = None,
) -> StateGraph:
    """
    统一构建 Agent 的 StateGraph（llm ↔ tools，检查点模式增加原生任务汇合）。

    所有 Agent 共用同一 Graph 结构，不再区分 Main/Sub。

    Args:
        llm: LLM 客户端
        tools: 绑定的工具列表
        max_rounds: 最大工具调用轮次（信息性参数，实际由 state.remaining_rounds 控制）
        checkpointed: 当前 Session 的类型开关结果；None 使用独立会话开关

    Returns:
        未编译的 StateGraph，调用方需 .compile() 后使用
    """
    from src.agent.session_checkpoint import checkpoint_enabled
    if checkpointed is None:
        checkpointed = checkpoint_enabled()
    # 工具去重：确保工具名称唯一，避免 API 400 错误
    unique_tools = {}
    for tool in tools:
        if tool.name in unique_tools:
            logger.warning(f"检测到重复工具: {tool.name}，已跳过")
            continue
        unique_tools[tool.name] = tool
    
    deduplicated_tools = list(unique_tools.values())
    if checkpointed:
        from src.core.tool_execution import track_sync_tools
        deduplicated_tools = track_sync_tools(deduplicated_tools)
    
    if len(deduplicated_tools) < len(tools):
        logger.warning(f"工具去重：原始 {len(tools)} 个，去重后 {len(deduplicated_tools)} 个")
    
    llm_node = _make_llm_node(llm, deduplicated_tools)

    # 使用 ToolNode 原生的 awrap_tool_call 机制注入鉴权层。
    # handle_tool_validation_error 必须自行区分校验/运行异常：LangGraph 的
    # wrapper catch-all 不会按 handler 注解过滤类型。
    guarded_wrapper = make_guarded_wrapper([RoundsGuard()])
    if checkpointed:
        original_wrapper = guarded_wrapper

        async def guarded_wrapper(request, execute):
            from src.session.context import get_session_context
            if checkpoint_enabled(get_session_context().get("session")):
                from src.agent.checkpoint_storage import require_checkpoint_available
                await require_checkpoint_available()
            return await original_wrapper(request, execute)

    tool_node = ToolNode(
        deduplicated_tools,
        awrap_tool_call=guarded_wrapper,
        handle_tool_errors=handle_tool_validation_error,
    )

    graph = StateGraph(AgentState)

    graph.add_node("llm", llm_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("llm")

    def dispatch_tools(state):
        if should_continue(state) != "tools":
            return "__end__"
        # A native task per call gives successful siblings their own pending
        # writes. All calls still run concurrently, as in ToolNode's gather.
        return [Send("tools", [{**call, "type": "tool_call"}])
                for call in state["messages"][-1].tool_calls]

    graph.add_conditional_edges(
        "llm",
        dispatch_tools if checkpointed else should_continue,
        {
            "tools": "tools",
            "__end__": END,
        },
    )

    after_tools = "tools"
    if checkpointed:
        # Join the native sibling tasks before deciding whether any tool needs
        # external resolution. A per-task branch could otherwise run the model
        # while another sibling's pending marker is still being committed.
        graph.add_node("tools_complete", lambda state: {})
        graph.add_edge("tools", "tools_complete")
        after_tools = "tools_complete"
    graph.add_conditional_edges(
        after_tools,
        route_after_tools,
        {
            "llm": "llm",
            "__end__": END,
        },
    )

    logger.info(f"Agent Graph 已构建: {len(deduplicated_tools)} 个工具, 最大 {max_rounds} 轮")

    return graph


# ============================================================
# 兼容性别名（供渐进式迁移使用，后续可移除）
# ============================================================

def build_main_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    max_rounds: int = 5,
) -> StateGraph:
    """兼容性别名 → build_graph()"""
    warnings.warn(
        "build_main_graph() 已弃用，请使用 build_graph()",
        DeprecationWarning,
        stacklevel=2,
    )
    return build_graph(llm=llm, tools=tools, max_rounds=max_rounds)


def build_sub_graph(
    llm: BaseChatModel,
    tools: list[BaseTool],
    max_rounds: int = 10,
) -> StateGraph:
    """兼容性别名 → build_graph()"""
    warnings.warn(
        "build_sub_graph() 已弃用，请使用 build_graph()",
        DeprecationWarning,
        stacklevel=2,
    )
    return build_graph(llm=llm, tools=tools, max_rounds=max_rounds)
