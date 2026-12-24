"""
工具调用鉴权层 - 通过 ToolNode 的 awrap_tool_call 机制实现统一前置检查

设计思路：
- 每种限制对应一个 ToolGuard 子类
- make_guarded_wrapper() 生成 awrap_tool_call 回调，传给 ToolNode
- 新增限制只需新建 Guard 子类并加入 guards 列表，无需修改其他代码

扩展示例：
    class RateLimitGuard(ToolGuard): ...
    class PermissionGuard(ToolGuard): ...
    class CostGuard(ToolGuard): ...
"""
import logging
import re
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable

from langchain_core.messages import ToolMessage

from src.core.types import GuardResult
from src.core.tool_envelope import tool_failure_content
from src.core.tool_errors import repeated_invalid_tool_result

logger = logging.getLogger(__name__)


class ToolGuard(ABC):
    """鉴权检查基类，每种限制继承它"""

    @abstractmethod
    def check(self, state: dict, tool_call: dict) -> GuardResult:
        """
        检查单个 tool_call 是否允许执行。

        Args:
            state: 当前 AgentState（dict 形式）
            tool_call: 包含 name, args, id 的工具调用字典

        Returns:
            GuardResult: allowed=True 通过，allowed=False 拒绝并附带 reason
        """
        ...


class RoundsGuard(ToolGuard):
    """工具调用轮次限制：remaining_rounds <= 0 时拒绝"""

    def check(self, state: dict, tool_call: dict) -> GuardResult:
        remaining = state.get("remaining_rounds")
        if remaining is None:
            remaining = 0
        if remaining <= 0:
            # 提取追踪信息用于日志
            session_id = state.get("session_id", "unknown")
            agent_type = state.get("agent_type", "unknown")
            tool_name = tool_call.get("name", "unknown")
            metadata = state.get("metadata", {})
            max_rounds = metadata.get("max_rounds", "unknown")

            logger.warning(
                f"工具调用被轮次限制拒绝 | "
                f"session_id={session_id} | "
                f"agent_type={agent_type} | "
                f"tool={tool_name} | "
                f"max_rounds={max_rounds} | "
                f"remaining_rounds={remaining}"
            )

            return GuardResult(
                allowed=False,
                reason="工具调用次数已达本轮上限，无法继续执行。请根据已有信息直接回复用户。",
            )
        return GuardResult(allowed=True)


_INTEGER_TEXT = re.compile(r"[+-]?[0-9]+")


def _schema_types(schema: Any) -> set[str]:
    if not isinstance(schema, dict):
        return set()
    declared = schema.get("type")
    types = {declared} if isinstance(declared, str) else set(declared) if isinstance(declared, list) else set()
    for key in ("anyOf", "oneOf"):
        for option in schema.get(key) or ():
            types |= _schema_types(option)
    return types


def coerce_integer_strings(tool, tool_call: dict) -> dict:
    """Turn pure integer strings into integers for top-level integer-only parameters."""
    args = tool_call.get("args")
    try:
        properties = getattr(tool, "args", None) if tool is not None else None
    except Exception:  # A tool whose schema cannot be rendered keeps its arguments untouched.
        properties = None
    if not isinstance(args, dict) or not isinstance(properties, dict):
        return tool_call
    changed = {}
    for name, value in args.items():
        if not isinstance(value, str) or not _INTEGER_TEXT.fullmatch(value.strip()):
            continue
        types = _schema_types(properties.get(name))
        if "integer" in types and "string" not in types:
            changed[name] = int(value.strip())
    return {**tool_call, "args": {**args, **changed}} if changed else tool_call


def make_guarded_wrapper(guards: list[ToolGuard] | None = None):
    """
    生成 awrap_tool_call 回调，供 ToolNode 使用。

    Args:
        guards: 鉴权检查链列表，按顺序执行，任一拒绝即短路返回错误

    Returns:
        异步拦截器函数，签名符合 ToolNode.awrap_tool_call 要求
    """
    _guards = guards or [RoundsGuard()]

    async def _awrap(request, execute):
        state = request.state
        tool_call = request.tool_call

        # 提取追踪信息
        session_id = state.get("session_id", "unknown")
        agent_type = state.get("agent_type", "unknown")
        tool_name = tool_call.get("name", "unknown")

        from src.core.tool_scope import tool_matches_session
        from src.session.context import get_session_context
        if not tool_matches_session(request.tool, get_session_context()):
            return ToolMessage(
                content=tool_failure_content("failed_precondition", "tool_scope_mismatch",
                                             "此工具不适用于当前会话，请使用其他可用工具继续。", "stop"),
                tool_call_id=tool_call.get("id", ""), name=tool_name, status="error")

        for guard in _guards:
            result = guard.check(state, tool_call)
            if not result.allowed:
                logger.warning(
                    f"工具调用被拒绝 | "
                    f"session_id={session_id} | "
                    f"agent_type={agent_type} | "
                    f"tool={tool_name} | "
                    f"guard={guard.__class__.__name__} | "
                    f"reason={result.reason}"
                )
                code, reason = (("resource_exhausted", "tool_round_limit") if isinstance(guard, RoundsGuard)
                                else ("permission_denied", "tool_guard_rejected"))
                return ToolMessage(
                    content=tool_failure_content(code, reason, result.reason or "工具调用未被允许执行。", "stop"),
                    tool_call_id=tool_call.get("id", ""),
                    name=tool_name,
                    status="error",
                )

        repeated = repeated_invalid_tool_result(state.get("messages") or [], tool_call)
        if repeated is not None:
            return repeated
        coerced = coerce_integer_strings(request.tool, tool_call)
        if coerced is not tool_call:
            request = request.override(tool_call=coerced)

        # 所有 guard 通过，正常执行
        logger.debug(
            f"工具调用通过鉴权 | "
            f"session_id={session_id} | "
            f"agent_type={agent_type} | "
            f"tool={tool_name}"
        )
        from src.core.tool_results import normalize_core_tool_result
        from src.session.context import tool_call_context
        timing = {}
        if getattr(get_session_context().get("session"), "_checkpoint_run", None) is not None:
            import time
            import src.config as config
            timing = {"started_at": time.monotonic(), "timeout_seconds": config.SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_OVERRIDES.get(
                tool_name, config.SESSION_CHECKPOINT_SYNC_TOOL_TIMEOUT_SECONDS,
            )}
        with tool_call_context(str(tool_call.get("id") or ""), tool_name=tool_name, **timing):
            from src.core.tool_execution import run_managed_async
            result = await run_managed_async(execute, request, operation=tool_name)
            return normalize_core_tool_result(request.tool, result)

    return _awrap
