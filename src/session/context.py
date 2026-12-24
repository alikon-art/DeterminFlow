"""
Session 运行时上下文 — 基于 Python contextvars 的线程/协程安全上下文传递。

工具在执行时通过 get_session_context() 动态获取当前会话信息，
无需在工具创建时通过闭包预捕获 session_id、workspace_path 等参数。
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from collections.abc import Iterator

_session_ctx: contextvars.ContextVar[dict] = contextvars.ContextVar("session_ctx", default={})

VALID_RUNTIME_SCOPES = frozenset({"interactive", "workflow"})


def set_session_context(**kwargs) -> None:
    """设置当前协程的 session 上下文。
    
    应在 session._invoke_graph() 开头调用，graph 执行期间工具的
    get_session_context() 即可读取到设置的值。
    """
    _session_ctx.set(kwargs)


def get_session_context() -> dict:
    """获取当前协程的 session 上下文。

    最小契约（由 AgentSession._invoke_graph 写入，模型不可改）：
        session_id: str
        workspace_path: str
        parent_id: str | None
        agent_type: str
            调用方 Agent 类型。缺失或空值视为无身份。
        runtime_scope: "interactive" | "workflow"
            可靠的 workflow 状态。不要用 session_type、workflow_id
            或 on_node_complete 推断。
        on_node_complete: callable | None
            仅 workflow node 场景。

    常见附加字段（不属于身份判定的最小集）：
        session_type, workflow_id, task_id, lifecycle_profile,
        resource_owner, external_ref, scope_hash, model_id, on_reject_upstream。
        tool_call_id 在单工具执行期间提供原模型调用 ID，可作为幂等键；
        Core 只传递，不去重，不将它加入模型工具参数。
    """
    return _session_ctx.get()


@contextmanager
def tool_call_context(tool_call_id: str, *, tool_name: str = "", started_at: float | None = None,
                      timeout_seconds: float | None = None) -> Iterator[None]:
    """Pass the model's stable ID as an idempotency key; never deduplicate.

    Each parallel tool gets a context-local copy, including Core's plugin tool
    wrappers. Tools opt into idempotency using this ID or InjectedToolCallId.
    """
    timing = ({"tool_started_at": started_at, "tool_timeout_seconds": timeout_seconds}
              if started_at is not None else {})
    token = _session_ctx.set({**get_session_context(), "tool_call_id": tool_call_id, "tool_name": tool_name, **timing})
    try:
        yield
    finally:
        _session_ctx.reset(token)


def get_calling_agent_identity() -> tuple[str, str] | None:
    """读取调用方 Agent 身份。缺少或非法时返回 None，由调用方失败关闭。

    Returns:
        (agent_type, runtime_scope)；runtime_scope 仅为 interactive 或 workflow。
    """
    ctx = get_session_context()
    if not isinstance(ctx, dict) or not ctx:
        return None
    agent_type = ctx.get("agent_type")
    runtime_scope = ctx.get("runtime_scope")
    if not isinstance(agent_type, str) or not agent_type.strip():
        return None
    if not isinstance(runtime_scope, str) or runtime_scope not in VALID_RUNTIME_SCOPES:
        return None
    return agent_type.strip(), runtime_scope
