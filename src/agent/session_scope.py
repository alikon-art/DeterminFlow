"""会话作用域判定（第二期方案 3.0）。

工具组装、工具桥、执行时检查统一使用这里的两个判定函数，原生和 CLI 会话都适用。
"""
from __future__ import annotations

from typing import Any


def is_interactive_main(session: Any) -> bool:
    """判断会话是否为交互主会话（原生或 CLI，含 agent 用 start_session 开出的独立主会话）。"""
    if session is None:
        return False
    if getattr(session, "session_type", None) != "main":
        return False
    if getattr(session, "runtime_scope", None) != "interactive":
        return False
    from src.agent.session_checkpoint import checkpoint_kind

    if checkpoint_kind(session) == "cron":
        return False
    return True


def is_interactive_delegated_sub(session: Any) -> bool:
    """判断会话是否为交互中派出的子代理（排除工作流节点与定时任务）。"""
    if session is None:
        return False
    if getattr(session, "session_type", None) != "sub":
        return False
    if getattr(session, "runtime_scope", None) != "interactive":
        return False
    from src.agent.checkpoint_branch_runtime import workflow_history_source
    from src.agent.session_checkpoint import checkpoint_kind

    if checkpoint_kind(session) == "cron":
        return False
    if workflow_history_source(session):
        return False
    return True
