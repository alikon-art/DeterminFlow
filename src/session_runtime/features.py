"""按能力、Core 实现和会话资格推导 DF 功能。"""
from __future__ import annotations

import os

from src.extension_api import (
    APPROVAL_REQUESTS,
    HISTORY_DF_OWNED,
    HISTORY_REWIND,
    METERING_PER_CALL,
    RECOVERY_STRICT,
    SESSION_FORK,
    TERMINAL_TAKEOVER,
    TOOLS_INJECT,
    TURN_INTERRUPT,
    TURN_STEER,
)
from src.session_runtime.registry import RegisteredRuntime

FEATURE_REQUIREMENTS = {
    "history_authority": (HISTORY_DF_OWNED,),
    "compression": (HISTORY_DF_OWNED,),
    "inspection": (HISTORY_DF_OWNED,),
    "branching": (SESSION_FORK,),
    "per_call_metering": (METERING_PER_CALL,),
    "turn_guards": (HISTORY_DF_OWNED,),
    "workflow_node": (HISTORY_DF_OWNED, RECOVERY_STRICT, METERING_PER_CALL),
    "roundtable_seat": (HISTORY_DF_OWNED,),
    "production": (),
    "interrupt": (TURN_INTERRUPT,),
    "tool_injection": (TOOLS_INJECT,),
    "terminal_takeover": (TERMINAL_TAKEOVER,),
    "approval_requests": (APPROVAL_REQUESTS,),
    "steer": (TURN_STEER,),
    "queue": (),
    "rewind": (HISTORY_REWIND,),
}

CAPABILITY_FLAGS = tuple(FEATURE_REQUIREMENTS)[:9]

_CORE_IMPLEMENTED = {
    False: frozenset((*CAPABILITY_FLAGS, "interrupt", "tool_injection", "approval_requests", "rewind", "queue", "steer")),
    True: frozenset({"production", "interrupt", "tool_injection", "terminal_takeover", "approval_requests"}),
}

_CLI_FEATURE_REASONS = {
    "branching": "编辑分叉与检查点分支暂不适用于 CLI 会话",
    "workflow_node": "Workflow 节点不能使用 CLI 委托运行时",
    "roundtable_seat": "圆桌席位不能使用 CLI 委托运行时",
    "production": "CLI 委托运行时只在本机调用使用者自己安装并登录的官方 CLI",
}


def derive_runtime_features(
    entry: RegisteredRuntime | None,
    *,
    unavailable_reason: str | None = None,
    ineligible_reason: str | None = None,
) -> tuple[dict[str, bool], dict[str, str]]:
    if unavailable_reason or entry is None:
        reason = unavailable_reason or "会话运行时未登记"
        return dict.fromkeys(FEATURE_REQUIREMENTS, False), dict.fromkeys(FEATURE_REQUIREMENTS, reason)
    declared = entry.declaration.capabilities
    delegated = entry.declaration.execution is not None
    reasons = {}
    for feature, required in FEATURE_REQUIREMENTS.items():
        missing = [key for key in required if key not in declared]
        if missing:
            reason = "运行时未声明能力：" + "、".join(missing)
        elif feature not in _CORE_IMPLEMENTED[delegated]:
            reason = "Core 尚未为此类运行时实现该功能"
        elif delegated and feature == "production":
            reason = _CLI_FEATURE_REASONS[feature]
        else:
            reason = ineligible_reason
        if delegated and (missing or feature not in _CORE_IMPLEMENTED[delegated]):
            reason = _CLI_FEATURE_REASONS.get(feature, reason)
        if reason is not None:
            reasons[feature] = reason
    return {feature: feature not in reasons for feature in FEATURE_REQUIREMENTS}, reasons


class CliRuntimeNotEligible(RuntimeError):
    """CLI 委托运行时在该入口不可用。"""

    code = "cli_runtime_not_eligible"


def cli_environment_reason(*, enabled: bool | None = None, runtime_role: str | None = None) -> str | None:
    if enabled is None:
        from src import config

        enabled = config.CLI_AGENT_SESSIONS_ENABLED
    if not enabled:
        return "CLI 委托运行时已在本环境禁用"
    role = runtime_role if runtime_role is not None else os.getenv("DETERMINFLOW_RUNTIME_ROLE", "controller")
    if role != "controller":
        return "只有本机 Controller 进程可以拉起 CLI 委托运行时"
    return None


def cli_runtime_ineligibility_reason(
    *,
    session_type: str,
    runtime_scope: str,
    is_workflow_node: bool = False,
    checkpoint_kind: str | None = None,
    lifecycle_profile: str = "task",
    enabled: bool | None = None,
    runtime_role: str | None = None,
) -> str | None:
    reason = cli_environment_reason(enabled=enabled, runtime_role=runtime_role)
    if reason is not None:
        return reason
    if is_workflow_node or runtime_scope != "interactive":
        return "Workflow 节点不能使用 CLI 委托运行时"
    if checkpoint_kind == "cron":
        return "Cron 自动化不能使用 CLI 委托运行时"
    if lifecycle_profile != "task":
        return "历史续聊会话不能使用 CLI 委托运行时"
    if session_type not in {"main", "sub"}:
        return "只有 Main 与 Sub 会话可以选择 CLI 委托运行时"
    return None


def assert_cli_runtime_eligible(**kwargs) -> None:
    reason = cli_runtime_ineligibility_reason(**kwargs)
    if reason is not None:
        raise CliRuntimeNotEligible(reason)


def terminal_root_eligible(
    *, runtime_scope: str, lifecycle_profile: str, checkpoint_kind: str | None,
) -> bool:
    return runtime_scope == "interactive" and lifecycle_profile == "task" and checkpoint_kind != "cron"
