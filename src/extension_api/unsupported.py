"""Plugin surfaces the community edition does not offer, refused by name."""

from __future__ import annotations

from collections.abc import Iterable

_REGISTRATION_METHODS = {
    "add_memory_provider": "记忆",
    "add_memory_scope_authorizer": "记忆",
    "add_memory_capacity_guard": "记忆",
    "add_workspace_provider": "持久工作区",
    "add_workspace_scope_authorizer": "持久工作区",
    "add_middleware": "插件中间件",
    "add_model_call_meter": "模型调用计量",
    "add_inference_context_provider": "推理上下文",
}
_WORKFLOW_RUNTIME_METHODS = {
    "resume_checkpoint_session": "检查点会话控制",
    "stop_checkpoint_session": "检查点会话控制",
    "checkpoint_session_status": "检查点会话控制",
    "wait_for_task_update": "等待任务更新",
}
_TASK_OPTIONS = {
    "node_model_overrides": "任务级模型配置",
    "node_model_params_overrides": "任务级模型配置",
    "execution_budget": "任务级执行预算",
}
# The part of a declared capability before the first dot, as in "memory.provider".
_CAPABILITY_NAMESPACES = {
    "memory": "记忆",
    "workspace": "持久工作区",
}


def _refusal(surface: str, name: str) -> str:
    return f"社区版不提供这项扩展面：{surface}（{name}）"


def reject_unsupported_capabilities(capabilities: Iterable[str]) -> None:
    for capability in capabilities:
        surface = _CAPABILITY_NAMESPACES.get(capability.partition(".")[0])
        if surface is not None:
            raise ValueError(_refusal(surface, capability))


def reject_unsupported_task_options(options: Iterable[str]) -> None:
    for option in options:
        surface = _TASK_OPTIONS.get(option)
        if surface is not None:
            raise ValueError(_refusal(surface, option))


def missing_method_message(owner: str, name: str) -> str:
    """Explain a missing registration or facade method to the Plugin that called it."""
    surface = _REGISTRATION_METHODS.get(name) or _WORKFLOW_RUNTIME_METHODS.get(name)
    if surface is not None:
        return _refusal(surface, name)
    return f"{owner!r} object has no attribute {name!r}"
