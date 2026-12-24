"""按会话保存的身份检查委托运行时，整个判断不启动进程。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.cli_agent.launch import CliRuntimeUnavailable, resolve_cli_provider
from src.extension_api import PROMPT_APPEND, SESSION_RESUME, SUBAGENTS_DISABLE, TOOLS_INJECT
from src.session_runtime.errors import RuntimeUnavailableError, session_runtime_failure
from src.session_runtime.features import cli_environment_reason, cli_runtime_ineligibility_reason
from src.session_runtime.model_resolution import (
    ModelRuntimeConfigurationError,
    RUNTIME_NATIVE,
    resolve_runtime_kind,
    split_model_id,
)
from src.session_runtime.registry import RegisteredRuntime, SessionRuntimeRegistry, get_session_runtime_registry

logger = logging.getLogger(__name__)


def registry_for_manager(manager: Any) -> SessionRuntimeRegistry:
    # 独立使用 SessionManager 时仍可用 Core 自带运行时。Web 服务注入真实扩展宿主。
    return get_session_runtime_registry(getattr(manager, "_extension_manager", None))


# 用户 2026-12-01 决定：Cursor CLI 无法关闭自带子代理，允许例外；见方案第 7.2 节。Plugin 不能自行声明豁免。
_ADMISSION_CAPABILITY_EXCEPTIONS = {"cli_cursor": frozenset({SUBAGENTS_DISABLE})}


def resolve_cli_target(
    model_id: str | None, runtime_kind: str, registry: SessionRuntimeRegistry,
) -> tuple[RegisteredRuntime, dict[str, str], str]:
    reason = registry.unavailable_reason(runtime_kind)
    if reason:
        raise RuntimeUnavailableError(reason)
    entry = registry.get(runtime_kind)
    parts = split_model_id(model_id)
    if entry is None or entry.declaration.execution is None or entry.declaration.cli is None:
        raise RuntimeUnavailableError("会话运行时没有委托执行接口")
    missing = {PROMPT_APPEND, TOOLS_INJECT, SUBAGENTS_DISABLE, SESSION_RESUME} - entry.declaration.capabilities
    missing -= _ADMISSION_CAPABILITY_EXCEPTIONS.get(runtime_kind, frozenset())
    if missing:
        raise RuntimeUnavailableError("运行时缺少接入所需能力：" + "、".join(sorted(missing)))
    from src.core.model_manager import get_model_manager

    manager = get_model_manager()
    provider = manager.get_provider(parts[0]) if parts else None
    if not parts or provider is None or parts[1] not in (provider.get("models") or ()):
        raise RuntimeUnavailableError("会话的模型已删除或未配置")
    try:
        current_kind = resolve_runtime_kind(model_id, model_manager=manager)
    except ModelRuntimeConfigurationError as error:
        raise RuntimeUnavailableError("会话的模型运行时配置无效") from error
    if current_kind != runtime_kind:
        raise RuntimeUnavailableError("模型的会话运行时配置已变更，请恢复原配置")
    try:
        cli_config = resolve_cli_provider(entry.declaration, parts[0], provider.get("cli_path") or "")
    except (CliRuntimeUnavailable, OSError, ValueError) as error:
        raise RuntimeUnavailableError(f"本机未找到可用的 CLI：{entry.declaration.cli}") from error
    return entry, cli_config, parts[1]


def check_delegate_delivery(session: Any) -> None:
    """详情与投递共用委托会话的只读状态。"""
    stopped = getattr(session, "runtime_deactivated_reason", None)
    if getattr(session, "termination_requested", False) or getattr(session, "runtime_terminated", False):
        raise RuntimeUnavailableError("会话已终止，无法继续投递")
    if stopped:
        raise RuntimeUnavailableError(stopped)
    if session.session_type == "sub" and session.status == "error":
        raise RuntimeUnavailableError("CLI 子会话执行失败，无法继续投递")


def check_attachment(
    session: Any, registry: SessionRuntimeRegistry, *, creating: bool = False,
) -> tuple[RegisteredRuntime, dict[str, str], str, Path]:
    check_delegate_delivery(session)
    reason = cli_runtime_ineligibility_reason(
        session_type=session.session_type,
        runtime_scope=session.runtime_scope,
        lifecycle_profile=getattr(session, "lifecycle_profile", "task"),
        checkpoint_kind=getattr(session, "_checkpoint_kind", None),
    )
    if reason:
        raise RuntimeUnavailableError(reason)
    if session.session_type == "sub" and not creating and not getattr(session, "delegate_runtime", None):
        raise RuntimeUnavailableError("已结束或冷载入的 CLI 子会话不能继续投递")
    entry, provider, model_name = resolve_cli_target(session.model_id, session.runtime_kind, registry)
    try:
        workspace = Path(session.workspace_path).expanduser().resolve() if session.workspace_path else None
        exists = workspace is not None and workspace.is_dir()
    except (OSError, ValueError, RuntimeError) as error:
        raise RuntimeUnavailableError("会话工作目录无法访问") from error
    if not exists:
        raise RuntimeUnavailableError("会话工作目录不存在或未配置")
    # 本轮刚写入的第一条用户消息不是需要恢复的历史。
    checkpoint = getattr(session, "_invocation_checkpoint", None)
    record = checkpoint["record"] if checkpoint is not None else getattr(session, "record", ())
    if session.external_session_id is None and (
        getattr(session, "runtime_has_history", False)
        or any(message.get("type") not in {"system_prompt", "compression_divider"} for message in record)
        or (getattr(session, "failed_turn", None) or {}).get("provider_turn_id")
    ):
        raise RuntimeUnavailableError("会话已有对话记录，但缺少外部会话 ID")
    return entry, provider, model_name, workspace


def unsupported_operation(session: Any, message: str) -> RuntimeUnavailableError | None:
    if getattr(session, "runtime_kind", RUNTIME_NATIVE) == RUNTIME_NATIVE:
        try:
            check_saved_native_model(session)
        except RuntimeUnavailableError as error:
            return error
        return None
    registry = registry_for_manager(getattr(session, "_checkpoint_manager", None))
    try:
        check_attachment(session, registry)
    except RuntimeUnavailableError as error:
        return error
    if getattr(session, "delegate_runtime", None) is None:
        return RuntimeUnavailableError(message)
    return None


def reject_operation(session: Any, message: str) -> None:
    error = unsupported_operation(session, message)
    if error is not None:
        raise error


def operation_failure(session: Any, message: str) -> dict | None:
    error = unsupported_operation(session, message)
    return session_runtime_failure(error) if error is not None else None


def legacy_context_has_history(data: dict[str, Any]) -> bool:
    # 旧文件可能只剩 context。保留存在历史的事实，避免再次保存后误开新会话。
    context = data.get("context")
    messages = (context.get("messages") or ()) if isinstance(context, dict) else ()
    return bool(data.get("runtime_has_history")) or any(
        isinstance(message, dict) and message.get("role") in {"user", "assistant", "tool"}
        for message in messages
    )


def check_saved_native_model(session: Any, *, model_manager: Any = None) -> None:
    """解析仍存在的旧模型，避免把配置冲突当成模型删除后回退。"""
    parts = split_model_id(getattr(session, "model_id", None))
    if parts is None:
        return
    if model_manager is None:
        from src.core.model_manager import get_model_manager
        model_manager = get_model_manager()
    provider = model_manager.get_provider(parts[0])
    if provider is None or parts[1] not in (provider.get("models") or ()):
        return
    try:
        kind = resolve_runtime_kind(session.model_id, model_manager=model_manager)
    except ModelRuntimeConfigurationError as error:
        raise RuntimeUnavailableError("会话的模型运行时配置冲突，请修正原模型配置") from error
    if kind != RUNTIME_NATIVE:
        raise RuntimeUnavailableError("模型的会话运行时配置已变更，请恢复原配置")


def check_native_checkpoint_resume(session: Any) -> None:
    if getattr(session, "runtime_kind", RUNTIME_NATIVE) == RUNTIME_NATIVE:
        check_saved_native_model(session)
        return
    reject_operation(session, "会话运行时尚未挂接，无法恢复检查点")
    raise RuntimeUnavailableError("会话运行时不支持原生检查点恢复")


def list_runtime_models(
    *,
    model_manager: Any = None,
    registry: SessionRuntimeRegistry | None = None,
) -> list[dict[str, Any]]:
    """列出已配置模型及其运行时可用性，与 /api/models/all 同源。"""
    if model_manager is None:
        from src.core.model_manager import get_model_manager
        model_manager = get_model_manager()
    if registry is None:
        registry = get_session_runtime_registry(None)

    model_list: list[dict[str, Any]] = []
    for model_id in model_manager.get_all_models():
        provider_id, model_name = model_id.split(":", 1)
        provider = model_manager.get_provider(provider_id)
        try:
            capabilities = model_manager.get_model_capabilities(model_id)
            runtime_kind = resolve_runtime_kind(model_id, model_manager=model_manager)
        except ValueError as exc:
            logger.warning("忽略 Provider 类型无效的模型 %s: %s", model_id, exc)
            continue
        unavailable_reason = None
        if runtime_kind != RUNTIME_NATIVE:
            # 环境允许时再检查本机运行目标，列表请求只做静态校验。
            unavailable_reason = cli_environment_reason()
            if unavailable_reason is None:
                try:
                    resolve_cli_target(model_id, runtime_kind, registry)
                except RuntimeUnavailableError as exc:
                    unavailable_reason = str(exc)
        display_name = (
            f"{provider['name']} - {model_name}"
            if provider
            else model_name
        )
        model_list.append({
            "value": model_id,
            "label": display_name,
            "display_name": display_name,
            "provider_id": provider_id,
            "model_name": model_name,
            "provider_type": capabilities["provider_type"] if provider else "",
            "model_params": capabilities["model_params"] if provider else {},
            "reasoning_efforts": capabilities["reasoning_efforts"] if provider else [],
            "reasoning_control": capabilities.get("reasoning_control") if provider else None,
            "supports_image_input": bool(capabilities.get("supports_image_input")) if provider else False,
            "category": provider.get("category", "") if provider else "",
            "runtime_kind": runtime_kind,
            "runtime_available": unavailable_reason is None,
            "runtime_unavailable_reason": unavailable_reason,
        })
    return model_list


def validate_runtime_model_selection(
    model_id: str | None,
    reasoning_effort: str | None,
    *,
    fallback_model_id: str | None = None,
    model_manager: Any = None,
    registry: SessionRuntimeRegistry | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """校验显式指定的模型与思考档位，失败时返回带可用模型和档位的拒绝结果。"""
    if model_id is None and reasoning_effort is None:
        return None, {}

    if model_manager is None:
        from src.core.model_manager import get_model_manager
        model_manager = get_model_manager()

    all_models = list_runtime_models(model_manager=model_manager, registry=registry)
    available_values = [item["value"] for item in all_models if item["runtime_available"]]
    by_value = {item["value"]: item for item in all_models}
    models_text = ", ".join(available_values) if available_values else "无"

    def _efforts_text(entry: dict[str, Any] | None) -> str:
        efforts = list((entry or {}).get("reasoning_efforts") or [])
        return ", ".join(efforts) if efforts else "无（不支持设置思考强度）"

    selected: dict[str, Any] | None = None
    if model_id is not None:
        entry = by_value.get(model_id)
        if entry is None:
            return {
                "success": False,
                "code": "invalid_model",
                "message": (
                    f"模型 {model_id!r} 未配置或格式不合法（需为 供应商ID:模型名）。"
                    f"当前可用模型: {models_text}"
                ),
                "available_models": available_values,
            }, {}
        if not entry["runtime_available"]:
            reason = entry.get("runtime_unavailable_reason") or "运行时不可用"
            return {
                "success": False,
                "code": "model_unavailable",
                "message": (
                    f"模型 {model_id!r} 当前运行时不可用（{reason}）。"
                    f"该模型可选档位: {_efforts_text(entry)}；当前可用模型: {models_text}"
                ),
                "available_models": available_values,
                "reasoning_efforts": list(entry.get("reasoning_efforts") or []),
            }, {}
        selected = entry
    else:
        target = fallback_model_id
        if not target:
            target = model_manager.get_default_model()
        elif ":" not in target:
            from src.core.llm_client import _resolve_model_override
            try:
                target = _resolve_model_override(target, model_manager)
            except ValueError:
                pass
        entry = by_value.get(target or "")
        if entry is None:
            return {
                "success": False,
                "code": "invalid_model",
                "message": (
                    f"当前解析到的模型 {target!r} 未配置，无法校验思考强度 {reasoning_effort!r}。"
                    f"当前可用模型: {models_text}"
                ),
                "available_models": available_values,
            }, {}
        if not entry["runtime_available"]:
            reason = entry.get("runtime_unavailable_reason") or "运行时不可用"
            return {
                "success": False,
                "code": "model_unavailable",
                "message": (
                    f"当前解析到的模型 {entry['value']!r} 运行时不可用（{reason}）。"
                    f"该模型可选档位: {_efforts_text(entry)}；当前可用模型: {models_text}"
                ),
                "available_models": available_values,
                "reasoning_efforts": list(entry.get("reasoning_efforts") or []),
            }, {}
        selected = entry

    if reasoning_effort is None:
        return None, {}

    efforts = list(selected.get("reasoning_efforts") or [])
    aliases = (selected.get("reasoning_control") or {}).get("aliases") or {}
    canonical = aliases.get(reasoning_effort, reasoning_effort) if isinstance(reasoning_effort, str) else reasoning_effort
    if not efforts or canonical not in efforts:
        return {
            "success": False,
            "code": "invalid_reasoning_effort",
            "message": (
                f"模型 {selected['value']} 不支持思考强度 {reasoning_effort!r}。"
                f"该模型可选档位: {_efforts_text(selected)}；当前可用模型: {models_text}"
            ),
            "available_models": available_values,
            "reasoning_efforts": efforts,
        }, {}

    if selected["runtime_kind"] == RUNTIME_NATIVE:
        overrides: dict[str, Any] = {"reasoning_effort": canonical, "thinking_enabled": True}
        if selected.get("provider_type") == "qwen":
            overrides["thinking_budget"] = None
        return None, overrides
    return None, {"reasoning_effort": canonical}
