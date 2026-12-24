"""检测已配置的 CLI 供应商，无需先保存模型。"""
from __future__ import annotations

from typing import Any, Literal

from src.cli_agent.launch import CliRuntimeUnavailable, resolve_cli_provider
from src.session_runtime.model_resolution import ModelRuntimeConfigurationError, validate_cli_name
from src.session_runtime.registry import SessionRuntimeRegistry


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _status_result(
    status: Literal["missing", "unauthenticated", "ready", "error"],
    *,
    cli_path: str | None = None,
    reason: str | None = None,
    version: str | None = None,
    login_command: str | None = None,
    models: list[str] | None = None,
    models_error: str | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "version": version,
        "cli_path": cli_path,
        "login_command": login_command,
        "reason": reason,
        "models": models,
        "models_error": models_error,
    }


def _normalize_inspection(
    result: dict[str, Any], cli_path: str, *, include_models: bool,
) -> dict[str, Any]:
    status = result.get("status")
    if status not in ("missing", "unauthenticated", "ready", "error"):
        status = "error"
    models = None
    models_error = None
    if include_models and status == "ready":
        models_error = _string(result.get("models_error"))
        reported = result.get("models")
        if models_error is None and isinstance(reported, list):
            models = list(dict.fromkeys(
                model for model in reported if isinstance(model, str) and model.strip()
            ))
    return _status_result(
        status,
        cli_path=cli_path,
        reason=_string(result.get("reason")),
        version=_string(result.get("version")),
        login_command=_string(result.get("login_command")) if status == "unauthenticated" else None,
        models=models,
        models_error=models_error,
    )


async def inspect_cli_provider(
    provider_id: str,
    provider: dict[str, Any],
    *,
    cli_path: str | None,
    include_models: bool,
    registry: SessionRuntimeRegistry,
) -> dict[str, Any]:
    try:
        cli = validate_cli_name(provider.get("cli")) or "claude"
    except ModelRuntimeConfigurationError as error:
        return _status_result("error", reason=str(error))
    kind = f"cli_{cli}"
    reason = registry.unavailable_reason(kind)
    if reason:
        return _status_result("error", reason=reason)
    entry = registry.get(kind)
    if entry is None or entry.declaration.execution is None:
        return _status_result("error", reason="会话运行时没有委托执行接口")
    declaration = entry.declaration
    execution = declaration.execution
    path = provider.get("cli_path") if cli_path is None else cli_path
    try:
        target = resolve_cli_provider(declaration, provider_id, path or "")
    except CliRuntimeUnavailable as error:
        return _status_result("missing", reason=str(error))
    resolved_path = target["cli_path"]
    try:
        inspector = getattr(execution, "inspect", None)
        if inspector is not None:
            result = await inspector(target, include_models)
            return _normalize_inspection(
                result, resolved_path,
                include_models=include_models and getattr(declaration, "model_discovery", False),
            )
        result = await execution.probe(target, "")
        if result.get("ok"):
            return _status_result("ready", cli_path=resolved_path, version=_string(result.get("version")))
        return _status_result("error", cli_path=resolved_path, reason=_string(result.get("reason")))
    except Exception as error:
        return _status_result("error", cli_path=resolved_path, reason=str(error))
