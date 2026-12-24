"""按 Provider 顶层类型识别模型的会话运行时。"""
from __future__ import annotations

import re
from typing import Any

CLI_PROVIDER_TYPE = "cli_agent"
RUNTIME_NATIVE = "native"
_CLI_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")


class ModelRuntimeConfigurationError(ValueError):
    """单个模型的 CLI 配置不合法。"""


def validate_cli_name(value: Any) -> str:
    """校验本地 CLI 标识；空值由模型解析决定兼容默认值。"""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ModelRuntimeConfigurationError("cli 必须是字符串")
    value = value.strip()
    if value and not _CLI_NAME.fullmatch(value):
        raise ModelRuntimeConfigurationError("cli 必须为小写字母开头的本机 CLI 标识")
    return value


def validate_model_runtime_override(provider_type: str | None, model_config: Any) -> None:
    if not isinstance(model_config, dict):
        return
    override = model_config.get("provider_type")
    if override is None:
        return
    from src.core.provider_adapters import normalize_provider_type

    if provider_type == CLI_PROVIDER_TYPE or normalize_provider_type(override) == CLI_PROVIDER_TYPE:
        raise ModelRuntimeConfigurationError("cli_agent 只能在 Provider 顶层配置，模型不能覆盖其类型")


def validate_provider_runtime_config(provider_type: str, provider: dict[str, Any]) -> None:
    if provider_type == CLI_PROVIDER_TYPE:
        validate_cli_name(provider.get("cli"))
    models_config = provider.get("models_config")
    if isinstance(models_config, dict):
        for model_config in models_config.values():
            validate_model_runtime_override(provider_type, model_config)


def split_model_id(model_id: str | None) -> tuple[str, str] | None:
    if not isinstance(model_id, str) or ":" not in model_id:
        return None
    provider_id, model_name = model_id.split(":", 1)
    return provider_id, model_name


def resolve_runtime_kind(model_id: str | None, *, model_manager: Any = None) -> str:
    """模型不存在时保留旧入口的原生默认值，非法 CLI 配置交由调用方处理。"""
    parts = split_model_id(model_id)
    if parts is None:
        return RUNTIME_NATIVE
    if model_manager is None:
        from src.core.model_manager import get_model_manager

        model_manager = get_model_manager()
    provider_id, model_name = parts
    provider = model_manager.get_provider(provider_id)
    if provider is None:
        return RUNTIME_NATIVE
    from src.core.provider_adapters import normalize_provider_type
    provider_type = normalize_provider_type(provider.get("provider_type"))
    models_config = provider.get("models_config")
    if isinstance(models_config, dict):
        validate_model_runtime_override(provider_type, models_config.get(model_name))
    if provider_type != CLI_PROVIDER_TYPE:
        return RUNTIME_NATIVE
    cli = validate_cli_name(provider.get("cli")) or "claude"
    return f"cli_{cli}"
