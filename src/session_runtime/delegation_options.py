"""当前会话可委派的模型和智能体。与 /api/models/all 使用同一份运行时模型清单。"""
from __future__ import annotations

from typing import Any

_EXCLUDED_AGENT_TYPES = frozenset({"compressor", "cli_adapter"})
_EXCLUDED_PROMPT_TEMPLATES = frozenset({"compressor", "cli_adapter"})


def _context_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def raw_context_window(model_manager: Any, model_id: str) -> int | None:
    """读模型配置里的 maxContextTokens。模型上没有这个键时再读供应商。没有或不是整数则为 None。"""
    if not isinstance(model_id, str) or ":" not in model_id:
        return None
    provider_id, model_name = model_id.split(":", 1)
    provider = model_manager.get_provider(provider_id)
    if not isinstance(provider, dict):
        return None
    models_config = provider.get("models_config")
    if isinstance(models_config, dict):
        model_config = models_config.get(model_name)
        if isinstance(model_config, dict) and "maxContextTokens" in model_config:
            return _context_int(model_config.get("maxContextTokens"))
    if "maxContextTokens" in provider:
        return _context_int(provider.get("maxContextTokens"))
    return None


def _reasoning_efforts(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _model_row(model_manager: Any, item: dict[str, Any]) -> dict[str, Any]:
    model_id = item.get("value") if isinstance(item.get("value"), str) else ""
    reason = item.get("runtime_unavailable_reason")
    if not isinstance(reason, str) or not reason:
        reason = None
    return {
        "model": model_id,
        "display_name": item.get("display_name") if isinstance(item.get("display_name"), str) else "",
        "runtime_kind": item.get("runtime_kind") if isinstance(item.get("runtime_kind"), str) else "",
        "available": bool(item.get("runtime_available")),
        "unavailable_reason": reason,
        "reasoning_efforts": _reasoning_efforts(item.get("reasoning_efforts")),
        "context_window": raw_context_window(model_manager, model_id),
    }


def _default_model(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _agent_rows() -> list[dict[str, Any]]:
    from src.agent.definition import list_agent_definitions

    rows = []
    for definition in list_agent_definitions():
        agent_type = definition.agent_type
        template = definition.prompt_template
        if agent_type in _EXCLUDED_AGENT_TYPES or template in _EXCLUDED_PROMPT_TEMPLATES:
            continue
        usable_for: list[str] = []
        if definition.available_for_sub_session:
            usable_for.append("sub")
        usable_for.append("session")
        description = definition.description if isinstance(definition.description, str) else ""
        rows.append({
            "agent_type": agent_type,
            "description": description,
            "default_model": _default_model(definition.model),
            "usable_for": usable_for,
        })
    rows.sort(key=lambda item: item["agent_type"])
    return rows


def _current(session: Any) -> dict[str, Any]:
    model_id = getattr(session, "model_id", None)
    model = model_id.strip() if isinstance(model_id, str) and model_id.strip() else None
    params = getattr(session, "model_params", None)
    effort = params.get("reasoning_effort") if isinstance(params, dict) else None
    if not isinstance(effort, str) or not effort.strip():
        effort = None
    else:
        effort = effort.strip()
    return {"model": model, "reasoning_effort": effort}


def build_delegation_options(session_manager: Any, *, model_manager: Any = None) -> dict[str, Any]:
    """给交互主会话列出可委派模型和智能体。其他调用方拒绝。"""
    from src.agent.session_scope import is_interactive_main
    from src.session.context import get_session_context
    from src.session_runtime.availability import list_runtime_models, registry_for_manager

    ctx = get_session_context()
    caller = ctx.get("session")
    if caller is None:
        caller_id = ctx.get("session_id")
        if caller_id and session_manager is not None and hasattr(session_manager, "get_session"):
            caller = session_manager.get_session(caller_id)
    if caller is None:
        return {"success": False, "code": "session_required", "message": "缺少调用方会话"}
    if not is_interactive_main(caller):
        return {
            "success": False,
            "code": "permission_denied",
            "message": "只有交互主会话可以调用 list_delegation_options",
        }

    if model_manager is None:
        from src.core.model_manager import get_model_manager
        model_manager = get_model_manager()
    models = [
        _model_row(model_manager, item)
        for item in list_runtime_models(
            model_manager=model_manager,
            registry=registry_for_manager(session_manager),
        )
        if isinstance(item, dict)
    ]
    return {
        "success": True,
        "current": _current(caller),
        "models": models,
        "agents": _agent_rows(),
    }
