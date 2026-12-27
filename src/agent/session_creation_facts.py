"""创建子会话和发起会话时，整理实际模型和思考档位，供成功返回使用。"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

THINKING_INHERIT_KEYS = ("thinking_enabled", "reasoning_effort", "thinking_budget")


def sub_model_source(model_override: str | None, agent_def: Any, parent_session: Any) -> str:
    """与 _resolve_sub_model 同一顺序：显式模型、智能体定义、父会话、默认。"""
    if model_override:
        return "explicit"
    if agent_def is not None and getattr(agent_def, "model", None):
        return "agent"
    parent_model = getattr(parent_session, "model_id", None) if parent_session is not None else None
    if isinstance(parent_model, str) and parent_model.strip():
        return "inherited"
    return "default"


def classify_stored_sub_model(session: Any, agent_def: Any, parent_session: Any) -> str:
    """续接已有会话时不重新合并参数，只按当前模型比较来源。"""
    stored = getattr(session, "model_id", None)
    agent_model = getattr(agent_def, "model", None) if agent_def is not None else None
    if agent_model and stored == agent_model:
        return "agent"
    parent_model = getattr(parent_session, "model_id", None) if parent_session is not None else None
    if isinstance(parent_model, str) and parent_model.strip() and stored == parent_model.strip():
        return "inherited"
    if isinstance(stored, str) and stored.strip():
        return "explicit"
    return "default"


def originated_model_source(
    *,
    explicit_model: str | None,
    agent_type: str | None,
    agent_def: Any,
    caller: Any,
) -> str:
    """与 _resolve_originated_model_selection 同一顺序，不改变它的返回值。"""
    if explicit_model is not None:
        return "explicit"
    if agent_type is not None and agent_def is not None and getattr(agent_def, "model", None):
        return "agent"
    caller_model = getattr(caller, "model_id", None)
    if isinstance(caller_model, str) and caller_model.strip():
        return "inherited"
    return "default"


def apply_inherited_thinking(agent_params: dict, parent_session: Any, model_source: str) -> None:
    """模型继承自父会话时，用父会话的思考参数覆盖子代理定义里的默认值。"""
    if model_source != "inherited" or parent_session is None:
        return
    parent_params = getattr(parent_session, "model_params", None)
    if not isinstance(parent_params, dict):
        return
    for key in THINKING_INHERIT_KEYS:
        if key in parent_params:
            agent_params[key] = parent_params[key]


def rewritten_reasoning_effort(requested: str | None, canonical: Any) -> str | None:
    """只有传入值被别名改写成另一个档位时，才返回原来的传入值。"""
    if not isinstance(requested, str) or not requested.strip():
        return None
    if not isinstance(canonical, str) or not canonical.strip():
        return None
    if requested.strip() == canonical.strip():
        return None
    return requested.strip()


def _model_label(session: Any) -> str | None:
    label = getattr(session, "effective_model_id", None)
    if isinstance(label, str) and label.strip():
        return label.strip()
    model_id = getattr(session, "model_id", None)
    if isinstance(model_id, str) and model_id.strip():
        return model_id.strip()
    try:
        from src.core.model_manager import get_model_manager

        default_model = get_model_manager().get_default_model()
    except Exception:
        logger.warning("会话 %s 无法解析默认模型", getattr(session, "session_id", ""), exc_info=True)
        return None
    if isinstance(default_model, str) and default_model.strip():
        return default_model.strip()
    return None


def _capabilities(model_id: str | None) -> dict:
    if not isinstance(model_id, str) or ":" not in model_id:
        return {}
    try:
        from src.core.model_manager import get_model_manager

        capabilities = get_model_manager().get_model_capabilities(model_id)
    except Exception:
        logger.warning("读取模型 %s 的档位失败", model_id, exc_info=True)
        return {}
    return capabilities if isinstance(capabilities, dict) else {}


def public_reasoning_effort(model_params: dict, capabilities: dict) -> str | None:
    """没开思考，或模型没有档位时，返回空。开了思考但没设档位也是空。"""
    if model_params.get("thinking_enabled") is not True:
        return None
    efforts = list(capabilities.get("reasoning_efforts") or [])
    if not efforts:
        return None
    effort = model_params.get("reasoning_effort")
    if not isinstance(effort, str) or not effort.strip():
        return None
    return effort.strip()


def session_creation_fields(
    session: Any,
    *,
    model_source: str,
    requested_reasoning_effort: str | None,
) -> dict[str, Any]:
    """成功返回里写死的模型字段。requested_reasoning_effort 只在别名被改写时出现。"""
    model_params = session.model_params if isinstance(getattr(session, "model_params", None), dict) else {}
    model = _model_label(session)
    fields: dict[str, Any] = {
        "session_id": session.session_id,
        "title": session.display_title,
        "agent_type": session.agent_type,
        "runtime_kind": session.runtime_kind,
        "model": model,
        "reasoning_effort": public_reasoning_effort(model_params, _capabilities(model)),
        "thinking_enabled": model_params.get("thinking_enabled") is True,
        "model_source": model_source,
    }
    if requested_reasoning_effort is not None:
        fields["requested_reasoning_effort"] = requested_reasoning_effort
    return fields
