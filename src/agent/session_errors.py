"""Recoverable graph interrupts and workflow-facing Agent failure text."""

from __future__ import annotations

import asyncio
import re

from langgraph.errors import GraphRecursionError
from openai import BadRequestError, ContentFilterFinishReasonError

from src.core.moderation_recovery import public_moderation_message

_AGENT_FAILURE_MESSAGE_LIMIT = 4000
_AGENT_FAILURE_FALLBACK = "Agent 执行异常结束（可能是达到轮次上限）"
CONTENT_EXISTS_RISK_MARKER = "Content Exists Risk"

_PROVIDER_CODES = frozenset({
    "provider_quota_exhausted", "provider_model_unavailable",
    "provider_auth_failed", "provider_permission_denied", "provider_bad_request",
})
_WORKFLOW_ERROR_CODES = _PROVIDER_CODES | frozenset({
    "task_execution_budget_exhausted", "task_execution_budget_persistence_failed",
    "model_output_empty", "model_output_truncated", "model_output_abnormal",
    "model_output_invalid_tool_call", "empty_output", "invalid_json",
    "json_field_missing", "json_field_not_string", "json_field_too_short",
    "output_validation_failed", "output_cleanup_failed", "context_limit_exceeded",
    "context_window_exceeded",
    "timeout", "service_unavailable", "rate_limited", "unknown",
    "checkpoint_resume_required", "checkpoint_unavailable",
    "checkpoint_not_resumable", "checkpoint_approval_settling",
    "input_not_received", "workflow_interrupted", "upstream_moderation",
    "moderation_recovery_denied", "tool_timeout", "tool_authorization_failed",
    "tool_request_timeout", "tool_resolution_conflict",
})
_BUDGET_REASONS = frozenset({
    "input_limit", "prompt_limit", "output_limit", "total_limit",
    "calls_limit", "unsupported_invocation",
})
_BUDGET_REASON_TEMPLATES = (
    (r"本调用保守输入 \d+ 超过单次输入上限 \d+", "input_limit"),
    (r"本调用保守输入 \d+ 超过剩余 prompt \d+", "prompt_limit"),
    (r"剩余输出 Token 不足，无法再发起模型调用", "output_limit"),
    (r"本调用输出预留 \d+ 超过剩余 completion \d+", "output_limit"),
    (r"本调用预留 \d+ 超过剩余 total \d+", "total_limit"),
    (r"已用调用 \d+ 达到上限 \d+", "calls_limit"),
    (r"预算任务的 n 必须为正整数", "unsupported_invocation"),
    (r"预算任务不支持 n=\d+ 的多候选补全；单次输出上限按每个候选生效，无法覆盖全部候选", "unsupported_invocation"),
    (r"模型客户端包含不可计量的内部重试，请在任务预算上下文中创建客户端", "unsupported_invocation"),
    (r"预算任务只允许一次 agenerate 一个 prompt", "unsupported_invocation"),
)
_MODEL_ERROR_MESSAGES = {
    "模型没有产生可用答复。": "model_output_empty",
    "模型输出不完整，本轮无法继续。": "model_output_truncated",
    "模型输出异常结束，本轮无法继续。": "model_output_abnormal",
    "模型的工具调用无法执行，本轮无法继续。": "model_output_invalid_tool_call",
    "动态上下文与当前消息超过模型上下文窗口": "context_limit_exceeded",
    "Agent 已达到执行轮次上限（GraphRecursionError）": "workflow_interrupted",
    "Agent 执行被取消": "workflow_interrupted",
    "AI 生成内容被安全审查中途拦截（ContentFilterFinishReasonError）": "upstream_moderation",
    "模型请求被安全审查拦截（Content Exists Risk）": "upstream_moderation",
    "AI 生成遇到内容审查错误（upstream_moderation）": "upstream_moderation",
    "内容审查恢复请求被拒绝（moderation_recovery_denied）": "moderation_recovery_denied",
}


def normalize_workflow_error_info(value: object) -> dict[str, object]:
    """Only public machine categories may enter a node or its persisted history."""
    if not isinstance(value, dict):
        return {}
    code = value.get("code")
    if not isinstance(code, str) or code not in _WORKFLOW_ERROR_CODES:
        return {}
    info = {"code": code}
    reason = value.get("reason")
    if (code == "task_execution_budget_exhausted"
            and isinstance(reason, str) and reason in _BUDGET_REASONS):
        info["reason"] = reason
    provider_code = value.get("provider_error_code")
    if isinstance(provider_code, str) and provider_code in _PROVIDER_CODES and code == provider_code:
        info["provider_error_code"] = provider_code
    if code == "context_window_exceeded":
        for key in ("estimated_tokens", "max_context_tokens"):
            amount = value.get(key)
            if type(amount) is int and amount >= 0:
                info[key] = amount
    return info


def _budget_error_info(reason: str) -> dict[str, str]:
    info = {"code": "task_execution_budget_exhausted"}
    if reason in _BUDGET_REASONS:
        return {**info, "reason": reason}
    for template, category in _BUDGET_REASON_TEMPLATES:
        if re.fullmatch(template, reason):
            info["reason"] = category
            break
    return info


def _workflow_text_error_info(error: str) -> dict[str, str]:
    """Legacy fallback accepts only Core-owned codes and exact message templates."""
    if error in _MODEL_ERROR_MESSAGES:
        return {"code": _MODEL_ERROR_MESSAGES[error]}
    for code in ("checkpoint_resume_required", "input_not_received", "output_cleanup_failed"):
        if error.startswith(f"{code}:"):
            return {"code": code}
    if error.startswith("workflow_process_interrupted:"):
        return {"code": "workflow_interrupted"}
    if re.fullmatch(r"节点执行超时 \([0-9.]+秒\)", error) or error == "原会话修正准备超时":
        return {"code": "timeout"}
    budget = re.fullmatch(r"\[task_execution_budget_exhausted\] (.+)", error)
    if budget:
        return _budget_error_info(budget[1])
    validation = re.match(
        r"^(?:LLM|JSON) 输出校验失败 \[([a-z_]+)\](?: field_path=[A-Za-z0-9_.-]+)?: ",
        error,
    )
    if validation and validation[1] in {
        "empty_output", "invalid_json", "json_field_missing", "json_field_not_string",
        "json_field_too_short", "output_validation_failed",
    }:
        return {"code": validation[1]}
    return {}


def workflow_agent_failure_info(
    *,
    exception: BaseException | None = None,
    error: str = "",
    error_info: object = None,
) -> dict[str, str]:
    """Preserve known exception categories without persisting upstream diagnostics.

    A new Core-owned failure message takes precedence over older metadata, e.g.
    when a checkpoint guard replaces a Provider failure during recovery.
    """
    if exception is not None:
        code = getattr(exception, "code", None) or getattr(exception, "error_code", None)
        if code == "task_execution_budget_exhausted":
            return _budget_error_info(str(getattr(exception, "reason", "")))
        if code == "context_window_exceeded" and callable(getattr(exception, "error_info", None)):
            return normalize_workflow_error_info(exception.error_info())
        known = normalize_workflow_error_info({"code": code})
        if known:
            return known
        if isinstance(exception, asyncio.TimeoutError):
            return {"code": "timeout"}
        if isinstance(exception, (asyncio.CancelledError, GraphRecursionError)):
            return {"code": "workflow_interrupted"}
        if isinstance(exception, ContentFilterFinishReasonError) or is_content_exists_risk_error(exception):
            return {"code": "upstream_moderation"}
        moderated = public_moderation_message(exception)
        if moderated:
            return _workflow_text_error_info(moderated)
        known = _workflow_text_error_info(str(exception))
        if known:
            return known
        if isinstance(exception, Exception):
            from src.core.provider_errors import classify_provider_error, classify_provider_error_code
            provider_category = classify_provider_error(exception)
            provider_code = classify_provider_error_code(exception) if provider_category is not None else None
            if provider_code:
                return {"code": provider_code, "provider_error_code": provider_code}
            if provider_category in {"rate_limited", "service_unavailable", "unknown"}:
                return {"code": provider_category}
    return (_workflow_text_error_info(error) if isinstance(error, str) else {}) or normalize_workflow_error_info(error_info)


def keeps_running_after_recoverable_interrupt(
    *,
    session_type: str,
    runtime_scope: str,
) -> bool:
    """Chat-style sessions can continue; workflow sub-sessions must fail closed."""
    return not (session_type == "sub" and runtime_scope == "workflow")


def is_content_exists_risk_error(error: BaseException) -> bool:
    return isinstance(error, BadRequestError) and CONTENT_EXISTS_RISK_MARKER in str(
        error
    )


def workflow_interrupt_public_message(error: BaseException) -> str:
    """Describe the known interruption without exposing SDK response payloads."""
    if isinstance(error, GraphRecursionError):
        return "Agent 已达到执行轮次上限（GraphRecursionError）"
    if isinstance(error, ContentFilterFinishReasonError):
        return "AI 生成内容被安全审查中途拦截（ContentFilterFinishReasonError）"
    if is_content_exists_risk_error(error):
        return "模型请求被安全审查拦截（Content Exists Risk）"
    return "会话运行失败，请稍后再试"


def workflow_agent_failure_error(
    *,
    session_status: str,
    exception: BaseException | None = None,
) -> str:
    if getattr(exception, "code", None) == "input_not_received":
        return f"input_not_received: 本次输入未被接收，需要重新发送 (message_id={exception.message_id})"
    if isinstance(exception, asyncio.CancelledError):
        return "Agent 执行被取消"
    if isinstance(exception, GraphRecursionError):
        return workflow_interrupt_public_message(exception)
    if isinstance(exception, ContentFilterFinishReasonError):
        return workflow_interrupt_public_message(exception)
    moderated = public_moderation_message(exception)
    if moderated:
        return moderated
    if exception is not None:
        text = str(exception).strip()
        if text:
            if is_content_exists_risk_error(exception):
                return workflow_interrupt_public_message(exception)
            return text[:_AGENT_FAILURE_MESSAGE_LIMIT]
    if session_status == "error":
        return _AGENT_FAILURE_FALLBACK
    return f"Agent 执行被中断（状态: {session_status})"
