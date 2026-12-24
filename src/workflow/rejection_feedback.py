"""下游校验反馈的重试上下文、记录和产出撤回。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import logging
from pathlib import Path

from .definition import NodeExecutionState, _now_iso
from .failure_policy import normalize_node_status

logger = logging.getLogger(__name__)


def _with_rejection_feedback(node_def, node_state: NodeExecutionState):
    from .retry_context import enabled
    if enabled(node_def) and node_state.output_retry_context:
        return node_def
    if node_def.node_type != "agent" or not node_state.rejection_history:
        return node_def
    event = node_state.rejection_history[-1]
    if event.get("resolution") != "retrying":
        return node_def
    retry_index = int(event.get("retry_index") or 0)
    max_retries = int(event.get("max_retries") or 0)
    reason = str(event.get("reason") or "")
    retry_message = (
        f"{node_def.first_message}\n\n"
        f"## 下游校验反馈\n\n"
        f"这是第 {retry_index}/{max_retries} 次重试。\n"
        f"拒绝原因: {reason}\n\n"
        "请根据反馈重新完成完整任务，并按原要求提交产出。"
    )
    return replace(node_def, first_message=retry_message)


def _update_rejection_retry_audit(
    state: NodeExecutionState,
    *,
    previous_call_ids: set[str],
    will_retry: bool,
) -> None:
    if not state.rejection_history:
        return
    event = state.rejection_history[-1]
    if event.get("resolution") != "retrying":
        return
    retry_calls = [
        item
        for item in state.token_usage_calls
        if str(item.get("call_id", "")) not in previous_call_ids
    ]
    known_call_ids = {
        str(item) for item in event.get("retry_call_ids") or [] if item
    }
    for item in retry_calls:
        call_id = str(item.get("call_id") or "")
        if call_id:
            known_call_ids.add(call_id)
    if state.session_id:
        event["retry_session_id"] = state.session_id
    event["retry_call_ids"] = sorted(known_call_ids)
    if will_retry:
        event["resolution"] = "retrying"
        event["resolved_at"] = None
        return
    event["resolution"] = (
        "failed" if normalize_node_status(state.status) == "failed" else "passed"
    )
    event["resolved_at"] = _now_iso()


def _retract_rejected_node_outputs(
    parameter_values: dict,
    state: NodeExecutionState,
    shared_ws: Path | None,
) -> None:
    """撤回被下游拒绝的变量和工作空间文件，避免失败后继续传播。"""
    rejected_outputs = dict(state.outputs)
    for key, value in rejected_outputs.items():
        if parameter_values.get(key) != value:
            continue
        if key in state.input_snapshot:
            parameter_values[key] = deepcopy(state.input_snapshot[key])
        else:
            parameter_values.pop(key, None)

    raw_path = rejected_outputs.get("_output_file")
    if not raw_path or shared_ws is None:
        return
    workspace = shared_ws.resolve()
    candidate = Path(str(raw_path))
    if not candidate.is_absolute():
        candidate = workspace / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(workspace) or not resolved.is_file():
        return
    try:
        resolved.unlink()
    except OSError:
        logger.warning(
            "无法撤回被拒绝的 Workflow 输出文件: node=%s path=%s",
            state.node_id,
            resolved,
            exc_info=True,
        )
