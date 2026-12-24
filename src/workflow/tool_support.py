"""Workflow 工具的响应、策略判断与任务引用辅助函数。"""

from __future__ import annotations

import json
import logging
import time

from src.session.context import get_session_context

logger = logging.getLogger("src.workflow.tools")


_INTERNAL_ONLY_POLICY = "internal_only"
_TASK_TERMINAL_STATUSES = {"completed", "failed", "stopped", "cancelled"}


# ============================================================
# 通用 Helper
# ============================================================

def _ok(**data) -> str:
    """构建成功响应 JSON。自动添加 success=True。"""
    return json.dumps({"success": True, **data}, ensure_ascii=False)


def _fail(message: str, **extra) -> str:
    """构建失败响应 JSON。自动添加 success=False。"""
    return json.dumps({"success": False, "message": message, **extra}, ensure_ascii=False)


def _internal_only_failure(workflow_id: str) -> str:
    """Return the stable denial used by user-facing Workflow Agent tools."""
    return _fail(
        (
            f"Workflow {workflow_id} 只允许 Core 内部服务调用；"
            "请使用所属业务 API"
        ),
        error="workflow_internal_only",
    )


def _policy_unavailable_failure(workflow_id: str) -> str:
    """Fail closed when a tool cannot establish a workflow's policy."""
    return _fail(
        f"无法确认 Workflow {workflow_id} 的执行策略，已拒绝操作",
        error="workflow_policy_unavailable",
    )


def _policy_invalid_failure(workflow_id: str) -> str:
    return _fail(
        f"Workflow {workflow_id} 的执行策略无效，已拒绝操作",
        error="workflow_execution_policy_invalid",
    )


def _load_tool_visible_workflow(
    workflow_manager: "WorkflowManager",
    workflow_id: str,
) -> tuple[dict | None, str | None]:
    """Load a workflow and reject definitions reserved for internal services.

    The Workflow Agent tools are another user-controlled execution surface, so
    they must enforce the same boundary as the raw HTTP routes.  Returning the
    loaded definition also avoids a second lookup between policy validation and
    the caller's read operation.
    """
    try:
        workflow = workflow_manager.get_workflow(workflow_id)
    except Exception:
        logger.exception("读取 Workflow 执行策略失败: %s", workflow_id)
        return None, _policy_unavailable_failure(workflow_id)

    if not workflow:
        return None, None
    definition = workflow.get("definition")
    if not isinstance(definition, dict):
        return None, _policy_unavailable_failure(workflow_id)
    policy = definition.get("http_execution_policy")
    if policy == _INTERNAL_ONLY_POLICY:
        return None, _internal_only_failure(workflow_id)
    if policy not in (None, "", "public"):
        return None, _policy_invalid_failure(workflow_id)
    return workflow, None


def _ensure_tool_execution_allowed(
    workflow_manager: "WorkflowManager",
    workflow_id: str,
) -> str | None:
    """Return an error response unless a public workflow policy is confirmed."""
    workflow, error = _load_tool_visible_workflow(workflow_manager, workflow_id)
    if error:
        return error
    if workflow is None:
        return _fail(f"工作流 {workflow_id} 不存在")
    return None


def _current_session_id() -> str:
    return get_session_context().get("session_id", "")


def _resolve_task_ref(
    session_manager,
    workflow_id: str,
    task_id: str,
    action_desc: str,
) -> tuple[str, str, str | None]:
    """解析显式 TaskRef；两项都省略时兼容最近任务绑定。"""
    if bool(workflow_id) != bool(task_id):
        return "", "", _fail(
            "workflow_id 与 task_id 必须同时提供或同时省略",
            error="task_ref_incomplete",
        )
    if workflow_id and task_id:
        return workflow_id, task_id, None

    binding = _get_workflow_binding(session_manager)
    workflow_id = binding["workflow_id"]
    task_id = binding["task_id"]
    if not workflow_id or not task_id:
        return "", "", _fail(
            f"当前会话没有最近任务，无法{action_desc}；请提供 workflow_id 与 task_id",
            error="task_ref_required",
        )
    return workflow_id, task_id, None


def _ensure_task_owned(
    workflow_manager: "WorkflowManager",
    workflow_id: str,
    task_id: str,
) -> tuple[dict | None, str | None]:
    """校验当前 Main 对目标任务的持久化所有权。"""
    session_id = _current_session_id()
    if not session_id:
        return None, _fail("无法获取当前会话 ID", error="session_context_missing")
    try:
        task = workflow_manager.get_task(workflow_id, task_id)
    except Exception:
        logger.exception("读取任务所有权失败: %s/%s", workflow_id, task_id)
        return None, _fail(
            "无法读取任务所有权",
            error="task_ownership_unavailable",
        )
    if task is None:
        return None, _fail(
            f"任务 {task_id} 不存在",
            error="task_not_found",
            workflow_id=workflow_id,
            task_id=task_id,
        )
    if task.get("main_session_id") != session_id:
        return None, _fail(
            "当前 Main 无权操作该任务",
            error="task_not_owned",
            workflow_id=workflow_id,
            task_id=task_id,
        )
    return task, None


def _task_progress_from_dict(task: dict) -> dict:
    definition = task.get("snapshot_definition") or {}
    disabled = set(task.get("disabled_node_ids") or [])
    executable_ids = {
        node.get("id")
        for node in definition.get("nodes", [])
        if node.get("id") and node.get("id") not in disabled
    }
    terminal_statuses = {"completed", "success", "skipped"}
    states = task.get("node_states") or {}
    completed = sum(
        1
        for node_id in executable_ids
        if (states.get(node_id) or {}).get("status") in terminal_statuses
    )
    return {"completed": completed, "total": len(executable_ids)}


def _task_attention_required(task: dict) -> bool:
    if task.get("status") in {"pending", "pre_running"}:
        return True
    return any(
        state.get("status") == "waiting_approval"
        for state in (task.get("node_states") or {}).values()
    )


def _task_wait_fingerprint(task: dict) -> tuple[str, str]:
    """只以已持久化的任务版本判定变化。"""
    return (
        str(task.get("status") or ""),
        str(task.get("updated_at") or ""),
    )


def _task_wait_metadata(task: dict, outcome: str, started_at: float) -> dict:
    status = str(task.get("status") or "unknown")
    terminal = status in _TASK_TERMINAL_STATUSES
    attention_required = _task_attention_required(task)
    if status == "failed":
        attention_required = any(
            bool(state.get("available_actions"))
            for state in (task.get("node_states") or {}).values()
        )
    return {
        "wait_outcome": outcome,
        "elapsed_seconds": round(time.monotonic() - started_at, 3),
        "terminal": terminal,
        "attention_required": attention_required,
    }


async def _wait_for_task_snapshot(
    workflow_manager: "WorkflowManager",
    workflow_id: str,
    task_id: str,
    initial_task: dict,
    *,
    wait_for: str,
    timeout_seconds: float | None,
) -> tuple[dict | None, dict, str | None]:
    """事件驱动等待任务，每次唤醒后重读持久化快照。"""
    if wait_for == "none":
        return initial_task, {}, None

    started_at = time.monotonic()
    task = initial_task
    initial_fingerprint = _task_wait_fingerprint(initial_task)
    while True:
        status = str(task.get("status") or "")
        if status in _TASK_TERMINAL_STATUSES:
            return task, _task_wait_metadata(task, "terminal", started_at), None
        if _task_attention_required(task):
            return (
                task,
                _task_wait_metadata(task, "attention_required", started_at),
                None,
            )
        if (
            wait_for == "change"
            and _task_wait_fingerprint(task) != initial_fingerprint
        ):
            return task, _task_wait_metadata(task, "changed", started_at), None

        elapsed = time.monotonic() - started_at
        remaining = (
            None
            if timeout_seconds is None
            else max(0.0, timeout_seconds - elapsed)
        )
        changed = await workflow_manager.wait_for_task_update(
            workflow_id,
            task_id,
            remaining,
        )
        if not changed:
            latest, ownership_error = _ensure_task_owned(
                workflow_manager, workflow_id, task_id,
            )
            if ownership_error:
                return None, {}, ownership_error
            assert latest is not None
            status = str(latest.get("status") or "")
            if status in _TASK_TERMINAL_STATUSES:
                return latest, _task_wait_metadata(
                    latest, "terminal", started_at,
                ), None
            if _task_attention_required(latest):
                return latest, _task_wait_metadata(
                    latest, "attention_required", started_at,
                ), None
            return latest, _task_wait_metadata(latest, "timeout", started_at), None

        latest, ownership_error = _ensure_task_owned(
            workflow_manager, workflow_id, task_id,
        )
        if ownership_error:
            return None, {}, ownership_error
        assert latest is not None
        task = latest


# ============================================================
# Helper：从 session 对象读取绑定（跨 asyncio task 安全）
# ============================================================

def _get_workflow_binding(session_manager) -> dict:
    """从 session 对象直接读取当前绑定的 workflow_id/task_id。

    session 对象是跨 asyncio task 共享的同一 Python 对象，
    create_and_attach_task 对 session.workflow_id 的修改对所有工具可见。

    为什么不直接用 contextvars？
    LangGraph 的 ainvoke 会在子 asyncio task 中执行工具协程，
    子 task 中的 contextvars 修改不会传播回父 task。
    """
    ctx = get_session_context()
    session_id = ctx.get("session_id", "")
    if not session_id:
        return {"workflow_id": "", "task_id": ""}

    sessions = getattr(session_manager, 'sessions', {})
    session = sessions.get(session_id)
    if session is None:
        return {"workflow_id": "", "task_id": ""}

    return {
        "workflow_id": getattr(session, 'workflow_id', '') or '',
        "task_id": getattr(session, 'task_id', '') or '',
    }
