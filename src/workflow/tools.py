"""
Workflow 专用工具 — 供 main agent（chat main 和 workflow main）使用。

所有任务控制工具接受显式 ``workflow_id + task_id``。两者同时省略时，
才回退到会话记录的最近任务；只提供其中一个会稳定失败，避免串任务。
任务的 ``main_session_id`` 是所有权事实来源。
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from src.session.context import get_session_context

if TYPE_CHECKING:
    from src.workflow.manager import WorkflowManager
    from src.agent.session_manager import SessionManager

logger = logging.getLogger(__name__)

from .tool_support import (
    _INTERNAL_ONLY_POLICY,
    _TASK_TERMINAL_STATUSES,
    _current_session_id,
    _ensure_task_owned,
    _ensure_tool_execution_allowed,
    _fail,
    _get_workflow_binding,
    _internal_only_failure,
    _load_tool_visible_workflow,
    _ok,
    _policy_invalid_failure,
    _policy_unavailable_failure,
    _resolve_task_ref,
    _task_attention_required,
    _task_progress_from_dict,
    _task_wait_fingerprint,
    _task_wait_metadata,
    _wait_for_task_snapshot,
)


# ============================================================
# Args Models
# ============================================================

class SetWorkflowVariableArgs(BaseModel):
    """set_workflow_variable 工具参数"""
    workflow_id: str = Field(default="", description="工作流 ID；必须与 task_id 同时提供")
    task_id: str = Field(default="", description="任务 ID；必须与 workflow_id 同时提供")
    key: str = Field(description="变量 key（全局变量定义中的唯一标识）")
    value: str = Field(description="变量值")


class StartWorkflowTaskArgs(BaseModel):
    """start_workflow_task 参数"""
    workflow_id: str = Field(default="", description="工作流 ID；必须与 task_id 同时提供")
    task_id: str = Field(default="", description="任务 ID；必须与 workflow_id 同时提供")


class ApproveNodeArgs(BaseModel):
    """approve_node 工具参数"""
    workflow_id: str = Field(default="", description="工作流 ID；必须与 task_id 同时提供")
    task_id: str = Field(default="", description="任务 ID；必须与 workflow_id 同时提供")
    node_id: str = Field(description="节点 ID")
    expected_attempt_count: int = Field(
        description="从最新任务状态读取的节点 attempt_count，用于阻止过期审批",
    )
    approved: bool = Field(description="是否批准：true=通过，false=拒绝")
    feedback: str = Field(
        default="",
        description="审批意见。拒绝时建议提供具体反馈，帮助节点改进",
    )


# ============================================================
# 工具工厂
# ============================================================

def create_set_workflow_variable_tool(
    workflow_manager: "WorkflowManager",
    session_manager: "SessionManager",
) -> StructuredTool:
    """创建 set_workflow_variable 工具。

    此工具允许 main agent 修改工作流任务中的全局变量值，
    修改后通过 WebSocket 推送 wf_variable_update 事件到前端，
    使左侧表单实时更新。
    """

    async def _set_workflow_variable(
        key: str,
        value: str,
        workflow_id: str = "",
        task_id: str = "",
    ) -> str:
        session_id = _current_session_id()
        workflow_id, task_id, err = _resolve_task_ref(
            session_manager, workflow_id, task_id, "修改变量",
        )
        if err:
            return err
        policy_error = _ensure_tool_execution_allowed(workflow_manager, workflow_id)
        if policy_error:
            return policy_error
        _, ownership_error = _ensure_task_owned(
            workflow_manager, workflow_id, task_id,
        )
        if ownership_error:
            return ownership_error

        result = workflow_manager.set_workflow_variable(
            workflow_id=workflow_id,
            task_id=task_id,
            key=key,
            value=value,
            session_id=session_id,
        )
        return json.dumps(result, ensure_ascii=False)

    return StructuredTool(
        name="set_workflow_variable",
        description=(
            "修改 Main 所拥有任务的全局变量值。"
            "调用后用户左侧填参表单会实时更新。"
            "参数 key 对应变量定义中的唯一标识（如 repo_url, branch 等）。"
        ),
        args_schema=SetWorkflowVariableArgs,
        func=lambda **kw: None,
        coroutine=_set_workflow_variable,
    )


def create_start_workflow_task_tool(
    workflow_manager: "WorkflowManager",
    session_manager: "SessionManager",
) -> StructuredTool:
    """创建 start_workflow_task 工具。

    此工具允许 main agent 正式启动工作流任务执行。
    预启动阶段（pre_running）结束后，调用此工具进入正式执行。
    """

    async def _start_workflow_task(
        workflow_id: str = "",
        task_id: str = "",
    ) -> str:
        workflow_id, task_id, err = _resolve_task_ref(
            session_manager, workflow_id, task_id, "启动",
        )
        if err:
            return err
        policy_error = _ensure_tool_execution_allowed(workflow_manager, workflow_id)
        if policy_error:
            return policy_error
        _, ownership_error = _ensure_task_owned(
            workflow_manager, workflow_id, task_id,
        )
        if ownership_error:
            return ownership_error

        try:
            result = await workflow_manager.start_pre_running_task(
                workflow_id=workflow_id,
                task_id=task_id,
            )
            return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            logger.exception("start_workflow_task 失败")
            return _fail(f"启动任务失败: {e}")

    return StructuredTool(
        name="start_workflow_task",
        description=(
            "正式启动 Main 所拥有的工作流任务。"
            "调用此工具前请确保所有必要的全局变量已填写完毕。"
            "启动后按 Workflow 拓扑自动执行；只有 Task 显式启用 main_takeover "
            "或定义包含 Approval 节点时才需要审批。"
        ),
        args_schema=StartWorkflowTaskArgs,
        func=lambda **kw: None,
        coroutine=_start_workflow_task,
    )


def create_approve_node_tool(
    workflow_manager: "WorkflowManager",
    session_manager: "SessionManager",
) -> StructuredTool:
    """创建 approve_node 工具。

    此工具用于审批 sub agent 调用 complete_node_task 后的节点产出。
    - 通过：引擎继续执行下一个节点
    - 拒绝：引擎回滚到上一个节点，将拒绝原因发送给 sub agent 重新执行
    """

    async def _approve_node(
        node_id: str,
        approved: bool,
        expected_attempt_count: int,
        feedback: str = "",
        workflow_id: str = "",
        task_id: str = "",
    ) -> str:
        workflow_id, task_id, err = _resolve_task_ref(
            session_manager, workflow_id, task_id, "审批",
        )
        if err:
            return err
        policy_error = _ensure_tool_execution_allowed(workflow_manager, workflow_id)
        if policy_error:
            return policy_error
        _, ownership_error = _ensure_task_owned(
            workflow_manager, workflow_id, task_id,
        )
        if ownership_error:
            return ownership_error

        arguments = {
            "workflow_id": workflow_id,
            "task_id": task_id,
            "node_id": node_id,
            "approved": approved,
            "feedback": feedback,
            "expected_attempt_count": expected_attempt_count,
        }
        async_approve = getattr(workflow_manager, "approve_node_async", None)
        result = (
            await async_approve(**arguments)
            if async_approve is not None
            else workflow_manager.approve_node(**arguments)
        )
        return json.dumps(result, ensure_ascii=False)

    return StructuredTool(
        name="approve_node",
        description=(
            "审批工作流节点的完成产出。"
            "当 sub agent 调用 complete_node_task 后，你会收到审批请求。"
            "显式携带 workflow_id、task_id 和最新 expected_attempt_count，"
            "批准（approved=true）或拒绝（approved=false）节点产出。"
            "拒绝时请提供 feedback，帮助节点改进产出；最多可拒绝 3 次。"
        ),
        args_schema=ApproveNodeArgs,
        func=lambda **kw: None,
        coroutine=_approve_node,
    )


# ============================================================
# 新增 Args Models（Chat Main 可用的查询/操作工具）
# ============================================================

class ListWorkflowsArgs(BaseModel):
    """list_workflows 参数（无参数，占位）"""
    pass


class GetWorkflowArgs(BaseModel):
    """get_workflow 工具参数"""
    workflow_id: str = Field(description="工作流 ID")


class CreateAndAttachTaskArgs(BaseModel):
    """create_and_attach_task 工具参数"""
    workflow_id: str = Field(description="工作流 ID")
    parameter_values: dict[str, str] | None = Field(
        default=None,
        description="可选的参数值字典，key 对应变量定义中的唯一标识",
    )
    scheme_id: str | None = Field(
        default=None,
        description="可选执行方案 ID；与 selected_node_ids 二选一",
    )
    selected_node_ids: list[str] | None = Field(
        default=None,
        description="可选的执行节点 ID 列表；优先于 scheme_id",
    )
    workspace_mode: str = Field(
        default="task_isolated",
        description="工作空间模式：task_isolated（默认）、named_shared 或 legacy_shared",
    )
    workspace_ref: str | None = Field(
        default=None,
        description="named_shared 模式使用的安全共享名称",
    )
    main_takeover: bool = Field(
        default=False,
        description="是否启用 Main 接管审批；默认关闭，启用后每个 Agent 节点完成时等待 Main 审批",
    )


class ListTasksArgs(BaseModel):
    """list_tasks 工具参数"""
    workflow_id: str = Field(
        default="",
        description="可选工作流 ID；不传则列出当前 Main 的全部任务",
    )
    status: str = Field(
        default="",
        description="按状态过滤：pending/running/completed/failed/stopped，空字符串表示全部",
    )
    limit: int = Field(
        default=20,
        description="返回条数上限",
    )


class TaskRefArgs(BaseModel):
    """Workflow Task 完整引用。"""
    workflow_id: str = Field(
        default="",
        description="工作流 ID。不传则使用当前已绑定工作流",
    )
    task_id: str = Field(
        default="",
        description="任务 ID。不传则使用当前已绑定任务",
    )


class TaskWaitArgs(TaskRefArgs):
    """支持事件驱动等待的 Workflow Task 查询参数。"""
    wait_for: Literal["none", "change", "terminal_or_attention"] = Field(
        default="none",
        description=(
            "等待条件：none=立即返回，change=变化或超时返回，"
            "terminal_or_attention=终态或需要 Main 介入时返回"
        ),
    )
    timeout_seconds: float | None = Field(
        default=0,
        ge=0,
        le=86_400,
        description="最长等待秒数；null 表示无截止时间，仍可取消",
    )


class GetTaskStatusArgs(TaskWaitArgs):
    """get_task_status 工具参数。"""


class StopTaskArgs(BaseModel):
    """stop_task 工具参数"""
    workflow_id: str = Field(
        default="",
        description="工作流 ID。不传则使用当前已绑定工作流",
    )
    task_id: str = Field(
        default="",
        description="任务 ID。不传则使用当前已绑定任务",
    )


class GetTaskResultArgs(TaskWaitArgs):
    """get_task_result 工具参数。"""


class GetNodeMessagesArgs(TaskRefArgs):
    """get_node_messages 工具参数。"""
    node_id: str = Field(description="节点 ID")


class ReadTaskArtifactArgs(TaskRefArgs):
    """read_task_artifact 工具参数。"""
    artifact_ref: str = Field(description="get_task_result 返回的 artifact_ref")
    offset: int = Field(default=0, description="从第几个字符开始读取")
    limit: int = Field(default=20_000, description="最多读取字符数，上限 50000")


class NodeControlArgs(GetNodeMessagesArgs):
    """retry_node / skip_node 工具参数。"""
    expected_attempt_count: int = Field(
        description="从最新任务状态读取的节点 attempt_count",
    )


# ============================================================
# 新增工具工厂
# ============================================================

def create_list_workflows_tool(
    workflow_manager: "WorkflowManager",
) -> StructuredTool:
    """创建 list_workflows 工具 — 列出所有工作流定义。"""

    async def _list_workflows() -> str:
        try:
            workflows = workflow_manager.list_workflows()
            visible_workflows = []
            for workflow in workflows or []:
                workflow_id = workflow.get("workflow_id", "")
                if not workflow_id:
                    continue
                _, policy_error = _load_tool_visible_workflow(
                    workflow_manager,
                    workflow_id,
                )
                if policy_error:
                    continue
                visible_workflows.append(workflow)
            if not visible_workflows:
                return _ok(workflows=[], message="当前没有任何工作流定义")
            return _ok(
                workflows=visible_workflows,
                count=len(visible_workflows),
            )
        except Exception as e:
            logger.exception("list_workflows 失败")
            return _fail(f"查询失败: {e}")

    return StructuredTool(
        name="list_workflows",
        description=(
            "列出所有工作流定义。返回名称、ID、节点数、版本、创建时间和运行状态。"
            "用于发现可用的工作流模板，选择后可用 create_and_attach_task 创建任务。"
        ),
        args_schema=ListWorkflowsArgs,
        func=lambda **kw: None,
        coroutine=_list_workflows,
    )


def create_get_workflow_tool(
    workflow_manager: "WorkflowManager",
) -> StructuredTool:
    """创建 get_workflow 工具 — 获取单个工作流详情（含节点和变量定义）。"""

    async def _get_workflow(workflow_id: str) -> str:
        try:
            wf_data, policy_error = _load_tool_visible_workflow(
                workflow_manager,
                workflow_id,
            )
            if policy_error:
                return policy_error
            if not wf_data:
                return _fail(f"工作流 {workflow_id} 不存在")
            definition = wf_data["definition"]
            nodes_info = []
            for n in definition.get("nodes", []):
                nodes_info.append({
                    "id": n.get("id", ""),
                    "label": n.get("label", ""),
                    "node_type": n.get("node_type", "agent"),
                    "agent_type": n.get("agent_type", ""),
                    "system_prompt_template": n.get("system_prompt_template", ""),
                    "first_message": n.get("first_message", ""),
                    "var_bindings": n.get("var_bindings", {}),
                    "node_params": n.get("node_params", {}),
                })
            variables = definition.get("variables", [])
            edges = definition.get("edges", [])
            return _ok(
                name=definition.get("name", ""),
                workflow_id=workflow_id,
                version=definition.get("version", 0),
                nodes=nodes_info,
                edges=[{"id": e.get("id", ""), "source": e.get("source", ""), "target": e.get("target", "")} for e in edges],
                variables=[
                    {"key": v.get("key", ""), "name": v.get("name", ""),
                     "type": v.get("type", "text"),
                     "required": v.get("required", False),
                     "default": v.get("default", ""),
                     "description": v.get("description", ""),
                     "options": v.get("options", [])}
                    for v in variables
                ],
                node_count=len(nodes_info),
                variable_count=len(variables),
            )
        except Exception as e:
            logger.exception("get_workflow 失败")
            return _fail(f"查询失败: {e}")

    return StructuredTool(
        name="get_workflow",
        description=(
            "获取指定工作流的完整定义，包括节点列表（ID、标签、Agent 类型、system prompt、首条任务消息、变量绑定）、"
            "节点间的连线关系（edges）、以及全局变量定义（含 select 类型的可选项）。"
            "用于全面了解工作流的执行结构、各节点的行为指令和任务模板、以及需要填写的参数。"
        ),
        args_schema=GetWorkflowArgs,
        func=lambda **kw: None,
        coroutine=_get_workflow,
    )


def create_create_and_attach_task_tool(
    workflow_manager: "WorkflowManager",
    session_manager: "SessionManager",
) -> StructuredTool:
    """创建 create_and_attach_task 工具 — 创建 pre_running 任务并绑定当前 session。"""

    async def _create_and_attach_task(
        workflow_id: str,
        parameter_values: dict[str, str] | None = None,
        scheme_id: str | None = None,
        selected_node_ids: list[str] | None = None,
        workspace_mode: str = "task_isolated",
        workspace_ref: str | None = None,
        main_takeover: bool = False,
    ) -> str:
        ctx = get_session_context()
        session_id = ctx.get("session_id", "")

        if not session_id:
            return _fail("无法获取当前会话 ID")

        policy_error = _ensure_tool_execution_allowed(workflow_manager, workflow_id)
        if policy_error:
            return policy_error

        try:
            result = workflow_manager.create_and_attach_task_for_session(
                workflow_id=workflow_id,
                session_id=session_id,
                parameter_values=parameter_values,
                scheme_id=scheme_id,
                selected_node_ids=selected_node_ids,
                workspace_mode=workspace_mode,
                workspace_ref=workspace_ref,
                main_takeover=main_takeover,
            )
            return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            logger.exception("create_and_attach_task 失败")
            return _fail(f"创建失败: {e}")

    return StructuredTool(
        name="create_and_attach_task",
        description=(
            "为当前 Main 创建一个可独立寻址的工作流任务。"
            "创建后任务处于预启动状态（pre_running），"
            "你可以用 set_workflow_variable 填充变量，确认无误后用 start_workflow_task 启动执行。"
            "会话只把新任务记录为最近任务，不影响此前任务继续运行。"
            "默认 task_isolated 工作空间；需要跨任务共享时显式使用 named_shared。"
            "Main 默认只跟踪任务；仅在明确需要逐 Agent 节点审批时设置 main_takeover=true。"
        ),
        args_schema=CreateAndAttachTaskArgs,
        func=lambda **kw: None,
        coroutine=_create_and_attach_task,
    )


def create_list_tasks_tool(
    workflow_manager: "WorkflowManager",
    session_manager: "SessionManager",
) -> StructuredTool:
    """创建 list_tasks 工具 — 列出工作流任务历史。"""

    async def _list_tasks(
        workflow_id: str = "", status: str = "", limit: int = 20,
    ) -> str:
        session_id = _current_session_id()
        if not session_id:
            return _fail("无法获取当前会话 ID", error="session_context_missing")
        if workflow_id:
            policy_error = _ensure_tool_execution_allowed(
                workflow_manager, workflow_id,
            )
            if policy_error:
                return policy_error

        try:
            result = workflow_manager.list_all_tasks(
                workflow_id=workflow_id,
                main_session_id=session_id,
                status=status,
                page_size=max(1, min(limit, 100)),
            )
            tasks = result["tasks"] if isinstance(result, dict) else (result or [])
            visible_tasks = []
            summary_fields = (
                "workflow_id",
                "workflow_name",
                "task_id",
                "name",
                "status",
                "current_node_id",
                "created_at",
                "updated_at",
                "started_at",
                "completed_at",
                "progress",
            )
            for task in tasks:
                task_workflow_id = task.get("workflow_id", "")
                if not task_workflow_id:
                    continue
                _, task_policy_error = _load_tool_visible_workflow(
                    workflow_manager, task_workflow_id,
                )
                if task_policy_error:
                    continue
                # list_tasks 只用于发现 TaskRef 和查看概况。节点输出、参数快照、
                # 尝试历史等大字段由 get_task_status/get_task_result 按需获取。
                visible_tasks.append({
                    key: task[key]
                    for key in summary_fields
                    if key in task
                })
            return _ok(
                workflow_id=workflow_id,
                tasks=visible_tasks,
                total=len(visible_tasks),
                status_filter=status,
            )
        except Exception as e:
            logger.exception("list_tasks 失败")
            return _fail(f"查询失败: {e}")

    return StructuredTool(
        name="list_tasks",
        description=(
            "列出当前 Main 所拥有的工作流任务，支持按 workflow_id、状态和条数过滤。"
            "workflow_id 不传时跨工作流列出，其他 Main 的任务不会返回。"
        ),
        args_schema=ListTasksArgs,
        func=lambda **kw: None,
        coroutine=_list_tasks,
    )


def create_get_task_status_tool(
    workflow_manager: "WorkflowManager",
    session_manager: "SessionManager",
) -> StructuredTool:
    """创建 get_task_status 工具 — 获取单个任务执行状态（含节点进度）。"""

    async def _get_task_status(
        workflow_id: str = "",
        task_id: str = "",
        wait_for: str = "none",
        timeout_seconds: float | None = 0,
    ) -> str:
        workflow_id, task_id, ref_error = _resolve_task_ref(
            session_manager, workflow_id, task_id, "查询状态",
        )
        if ref_error:
            return ref_error
        policy_error = _ensure_tool_execution_allowed(workflow_manager, workflow_id)
        if policy_error:
            return policy_error

        try:
            task, ownership_error = _ensure_task_owned(
                workflow_manager, workflow_id, task_id,
            )
            if ownership_error:
                return ownership_error
            assert task is not None

            task, wait_metadata, wait_error = await _wait_for_task_snapshot(
                workflow_manager,
                workflow_id,
                task_id,
                task,
                wait_for=wait_for,
                timeout_seconds=timeout_seconds,
            )
            if wait_error:
                return wait_error
            assert task is not None

            nodes_summary = {}
            for nid, ns in task.get("node_states", {}).items():
                nodes_summary[nid] = {
                    "status": ns.get("status", "pending"),
                    "summary": ns.get("summary", ""),
                    "error": ns.get("error", ""),
                    "attempt_count": ns.get("attempt_count", 0),
                    "automatic_retry_count": ns.get("automatic_retry_count", 0),
                    "next_retry_at": ns.get("next_retry_at"),
                    "available_actions": ns.get("available_actions", []),
                    "started_at": ns.get("started_at"),
                    "completed_at": ns.get("completed_at"),
                }
            return _ok(
                task_id=task_id,
                workflow_id=workflow_id,
                name=task.get("name", ""),
                status=task.get("status", "unknown"),
                current_node_id=task.get("current_node_id", ""),
                progress=_task_progress_from_dict(task),
                node_states=nodes_summary,
                started_at=task.get("started_at", ""),
                completed_at=task.get("completed_at", ""),
                updated_at=task.get("updated_at", ""),
                **wait_metadata,
            )
        except Exception as e:
            logger.exception("get_task_status 失败")
            return _fail(f"查询失败: {e}")

    return StructuredTool(
        name="get_task_status",
        description=(
            "获取当前 Main 所拥有任务的最新状态、节点进度、错误和可用恢复动作。"
            "可事件驱动等待状态变化、终态或需要 Main 介入的状态。"
            "建议显式提供 workflow_id/task_id；两者都省略时使用最近任务。"
        ),
        args_schema=GetTaskStatusArgs,
        func=lambda **kw: None,
        coroutine=_get_task_status,
    )


def create_stop_task_tool(
    workflow_manager: "WorkflowManager",
    session_manager: "SessionManager",
) -> StructuredTool:
    """创建 stop_task 工具 — 停止运行中的任务。"""

    async def _stop_task(workflow_id: str = "", task_id: str = "") -> str:
        workflow_id, task_id, ref_error = _resolve_task_ref(
            session_manager, workflow_id, task_id, "停止任务",
        )
        if ref_error:
            return ref_error
        policy_error = _ensure_tool_execution_allowed(workflow_manager, workflow_id)
        if policy_error:
            return policy_error
        _, ownership_error = _ensure_task_owned(
            workflow_manager, workflow_id, task_id,
        )
        if ownership_error:
            return ownership_error

        try:
            result = await workflow_manager.stop_task(workflow_id, task_id)
            return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            logger.exception("stop_task 失败")
            return _fail(f"停止失败: {e}")

    return StructuredTool(
        name="stop_task",
        description=(
            "停止一个正在运行的工作流任务。"
            "建议显式提供 workflow_id/task_id；两者都省略时使用最近任务。"
        ),
        args_schema=StopTaskArgs,
        func=lambda **kw: None,
        coroutine=_stop_task,
    )
