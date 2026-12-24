"""
WorkflowManager — 工作流生命周期管理器

负责工作流定义的 CRUD、任务创建/运行/停止、状态查询和历史记录管理。

编辑与运行分离架构：
- 工作流定义 (definition.json) 是可编辑的模板
- 任务实例 (tasks/{task_id}.json) 是独立的运行实例，同一工作流可同时运行多个任务
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import logging
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from src.config import DATA_DIR, WORKFLOWS_DIR
from src.core.change_broadcaster import ChangeBroadcaster
from src.core.process_groups import finish_cleanup
from .active_task_index import ActiveTaskIndex
from .definition import (
    WorkflowDef, WorkflowTask, NodeExecutionState,
    WorkflowVariable, ExecutionScheme, _now_iso, _generate_id,
)
from .engine import WorkflowEngine
from .execution_control import ExecutionControl
from .execution_routing import WorkflowExecutionRoutingMixin
from .main_task_creation import WorkflowMainTaskCreationMixin
from .task_queries import TaskQueryMixin
from .task_persistence import write_task_state_file
from .execution_budget import parse_execution_budget
from .task_overrides import TaskOverrideValidationError
from .task_recovery import WorkflowTaskRecoveryMixin
from .checkpoint_control import WorkflowCheckpointControlMixin
from .checkpoint_branches import WorkflowCheckpointBranchesMixin
from .workflow_compat import WorkflowCompatibilityMixin
from .manager_lifecycle import WorkflowManagerLifecycleMixin
from .manager_task_control import WorkflowManagerTaskControlMixin
from src.core.workspace_manager import WorkspaceManager

if TYPE_CHECKING:
    from src.agent.session_manager import SessionManager

logger = logging.getLogger(__name__)


def workflow_owner(wf_dir: Path) -> str | None:
    """Plugin that provides the workflow in `wf_dir`, from its extension marker; None for user workflows."""
    marker = wf_dir / ".extension.json"
    if not marker.is_file():
        return None
    try:
        owner = json.loads(marker.read_text(encoding="utf-8")).get("owner")
    except (OSError, ValueError, AttributeError):
        return None
    return owner if isinstance(owner, str) and owner else None


class WorkflowManager(
    WorkflowManagerLifecycleMixin,
    WorkflowManagerTaskControlMixin,
    WorkflowCheckpointBranchesMixin,
    WorkflowCheckpointControlMixin,
    WorkflowExecutionRoutingMixin,
    WorkflowMainTaskCreationMixin,
    WorkflowTaskRecoveryMixin,
    WorkflowCompatibilityMixin,
    TaskQueryMixin,
):
    """管理工作流定义、任务执行与状态。"""

    def __init__(self, session_manager: "SessionManager", extension_manager=None):
        self._session_manager = session_manager
        self._extension_manager = extension_manager
        self._ws_manager = WorkspaceManager()
        workflow_environment = (
            extension_manager.workflow_environment
            if extension_manager is not None
            else None
        )
        self._engine = WorkflowEngine(
            session_manager,
            workflow_environment=workflow_environment,
        )
        self._task_changes = ChangeBroadcaster()
        self._engine.set_task_update_listener(self._signal_task_update)
        self._engine.set_workspace_manager(self._ws_manager)
        self._running_tasks: dict[str, asyncio.Task] = {}  # key: task_id
        self._execution_delegate = None
        self._local_executor_identity = None
        self._execution_control = ExecutionControl(DATA_DIR, WORKFLOWS_DIR)
        self._active_task_index = ActiveTaskIndex(WORKFLOWS_DIR)
        self._init_task_recovery()
        WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)












    # ============================================================
    # 工作流定义 CRUD
    # ============================================================

    def list_workflows(self, *, include_task_status: bool = True) -> list[dict]:
        """列出定义概要；资源选择器可跳过任务历史扫描。"""
        workflows = []
        if not WORKFLOWS_DIR.exists():
            return workflows
        for wf_dir in sorted(WORKFLOWS_DIR.iterdir()):
            if not wf_dir.is_dir():
                continue
            if not self.is_workflow_owner_enabled(wf_dir.name):
                continue
            def_file = wf_dir / "definition.json"
            if not def_file.exists():
                continue
            try:
                wf_def = WorkflowDef.from_dict(json.loads(def_file.read_text(encoding='utf-8')))
                # 统计该工作流下运行中的任务数（预构建 running set，遍历目录）
                tasks_dir = wf_dir / "tasks"
                running_task_count = 0
                if include_task_status and tasks_dir.exists():
                    for f in tasks_dir.iterdir():
                        task = self._load_task(wf_dir.name, f.stem)
                        if task and task.status in {
                            "running", "retry_waiting", "resume_pending",
                        }:
                            running_task_count += 1
                summary = {
                    "workflow_id": wf_def.workflow_id,
                    "name": wf_def.name,
                    # Plugin that provides this workflow; None for workflows the user created.
                    "owner": workflow_owner(wf_dir),
                    "node_count": len(wf_def.nodes),
                    "version": wf_def.version,
                    "created_at": wf_def.created_at,
                    "updated_at": wf_def.updated_at,
                }
                if include_task_status:
                    summary.update(
                        status="running" if running_task_count > 0 else "idle",
                        running_tasks=running_task_count,
                    )
                workflows.append(summary)
            except Exception:
                logger.exception(f"加载工作流定义失败: {wf_dir.name}")
        return workflows







    # ============================================================
    # 执行方案管理
    # ============================================================






    # ============================================================
    # 任务管理（编辑与运行分离）
    # ============================================================








    # ============================================================
    # 内部方法
    # ============================================================










    def _resolve_wf_dir(self, workflow_id: str) -> Path:
        """获取工作流目录路径（带路径穿越防护）。

        所有使用 WORKFLOWS_DIR / workflow_id 的位置应统一调用此方法。
        """
        safe_id = self._sanitize_id(workflow_id)
        if not safe_id:
            raise ValueError(f"无效的 workflow_id: {workflow_id!r}")
        path = WORKFLOWS_DIR / safe_id
        if not path.resolve().is_relative_to(WORKFLOWS_DIR.resolve()):
            raise ValueError(f"工作流路径逃逸出工作流目录: {path}")
        return path

    def _get_task_path(self, workflow_id: str, task_id: str) -> Path:
        """获取任务文件路径（带路径穿越防护）。"""
        safe_wf = self._sanitize_id(workflow_id)
        safe_task = self._sanitize_id(task_id)
        if not safe_wf or not safe_task:
            raise ValueError(f"无效的 workflow_id 或 task_id: {workflow_id!r}, {task_id!r}")
        path = WORKFLOWS_DIR / safe_wf / "tasks" / f"{safe_task}.json"
        if not path.resolve().is_relative_to(WORKFLOWS_DIR.resolve()):
            raise ValueError(f"任务路径逃逸出工作流目录: {path}")
        return path

    # ============================================================
    # Public Task 操作 API
    # ============================================================


    # ============================================================
    # Main 接管模式 API
    # ============================================================





