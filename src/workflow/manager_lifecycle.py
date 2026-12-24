"""WorkflowManager 的定义维护与任务执行方法。"""

from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import logging
import re
import shutil

from src.core.process_groups import finish_cleanup

from .definition import (
    ExecutionScheme,
    NodeExecutionState,
    WorkflowDef,
    WorkflowTask,
    WorkflowVariable,
    _generate_id,
    _now_iso,
)
from .execution_budget import parse_execution_budget
from .task_overrides import TaskOverrideValidationError
from .task_persistence import write_task_state_file

logger = logging.getLogger("src.workflow.manager")


class WorkflowManagerLifecycleMixin:
    @staticmethod
    def _task_change_key(workflow_id: str, task_id: str) -> str:
        return f"{workflow_id}\0{task_id}"

    def _signal_task_update(self, workflow_id: str, task: WorkflowTask) -> None:
        broadcaster = getattr(self, "_task_changes", None)
        if broadcaster is not None:
            broadcaster.publish(self._task_change_key(workflow_id, task.task_id))

    def signal_remote_task_update(self, workflow_id: str, task_id: str) -> None:
        self._task_changes.publish(self._task_change_key(workflow_id, task_id))

    async def wait_for_task_update(
        self,
        workflow_id: str,
        task_id: str,
        timeout_seconds: float | None,
    ) -> bool:
        """等待任务一次更新；返回后调用方必须重读持久化快照。"""
        return await self._task_changes.wait(
            self._task_change_key(workflow_id, task_id),
            timeout_seconds,
        )

    def get_execution_control(self) -> dict:
        """Return the persisted admission mode without scanning Task history."""
        return self._execution_control.read()

    def _new_task_admission_result(self) -> dict | None:
        state = self._execution_control.read()
        if state["accepting_new_tasks"]:
            return None
        return {
            "success": False,
            "error": "runtime_draining",
            "message": "运行时正在排空，暂不接受新的工作流任务",
            "retry_after_seconds": state["retry_after_seconds"],
            "execution_control": state,
        }

    def _freeze_snapshot_definition(
        self,
        workflow_id: str,
        definition: dict,
        parameter_values: dict | None,
    ) -> dict:
        """Bind a Task snapshot to the process inputs it will execute."""
        resolver = self._get_effective_agent_resolver()
        from .runtime_guards import freeze_workflow_runtime_guards

        return freeze_workflow_runtime_guards(
            definition,
            workflow_dir=self._resolve_wf_dir(workflow_id),
            parameter_values=parameter_values,
            effective_agent_resolver=resolver,
        )

    def _get_effective_agent_resolver(self):
        resolver = getattr(
            self._session_manager,
            "get_effective_agent_definition",
            None,
        )
        if not callable(resolver):
            def missing_resolver(*_args, **_kwargs):
                raise RuntimeError(
                    "SessionManager 未提供 Agent 运行身份解析器，"
                    "拒绝创建含 Agent 节点的 Workflow Task"
                )
            return missing_resolver
        return resolver

    def _refresh_snapshot_agent_guards(
        self,
        definition: dict,
        parameter_values: dict,
    ) -> dict:
        from .runtime_guards import refresh_agent_runtime_guards

        return refresh_agent_runtime_guards(
            definition,
            parameter_values=parameter_values,
            effective_agent_resolver=self._get_effective_agent_resolver(),
        )

    def is_workflow_owner_enabled(self, workflow_id: str) -> bool:
        """扩展拥有的工作流仅在对应扩展运行时允许写入。"""
        try:
            wf_dir = self._resolve_wf_dir(workflow_id)
        except ValueError:
            return False
        return (
            self._extension_manager is None
            or self._extension_manager.workflow_owner_enabled(wf_dir)
        )

    @staticmethod
    def _workflow_read_only_result(workflow_id: str) -> dict:
        return {
            "success": False,
            "message": (
                f"工作流 {workflow_id} 所属扩展未处于运行状态，"
                "当前仅允许读取历史任务"
            ),
        }

    def get_workflow(self, workflow_id: str) -> dict | None:
        """获取单个工作流的完整定义。"""
        try:
            wf_dir = self._resolve_wf_dir(workflow_id)
        except ValueError:
            return None
        def_file = wf_dir / "definition.json"
        if not def_file.exists():
            return None
        if not self.is_workflow_owner_enabled(workflow_id):
            return None
        try:
            wf_def = WorkflowDef.from_dict(json.loads(def_file.read_text(encoding='utf-8')))
            return {"definition": wf_def.to_dict()}
        except Exception:
            logger.exception(f"加载工作流失败: {workflow_id}")
            return None

    def get_workflow_execution_identity(self, workflow_id: str) -> dict | None:
        """Return hashes for the actual inline scripts Core would execute."""
        workflow = self.get_workflow(workflow_id)
        if workflow is None:
            return None
        from .runtime_guards import build_workflow_execution_identity

        return build_workflow_execution_identity(
            workflow["definition"],
            workflow_dir=self._resolve_wf_dir(workflow_id),
        )

    def get_workflow_execution_policy(self, workflow_id: str) -> str:
        """Read policy without collapsing disabled/corrupt definitions to missing."""
        try:
            definition_path = self._resolve_wf_dir(workflow_id) / "definition.json"
        except ValueError:
            return "invalid"
        if not definition_path.exists():
            return "not_found"
        try:
            raw = json.loads(definition_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.exception("读取 Workflow 执行策略失败: %s", workflow_id)
            return "unavailable"
        policy = raw.get("http_execution_policy")
        if policy in (None, ""):
            return "public"
        return policy if policy in {"public", "internal_only"} else "invalid"

    def create_workflow(self, data: dict) -> dict:
        """创建新工作流定义。"""
        nodes = [
            {"agent_type": "subagent", **node} if node.get("node_type", "agent") == "agent" else node
            for node in data.get("nodes", [])
        ]
        wf_def = WorkflowDef.from_dict({**data, "nodes": nodes})
        wf_def.workflow_id = data.get("workflow_id", _generate_id("wf"))
        if not self.is_workflow_owner_enabled(wf_def.workflow_id):
            return self._workflow_read_only_result(wf_def.workflow_id)
        wf_def.version = 1
        # 自动配对并行/汇聚网关（如有）
        wf_def.auto_pair_gateways()

        wf_dir = self._resolve_wf_dir(wf_def.workflow_id)
        if wf_dir.exists():
            return {
                "success": False,
                "error": "workflow_already_exists",
                "message": f"工作流 {wf_def.workflow_id} 已存在",
            }
        # 确保 workflow 目录存在
        wf_dir.mkdir(parents=True, exist_ok=True)
        (wf_dir / "tasks").mkdir(exist_ok=True)
        (wf_dir / "script").mkdir(exist_ok=True)

        # 保存定义
        self._save_definition(wf_def)

        # 创建 workspace 目录结构
        self._ws_manager.create_workflow_workspace(wf_def.workflow_id)

        logger.info(f"工作流已创建: {wf_def.workflow_id} [{wf_def.name}]")
        return {"definition": wf_def.to_dict()}

    def update_workflow(self, workflow_id: str, data: dict) -> dict | None:
        """更新工作流定义。"""
        existing = self.get_workflow(workflow_id)
        if not existing:
            return None

        wf_def = WorkflowDef.from_dict(data)
        wf_def.workflow_id = workflow_id
        old_version = existing["definition"].get("version", 1)
        if existing["definition"].get("http_execution_policy") == "internal_only":
            wf_def.http_execution_policy = "internal_only"
        try:
            old_version = int(old_version)
        except (ValueError, TypeError):
            old_version = 0
        wf_def.version = old_version + 1
        wf_def.updated_at = _now_iso()
        # 自动配对并行/汇聚网关
        wf_def.auto_pair_gateways()

        self._save_definition(wf_def)
        logger.info(f"工作流已更新: {workflow_id} v{wf_def.version}")
        return {"definition": wf_def.to_dict()}

    def validate_workflow(self, data: dict) -> dict:
        """校验工作流定义的连线完整性（不保存）。"""
        try:
            wf_def = WorkflowDef.from_dict(data)
            # 自动配对并行/汇聚网关
            pairing_errors = wf_def.auto_pair_gateways()
            errors = wf_def.validate()
            all_errors = errors + pairing_errors
            return {"valid": len(all_errors) == 0, "errors": all_errors, "workflow_id": data.get("workflow_id", "")}
        except Exception as e:
            logger.exception("校验工作流定义失败")
            return {"valid": False, "errors": [str(e)], "workflow_id": ""}

    async def delete_workflow(self, workflow_id: str) -> bool:
        """删除工作流定义和 workspace。"""
        if not self.is_workflow_owner_enabled(workflow_id):
            return False
        try:
            wf_dir = self._resolve_wf_dir(workflow_id)
        except ValueError:
            return False
        if not wf_dir.exists():
            return False

        tasks_dir = wf_dir / "tasks"
        active_statuses = {"running", "retry_waiting", "resume_pending"}
        if tasks_dir.exists():
            for task_path in sorted(tasks_dir.glob("*.json")):
                task = self._load_task(workflow_id, task_path.stem)
                if task is None or task.status not in active_statuses:
                    continue
                stopped = await self.stop_task(workflow_id, task.task_id)
                if not stopped.get("success", False):
                    logger.error(
                        "删除 Workflow 前停止 Task 失败: workflow=%s task=%s result=%s",
                        workflow_id,
                        task.task_id,
                        stopped,
                    )
                    return False

        # 清理 workspace
        self._ws_manager.cleanup_workflow_workspace(workflow_id)

        # 删除定义目录
        try:
            shutil.rmtree(wf_dir)
        except OSError as e:
            logger.error(f"删除工作流目录失败 {wf_dir}: {e}")
            raise
        logger.info(f"工作流已删除: {workflow_id}")
        return True

    def get_schemes(self, workflow_id: str) -> list[dict] | None:
        """获取工作流的所有执行方案列表。"""
        wf_data = self.get_workflow(workflow_id)
        if not wf_data:
            return None
        wf_def = WorkflowDef.from_dict(wf_data["definition"])
        return [s.to_dict() for s in wf_def.execution_schemes]

    def create_scheme(self, workflow_id: str, name: str,
                       selected_node_ids: list[str]) -> dict | None:
        """创建新的执行方案（持久化到 definition.json）。"""
        wf_data = self.get_workflow(workflow_id)
        if not wf_data:
            return None
        wf_def = WorkflowDef.from_dict(wf_data["definition"])

        # 校验选中节点 ID 是否有效
        valid_ids = {n.id for n in wf_def.nodes}
        invalid_ids = [nid for nid in selected_node_ids if nid not in valid_ids]
        if invalid_ids:
            raise ValueError(f"以下节点不存在: {', '.join(invalid_ids)}")

        scheme = ExecutionScheme(name=name, selected_node_ids=selected_node_ids)
        wf_def.execution_schemes.append(scheme)
        wf_def.bump_version()
        self._save_definition(wf_def)
        logger.info(f"执行方案已创建: {scheme.id} [{scheme.name}] (wf={workflow_id})")
        return scheme.to_dict()

    def update_scheme(self, workflow_id: str, scheme_id: str,
                       name: str | None = None,
                       selected_node_ids: list[str] | None = None) -> dict | None:
        """更新执行方案（名称或选中节点列表）。"""
        wf_data = self.get_workflow(workflow_id)
        if not wf_data:
            return None
        wf_def = WorkflowDef.from_dict(wf_data["definition"])

        scheme = next((s for s in wf_def.execution_schemes if s.id == scheme_id), None)
        if scheme is None:
            raise ValueError(f"执行方案不存在: {scheme_id}")

        if name is not None:
            scheme.name = name
        if selected_node_ids is not None:
            valid_ids = {n.id for n in wf_def.nodes}
            invalid_ids = [nid for nid in selected_node_ids if nid not in valid_ids]
            if invalid_ids:
                raise ValueError(f"以下节点不存在: {', '.join(invalid_ids)}")
            scheme.selected_node_ids = selected_node_ids

        scheme.updated_at = _now_iso()
        wf_def.bump_version()
        self._save_definition(wf_def)
        logger.info(f"执行方案已更新: {scheme_id} (wf={workflow_id})")
        return scheme.to_dict()

    def delete_scheme(self, workflow_id: str, scheme_id: str) -> bool:
        """删除执行方案。"""
        wf_data = self.get_workflow(workflow_id)
        if not wf_data:
            return False
        wf_def = WorkflowDef.from_dict(wf_data["definition"])

        before_count = len(wf_def.execution_schemes)
        wf_def.execution_schemes = [s for s in wf_def.execution_schemes if s.id != scheme_id]
        if len(wf_def.execution_schemes) == before_count:
            return False  # 方案不存在，视为删除失败

        wf_def.bump_version()
        self._save_definition(wf_def)
        logger.info(f"执行方案已删除: {scheme_id} (wf={workflow_id})")
        return True

    def _resolve_disabled_nodes(self, definition: WorkflowDef,
                                  scheme_id: str | None = None,
                                  selected_node_ids: list[str] | None = None) -> set[str]:
        """根据方案 ID 或选中节点列表，计算出需要禁用的节点 ID 集合。

        逻辑: disabled_node_ids = 全量可执行节点 - 选中节点
        起点/终点标记和不包括在 nodes 中的网关 ID 永远不会被禁用。
        """
        all_executable = {n.id for n in definition.nodes
                          if not (n.id.startswith("__") and n.id.endswith("__"))}

        if selected_node_ids is not None:
            selected_set = set(selected_node_ids) & all_executable
            return all_executable - selected_set

        if scheme_id:
            scheme = next((s for s in definition.execution_schemes if s.id == scheme_id), None)
            if scheme:
                selected_set = set(scheme.selected_node_ids) & all_executable
                return all_executable - selected_set

        return set()  # 不选方案也不传列表 → 全部执行

    def create_task(self, workflow_id: str, from_node_id: str | None = None,
                    parameter_values: dict[str, str] | None = None,
                    disabled_node_ids: list[str] | None = None,
                    workspace_override: str | None = None,
                    scheme_id: str | None = None,
                    selected_node_ids: list[str] | None = None,
                    execution_budget: dict | None = None) -> dict | None:
        """从工作流定义创建一个新任务实例（不启动，仅创建）。

        创建时保存当前工作流定义的快照，确保任务不受后续编辑影响（bk-sops 模式）。
        同时保存用户填写的参数值和变量定义快照。

        Args:
            workspace_override: 用户指定的工作空间覆盖路径（空则使用默认路径）
            scheme_id: 执行方案 ID（与 selected_node_ids 互斥，优先 selected_node_ids）
            selected_node_ids: 直接指定的选中节点列表（与 scheme_id 互斥，优先此项）
            execution_budget: 可选任务级 LLM 预算；契约见 docs/task-execution-budget.md

        Returns:
            包含 task_id 的字典，失败返回 None
        """
        if not self.is_workflow_owner_enabled(workflow_id):
            return None
        admission_error = self._new_task_admission_result()
        if admission_error is not None:
            return admission_error
        wf_data = self.get_workflow(workflow_id)
        if not wf_data:
            return None

        definition = WorkflowDef.from_dict(wf_data["definition"])
        # 确保并行/汇聚网关配对正确后再保存快照
        pairing_errors = definition.auto_pair_gateways()
        if pairing_errors:
            logger.warning(f"网关配对警告 (workflow={workflow_id}): {pairing_errors}")
        # 生成默认任务名称: workflow名 + 时间戳
        from datetime import datetime
        default_name = f"{definition.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        def_dict = definition.to_dict()  # 只序列化一次，后续复用
        try:
            self._freeze_snapshot_definition(
                workflow_id,
                def_dict,
                parameter_values,
            )
        except Exception:
            logger.exception(
                "冻结 Workflow Task 运行身份失败: workflow=%s",
                workflow_id,
            )
            return None
        try:
            frozen_execution_budget = parse_execution_budget(execution_budget)
        except TaskOverrideValidationError as exc:
            logger.info(
                "Workflow Task 执行预算校验失败: workflow=%s code=%s",
                workflow_id,
                exc.code,
            )
            return exc.to_result()

        # 解析 disabled_node_ids：scheme_id / selected_node_ids / disabled_node_ids 三选一
        final_disabled: list[str] = []
        resolved_scheme_id: str | None = None
        if selected_node_ids is not None:
            final_disabled = sorted(self._resolve_disabled_nodes(
                definition, selected_node_ids=selected_node_ids))
        elif scheme_id:
            final_disabled = sorted(self._resolve_disabled_nodes(
                definition, scheme_id=scheme_id))
            resolved_scheme_id = scheme_id
        elif disabled_node_ids is not None:
            final_disabled = list(disabled_node_ids)

        # 工作空间覆盖：保留原始用户输入，引擎运行时解析
        ws_override = workspace_override.strip() if workspace_override else None

        task = WorkflowTask(
            workflow_id=workflow_id,
            name=default_name,
            status="pending",
            created_at=_now_iso(),
            snapshot_definition=def_dict,  # 保存配对后的定义快照
            parameter_values=parameter_values or {},
            snapshot_variables=def_dict.get("variables", []),
            disabled_node_ids=final_disabled,
            scheme_id=resolved_scheme_id,
            workspace_override=ws_override,
            execution_budget=frozen_execution_budget,
        )

        # 预先标记被禁用的节点为 skipped，确保任务加载时就反映正确状态
        for nid in final_disabled:
            task.node_states[nid] = NodeExecutionState(
                node_id=nid, status="skipped", completed_at=_now_iso(),
            )

        # 确保 tasks 目录存在
        wf_dir = self._resolve_wf_dir(workflow_id)
        tasks_dir = wf_dir / "tasks"
        tasks_dir.mkdir(parents=True, exist_ok=True)

        self._save_task(task)
        logger.info(f"任务已创建: {task.task_id} (工作流: {workflow_id})")
        created = {
            "task_id": task.task_id,
            "workflow_id": workflow_id,
            "status": "pending",
            "definition": wf_data["definition"],
        }
        if task.execution_budget:
            created["execution_budget"] = deepcopy(task.execution_budget)
        return created

    async def run_task(self, workflow_id: str, task_id: str,
                       from_node_id: str | None = None) -> dict:
        """启动一个已创建的任务。

        Args:
            workflow_id: 工作流 ID
            task_id: 任务 ID
            from_node_id: 从指定节点开始（用于回滚/重试）
        """
        if not self.is_workflow_owner_enabled(workflow_id):
            return self._workflow_read_only_result(workflow_id)
        task = self._load_task(workflow_id, task_id)
        if task is None:
            return {"success": False, "message": f"任务 {task_id} 不存在"}

        from src.agent.session_checkpoint import checkpoint_preflight
        await checkpoint_preflight(kind="workflow")
        routed = await self._route_async_task_operation(
            "run_task",
            task,
            workflow_id=workflow_id,
            task_id=task_id,
            from_node_id=from_node_id,
        )
        if routed is not None:
            return routed

        if task.main_takeover:
            self._assign_controller(task)

        ownership_error = self._task_ownership_error(task)
        if ownership_error is not None:
            return ownership_error

        if task.status not in {"pending", "resume_pending"}:
            return {
                "success": False,
                "error": "task_state_conflict",
                "message": (
                    f"任务状态为 {task.status}；仅待启动任务可以启动。"
                    "失败节点请使用节点重试或跳过操作"
                ),
            }

        if task.status == "pending":
            admission_error = self._new_task_admission_result()
            if admission_error is not None:
                return admission_error

        if task.main_takeover and task.main_session_id not in self._session_manager.sessions:
            return {
                "success": False,
                "error": "main_takeover_unavailable",
                "message": "Main 接管审批不可用：任务所属 Main Session 不在运行期",
            }

        if task_id in self._running_tasks:
            t = self._running_tasks[task_id]
            if not t.done():
                return {"success": False, "message": "任务已在运行中"}

        # 优先使用任务快照定义，回退到当前定义
        if task.snapshot_definition:
            definition = WorkflowDef.from_dict(task.snapshot_definition)
        else:
            wf_data = self.get_workflow(workflow_id)
            if not wf_data:
                return {"success": False, "message": f"工作流 {workflow_id} 不存在"}
            definition = WorkflowDef.from_dict(wf_data["definition"])

        # 确保并行/汇聚网关配对正确（快照或文件可能丢失 converge_gateway_id）
        pairing_errors = definition.auto_pair_gateways()
        if pairing_errors:
            logger.warning(f"网关配对警告 (task={task_id}): {pairing_errors}")

        # 局部重跑使用新的节点状态对象，避免上一轮的 Session、
        # 跳过标记、控制计数、子节点和迭代状态泄漏到新一轮。只保留
        # 累计 Token 账本与结构化打回审计；执行引擎会按 call_id 合并账本。
        # 旧的“从节点重跑”是一轮新的局部执行，不能沿用上一轮冻结的
        # 条件选择或循环游标；精确失败恢复由 retry_node API 负责。
        if from_node_id:
            task.control_flow_state = {}
        if from_node_id and task.node_states:
            execution_order = task.get_execution_order(definition)
            try:
                idx = execution_order.index(from_node_id)
                for nid in execution_order[idx:]:
                    state = task.node_states.get(nid)
                    task.node_states[nid] = NodeExecutionState(
                        node_id=nid,
                        token_usage=deepcopy(state.token_usage) if state else None,
                        token_usage_calls=(
                            deepcopy(state.token_usage_calls) if state else []
                        ),
                        rejection_history=(
                            deepcopy(state.rejection_history) if state else []
                        ),
                        iteration_history=(
                            deepcopy(state.iteration_history) if state else []
                        ),
                        archived_child_usage=state.snapshot_child_usage() if state else [],
                    )
            except ValueError:
                pass

        task.status = "running"
        task.started_at = _now_iso()
        task.completed_at = None
        task.current_node_id = None
        self._save_task(task)
        self._push_task_update(workflow_id, task)

        # 异步启动
        coro = asyncio.create_task(
            self._run_task_coroutine(workflow_id, task_id, definition, task, from_node_id)
        )
        self._running_tasks[task_id] = coro

        return {
            "success": True,
            "message": "任务已启动",
            "task_id": task_id,
            "workflow_id": workflow_id,
        }

    async def create_and_run_task(self, workflow_id: str,
                                   from_node_id: str | None = None,
                                   parameter_values: dict[str, str] | None = None) -> dict:
        """创建并立即启动任务（便捷方法，兼容旧的 run_workflow 行为）。"""
        if not self.is_workflow_owner_enabled(workflow_id):
            return self._workflow_read_only_result(workflow_id)
        result = self.create_task(workflow_id, from_node_id, parameter_values=parameter_values)
        if result is None:
            return {"success": False, "message": f"工作流 {workflow_id} 不存在"}
        if not result.get("task_id"):
            return result
        return await self.run_task(workflow_id, result["task_id"], from_node_id)

    async def _finish_task_stop(
        self, workflow_id: str, task_id: str, runner: asyncio.Task,
    ) -> None:
        try:
            await runner
        except asyncio.CancelledError:
            pass

        self._running_tasks.pop(task_id, None)
        task = self._load_task(workflow_id, task_id)
        # Cancellation before the runner starts bypasses its result handler.
        if task and task.status not in {"completed", "failed", "stopped", "cancelled"}:
            task.status = "stopped"
            task.completed_at = _now_iso()
            self._save_task(task)
            self._push_task_update(workflow_id, task)

    async def delete_tasks_for_main_session(self, main_session_id: str) -> dict:
        """删除一个 Main 会话所属的全部 Workflow Task。

        会话树删除必须先停止 Task，避免执行协程在会话文件删除后继续写回
        Workflow Agent 状态。这里不依赖 Workflow 当前是否启用：已持久化的
        Task 仍属于被删除 Main 的历史，必须一并清理。
        """
        tasks = self.list_all_tasks(
            main_session_id=main_session_id,
            page_size=100_000,
        )["tasks"]
        deleted_task_ids: list[str] = []
        deleted_tasks: list[dict[str, str]] = []

        for task in tasks:
            workflow_id = str(task["workflow_id"])
            task_id = str(task["task_id"])
            result = await self._delete_task_for_main_session(
                workflow_id,
                task_id,
            )
            if not result["success"]:
                return {
                    "success": False,
                    "message": result["message"],
                    "deleted_task_ids": deleted_task_ids,
                    "deleted_tasks": deleted_tasks,
                }
            deleted_task_ids.append(task_id)
            deleted_tasks.append({"workflow_id": workflow_id, "task_id": task_id})

        return {
            "success": True,
            "message": f"已删除 {len(deleted_task_ids)} 个关联工作流任务",
            "deleted_task_ids": deleted_task_ids,
            "deleted_tasks": deleted_tasks,
        }

    async def _persist_cancelled_execution(
        self, workflow_id: str, task: WorkflowTask,
    ) -> None:
        # Main Session finalization can be cancelled after execution has
        # already determined the task's result.
        if task.status not in {"completed", "failed"}:
            task.status = "stopped"
            task.completed_at = _now_iso()
        self._save_task(task)
        self._push_task_update(workflow_id, task)
        await self._release_terminal_task_sessions(task)

    def _push_task_update(self, workflow_id: str, task: WorkflowTask) -> None:
        """在引擎已初始化时推送任务快照，保留轻量测试与迁移兼容性。"""
        self._signal_task_update(workflow_id, task)
        engine = getattr(self, "_engine", None)
        push_update = getattr(engine, "_push_wf_task_update", None)
        if callable(push_update):
            push_update(workflow_id, task)
