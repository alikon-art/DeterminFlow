"""WorkflowManager 的任务持久化、变量与审批方法。"""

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


class WorkflowManagerTaskControlMixin:
    async def stop_task(self, workflow_id: str, task_id: str) -> dict:
        """Stop existing work, including during its owner's startup/teardown.

        Creating/running tasks still requires a running owner. Cancellation
        keeps the existing Executor routing and epoch checks below.
        """
        task = self._load_task(workflow_id, task_id)
        if task is not None and self._should_delegate_task(task):
            async with self._task_control_lock(task_id):
                current = self._load_task(workflow_id, task_id)
                if current is None:
                    return {"success": False, "message": f"任务 {task_id} 不存在"}
                routed = await self._route_async_task_operation(
                    "stop_task", current,
                    workflow_id=workflow_id,
                    task_id=task_id,
                )
                assert routed is not None
                return routed
        if task is not None:
            ownership_error = self._task_ownership_error(task)
            if ownership_error is not None:
                return ownership_error
        async with self._task_control_lock(task_id):
            coro = self._running_tasks.get(task_id)
            if coro is None:
                task = self._load_task(workflow_id, task_id)
                if task and task.status == "pre_running":
                    task.status = "stopped"
                    task.current_node_id = None
                    task.completed_at = _now_iso()
                    self._save_task(task)
                    self._push_task_update(workflow_id, task)
                    return {
                        "success": True,
                        "message": "预启动任务已停止",
                        "task_id": task_id,
                    }
                if task and task.status == "pending":
                    self._get_task_path(workflow_id, task_id).unlink(missing_ok=True)
                    self._active_task_index.remove(workflow_id, task_id)
                    logger.info("未启动任务已丢弃: %s", task_id)
                    return {
                        "success": True, "message": "未启动任务已丢弃",
                        "task_id": task_id,
                    }
                if task and task.status in {
                    "running", "retry_waiting", "resume_pending",
                }:
                    self._cancel_retry_timer(task_id)
                    task.status = "stopped"
                    task.current_node_id = None
                    task.completed_at = _now_iso()
                    self._save_task(task)
                    self._push_task_update(workflow_id, task)
                    logger.info(
                        "无本地执行器的任务已停止: %s (工作流: %s)",
                        task_id,
                        workflow_id,
                    )
                    return {
                        "success": True,
                        "message": "进程重启遗留任务已停止",
                        "task_id": task_id,
                    }
                return {"success": False, "message": "任务未在运行"}

            if coro.done():
                self._running_tasks.pop(task_id, None)
                return {"success": True, "message": "任务已完成"}

            self._cancel_retry_timer(task_id)
            coro.cancel()
            await finish_cleanup(self._finish_task_stop(workflow_id, task_id, coro))

            logger.info(f"任务已停止: {task_id} (工作流: {workflow_id})")
            return {"success": True, "message": "任务已停止", "task_id": task_id}

    async def _delete_task_for_main_session(
        self,
        workflow_id: str,
        task_id: str,
    ) -> dict:
        """在 Main 会话级联删除期间停止并移除单个 Task 文件。"""
        async with self._task_control_lock(task_id):
            task = self._load_task(workflow_id, task_id)
            if task is not None and task.status in {
                "running", "retry_waiting", "resume_pending",
            }:
                routed = await self._route_async_task_operation(
                    "stop_task",
                    task,
                    workflow_id=workflow_id,
                    task_id=task_id,
                )
                if routed is not None and not routed.get("success", False):
                    return {
                        "success": False,
                        "message": (
                            "停止关联工作流任务失败: "
                            f"{task_id} ({routed.get('message', 'Executor 请求失败')})"
                        ),
                    }
            self._cancel_retry_timer(task_id)
            runner = self._running_tasks.get(task_id)
            if runner is not None and not runner.done():
                runner.cancel()
                try:
                    await finish_cleanup(self._finish_task_stop(workflow_id, task_id, runner))
                except Exception:
                    logger.exception(
                        "停止关联 Workflow Task 失败: workflow=%s task=%s",
                        workflow_id,
                        task_id,
                    )
                    return {
                        "success": False,
                        "message": f"停止关联工作流任务失败: {task_id}",
                    }
            self._running_tasks.pop(task_id, None)

            try:
                self._get_task_path(workflow_id, task_id).unlink(missing_ok=True)
                self._active_task_index.remove(workflow_id, task_id)
            except OSError:
                logger.exception(
                    "删除关联 Workflow Task 失败: workflow=%s task=%s",
                    workflow_id,
                    task_id,
                )
                return {
                    "success": False,
                    "message": f"删除关联工作流任务失败: {task_id}",
                }

        logger.info(
            "关联 Workflow Task 已删除: workflow=%s task=%s",
            workflow_id,
            task_id,
        )
        return {"success": True, "task_id": task_id}

    async def _run_task_coroutine(self, workflow_id: str, task_id: str,
                                   definition: WorkflowDef, task: WorkflowTask,
                                   from_node_id: str | None):
        """后台运行任务的协程。"""
        result_task: WorkflowTask | None = None
        try:
            if task.main_takeover and task.main_session_id not in self._session_manager.sessions:
                raise RuntimeError(
                    "Main 接管审批不可用：任务所属 Main Session 不在运行期"
                )
            result_task = await self._engine.execute_task(
                definition,
                task,
                from_node_id,
            )
        except asyncio.CancelledError:
            await finish_cleanup(self._persist_cancelled_execution(workflow_id, task))
            raise
        except Exception:
            logger.exception(f"任务 {task_id} (工作流 {workflow_id}) 运行异常")
            task.status = "failed"
            task.completed_at = _now_iso()
            self._save_task(task)
            self._push_task_update(workflow_id, task)
            await self._release_terminal_task_sessions(task)
        else:
            await self._persist_execution_result(workflow_id, result_task)
        finally:
            self._running_tasks.pop(task_id, None)
            if result_task is not None and result_task.status == "retry_waiting":
                self._schedule_retry_for_task(result_task)

    async def _persist_execution_result(
        self,
        workflow_id: str,
        task: WorkflowTask,
    ) -> None:
        """Persist and publish an execution result without changing its meaning."""
        try:
            self._save_task(task)
        except Exception:
            logger.exception(
                "任务执行已结束但终态持久化失败，保留实际执行终态: "
                "workflow=%s task=%s status=%s",
                workflow_id,
                task.task_id,
                task.status,
            )
            try:
                self._push_task_update(workflow_id, task)
            except Exception:
                logger.exception(
                    "任务终态推送失败: workflow=%s task=%s status=%s",
                    workflow_id,
                    task.task_id,
                    task.status,
                )
            return

        from src.agent.checkpoint_turns import acknowledge_workflow_results
        await acknowledge_workflow_results(self._session_manager, task.to_dict())
        try:
            self._push_task_update(workflow_id, task)
        except Exception:
            logger.exception(
                "任务终态推送失败: workflow=%s task=%s status=%s",
                workflow_id,
                task.task_id,
                task.status,
            )
        await self._release_terminal_task_sessions(task)

    async def _release_terminal_task_sessions(self, task: WorkflowTask) -> None:
        if task.status not in {"completed", "failed", "stopped", "cancelled"}:
            return
        release = getattr(
            self._session_manager,
            "release_workflow_task_sessions",
            None,
        )
        if not callable(release):
            return
        try:
            result = await release(task.workflow_id, task.task_id)
        except Exception:
            logger.exception(
                "Workflow Task 终态 Session 释放异常: workflow=%s task=%s",
                task.workflow_id,
                task.task_id,
            )
            return
        if result.get("retained"):
            logger.warning(
                "Workflow Task 终态 Session 未完全释放: workflow=%s task=%s result=%s",
                task.workflow_id,
                task.task_id,
                result,
            )

    def _save_definition(self, wf_def: WorkflowDef):
        """持久化工作流定义（原子写入，防崩溃损坏）。"""
        def_file = self._resolve_wf_dir(wf_def.workflow_id) / "definition.json"
        def_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = def_file.with_suffix(".tmp")
        try:
            tmp_file.write_text(json.dumps(wf_def.to_dict(), ensure_ascii=False, indent=2), encoding='utf-8')
            tmp_file.replace(def_file)
        except (IOError, OSError):
            logger.exception(f"工作流定义持久化失败: {def_file}")
            raise

    def _save_task(self, task: WorkflowTask):
        """持久化任务状态（原子写入，防崩溃损坏）。"""
        task.updated_at = _now_iso()
        task_file = self._get_task_path(task.workflow_id, task.task_id)
        task_data = task.to_dict()
        self._active_task_index.track_before_save(task)
        try:
            write_task_state_file(task_file, task_data)
        except (IOError, OSError):
            logger.exception(f"任务状态持久化失败: {task_file}")
            raise
        finally:
            task.storage_revision = task_data["storage_revision"]
        self._active_task_index.track_after_save(task)

    def _load_task(self, workflow_id: str, task_id: str) -> WorkflowTask | None:
        """从磁盘加载任务。"""
        task_file = self._get_task_path(workflow_id, task_id)
        if not task_file.exists():
            return None
        try:
            task = WorkflowTask.from_dict(
                json.loads(task_file.read_text(encoding="utf-8"))
            )
            if task.workflow_id != workflow_id or task.task_id != task_id:
                logger.error(
                    "任务文件身份与请求路径不一致: expected=%s/%s actual=%s/%s",
                    workflow_id,
                    task_id,
                    task.workflow_id,
                    task.task_id,
                )
                return None
            return task
        except Exception:
            logger.exception(f"加载任务失败: {task_id}")
            return None

    @staticmethod
    def _sanitize_id(value: str) -> str:
        """清理 ID，仅保留字母数字下划线短横线，防止路径穿越。"""
        return re.sub(r"[^a-zA-Z0-9_\-]", "", value)

    def update_task_variables(self, workflow_id: str, task_id: str, parameter_values: dict) -> bool:
        """更新任务的全局变量参数值（公开 API，替代外部直接调用 _load_task/_save_task）。

        Returns:
            True if updated successfully, False if task not found.
        """
        if not self.is_workflow_owner_enabled(workflow_id):
            return False
        task = self._load_task(workflow_id, task_id)
        if task is None:
            return False
        if task.status in {"pending", "pre_running"} and task.snapshot_definition:
            candidate_definition = deepcopy(task.snapshot_definition)
            try:
                self._refresh_snapshot_agent_guards(
                    candidate_definition,
                    parameter_values,
                )
            except Exception:
                logger.exception(
                    "更新 Task Agent 运行身份失败: task=%s",
                    task_id,
                )
                return False
            task.snapshot_definition = candidate_definition
        task.parameter_values = parameter_values
        self._save_task(task)
        return True

    def set_workflow_variable(self, workflow_id: str, task_id: str,
                               key: str, value: str, session_id: str = "") -> dict:
        """修改任务的全局变量值，并推送 WebSocket 事件到前端。"""
        if not self.is_workflow_owner_enabled(workflow_id):
            return self._workflow_read_only_result(workflow_id)
        task = self._load_task(workflow_id, task_id)
        if not task:
            return {"success": False, "message": f"任务 {task_id} 不存在"}

        # 检查变量是否存在
        snapshot_vars = task.snapshot_variables or []
        var_defs = [WorkflowVariable.from_dict(v) for v in snapshot_vars]
        known_keys = {v.key for v in var_defs}
        if key not in known_keys:
            return {"success": False, "message": f"未知变量: {key}，可用变量: {', '.join(sorted(known_keys))}"}

        # 更新参数值；pre-running 阶段同时重新冻结动态 Agent/model 输入，
        # inline script 的创建时哈希保持不变。
        candidate_values = dict(task.parameter_values)
        candidate_values[key] = value
        if task.status in {"pending", "pre_running"} and task.snapshot_definition:
            candidate_definition = deepcopy(task.snapshot_definition)
            try:
                self._refresh_snapshot_agent_guards(
                    candidate_definition,
                    candidate_values,
                )
            except Exception as exc:
                logger.exception(
                    "更新 Task Agent 运行身份失败: task=%s",
                    task_id,
                )
                return {"success": False, "message": str(exc)}
            task.snapshot_definition = candidate_definition
        task.parameter_values = candidate_values
        self._save_task(task)

        # 推送 WebSocket 事件
        try:
            from src.web.event_bus import event_bus
            asyncio.create_task(event_bus.emit_chat({
                "type": "wf_variable_update",
                "workflow_id": workflow_id,
                "task_id": task_id,
                "key": key,
                "value": value,
                "session_id": session_id,
            }))
        except Exception:
            logger.exception("推送 wf_variable_update 事件失败")

        return {"success": True, "key": key, "value": value,
                "message": f"变量 {key} 已更新为 \"{value}\""}

    async def start_pre_running_task(self, workflow_id: str, task_id: str) -> dict:
        """从预启动状态正式启动任务执行。"""
        if not self.is_workflow_owner_enabled(workflow_id):
            return self._workflow_read_only_result(workflow_id)
        task = self._load_task(workflow_id, task_id)
        if task is None:
            return {"success": False, "message": f"任务 {task_id} 不存在"}
        self._assign_controller(task)
        ownership_error = self._task_ownership_error(task)
        if ownership_error is not None:
            return ownership_error
        if task.status != "pre_running":
            return {"success": False, "message": f"任务状态为 {task.status}，不是预启动状态"}
        if task.main_takeover and task.main_session_id not in self._session_manager.sessions:
            return {
                "success": False,
                "error": "main_takeover_unavailable",
                "message": "Main 接管审批不可用：任务所属 Main Session 不在运行期",
            }
        admission_error = self._new_task_admission_result()
        if admission_error is not None:
            return admission_error
        if task_id in self._running_tasks and not self._running_tasks[task_id].done():
            return {"success": False, "message": "任务已在运行中"}

        # 使用快照定义
        if task.snapshot_definition:
            definition = WorkflowDef.from_dict(task.snapshot_definition)
        else:
            wf_data = self.get_workflow(workflow_id)
            if not wf_data:
                return {"success": False, "message": f"工作流 {workflow_id} 不存在"}
            definition = WorkflowDef.from_dict(wf_data["definition"])

        # 确保并行/汇聚网关配对正确
        pairing_errors = definition.auto_pair_gateways()
        if pairing_errors:
            logger.warning(f"网关配对警告 (task={task_id}): {pairing_errors}")

        task.status = "running"
        task.started_at = _now_iso()
        self._save_task(task)
        self._push_task_update(workflow_id, task)

        # 使用已有的 main session
        pre_created_session_id = task.main_session_id

        coro = asyncio.create_task(
            self._run_task_with_session(workflow_id, task_id, definition, task,
                                         pre_created_session_id)
        )
        self._running_tasks[task_id] = coro

        logger.info(f"预启动任务已正式启动: {task_id} (main={pre_created_session_id})")
        return {"success": True, "message": "任务已启动", "task_id": task_id}

    async def _run_task_with_session(self, workflow_id: str, task_id: str,
                                      definition: WorkflowDef, task: WorkflowTask,
                                      pre_created_session_id: str):
        """后台运行任务（使用预创建的 main session）。"""
        result_task: WorkflowTask | None = None
        try:
            result_task = await self._engine.execute_task(
                definition, task, pre_created_session_id=pre_created_session_id,
            )
        except asyncio.CancelledError:
            await finish_cleanup(self._persist_cancelled_execution(workflow_id, task))
            raise
        except Exception:
            logger.exception(f"任务 {task_id} 运行异常")
            task.status = "failed"; task.completed_at = _now_iso(); self._save_task(task)
            self._push_task_update(workflow_id, task)
            await self._release_terminal_task_sessions(task)
        else:
            await self._persist_execution_result(workflow_id, result_task)
        finally:
            self._running_tasks.pop(task_id, None)
            if result_task is not None and result_task.status == "retry_waiting":
                self._schedule_retry_for_task(result_task)

    async def approve_node_async(
        self,
        workflow_id: str,
        task_id: str,
        node_id: str,
        approved: bool,
        feedback: str = "",
        expected_attempt_count: int | None = None,
    ) -> dict:
        task = self._load_task(workflow_id, task_id)
        if task is not None and self._should_delegate_task(task):
            async with self._task_control_lock(task_id):
                current = self._load_task(workflow_id, task_id)
                if current is None:
                    return {
                        "success": False,
                        "error": "task_not_found",
                        "message": f"任务 {task_id} 不存在",
                    }
                routed = await self._route_async_task_operation(
                    "approve_node",
                    current,
                    workflow_id=workflow_id,
                    task_id=task_id,
                    node_id=node_id,
                    approved=approved,
                    feedback=feedback,
                    expected_attempt_count=expected_attempt_count,
                )
                assert routed is not None
                return routed
        return self.approve_node(
            workflow_id,
            task_id,
            node_id,
            approved,
            feedback,
            expected_attempt_count,
        )

    def approve_node(self, workflow_id: str, task_id: str,
                      node_id: str, approved: bool, feedback: str = "",
                      expected_attempt_count: int | None = None) -> dict:
        """审批节点完成结果。由 approve_node 工具调用。"""
        if not self.is_workflow_owner_enabled(workflow_id):
            return self._workflow_read_only_result(workflow_id)
        task = self._load_task(workflow_id, task_id)
        if task is not None:
            routed = self._route_sync_task_operation(
                "approve_node",
                task,
                workflow_id=workflow_id,
                task_id=task_id,
                node_id=node_id,
                approved=approved,
                feedback=feedback,
                expected_attempt_count=expected_attempt_count,
            )
            if routed is not None:
                return routed
        if task is not None:
            ownership_error = self._task_ownership_error(task)
            if ownership_error is not None:
                return ownership_error
        if expected_attempt_count is not None:
            if task is None:
                return {
                    "success": False,
                    "error": "task_not_found",
                    "message": f"任务 {task_id} 不存在",
                    "workflow_id": workflow_id,
                    "task_id": task_id,
                    "node_id": node_id,
                }
            state = task.node_states.get(node_id)
            if state is None:
                return {
                    "success": False,
                    "error": "node_not_found",
                    "message": f"任务中不存在节点 {node_id}",
                    "workflow_id": workflow_id,
                    "task_id": task_id,
                    "node_id": node_id,
                }
            if state.attempt_count != expected_attempt_count:
                return {
                    "success": False,
                    "error": "node_control_stale",
                    "message": (
                        f"节点 attempt_count 已变为 {state.attempt_count}，"
                        f"请求值为 {expected_attempt_count}"
                    ),
                    "workflow_id": workflow_id,
                    "task_id": task_id,
                    "node_id": node_id,
                    "attempt_count": state.attempt_count,
                }
        engine = self._engine
        result = engine.resolve_approval(
            workflow_id=workflow_id, task_id=task_id,
            node_id=node_id, approved=approved, feedback=feedback,
        )
        return {
            **result,
            "workflow_id": workflow_id,
            "task_id": task_id,
            "node_id": node_id,
        }
