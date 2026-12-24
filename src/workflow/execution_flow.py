"""节点序列、并行网关与条件分支调度。"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timedelta
import logging
import re
from dataclasses import replace
from pathlib import Path
from threading import Lock
from typing import Callable

from .condition_parser import evaluate_condition
from .definition import (
    NodeExecutionState,
    WorkflowDef,
    WorkflowTask,
    _now_iso,
    resolve_placeholders,
)
from .failure_policy import (
    AUTO_RETRY_TRIGGER,
    apply_failure_skip,
    can_auto_retry,
    normalize_node_status,
    prepare_node_retry,
    record_attempt,
    should_auto_skip,
)

logger = logging.getLogger(f"{__package__}.engine")


def _retry_deadline(interval_seconds: int) -> str:
    now = datetime.fromisoformat(_now_iso())
    return (now + timedelta(seconds=max(0, interval_seconds))).isoformat()


from .rejection_feedback import (
    _with_rejection_feedback,
    _update_rejection_retry_audit,
    _retract_rejected_node_outputs,
)


class WorkflowFlowMixin:
    """为 WorkflowEngine 提供非循环控制流调度。"""

    @staticmethod
    def _find_plan_step_index(
        execution_plan: list[dict], node_id: str, start_index: int,
    ) -> int | None:
        """定位节点或网关在执行计划中的位置。"""
        for index in range(start_index, len(execution_plan)):
            step = execution_plan[index]
            if step.get("node_id") == node_id:
                return index
            if step.get("gateway_id") == node_id:
                return index
        return None

    async def _execute_plan_segment(
        self,
        *,
        definition: WorkflowDef,
        task: WorkflowTask,
        execution_plan: list[dict],
        disabled_ids: set[str],
        shared_ws: Path | None,
        parent_id: str,
        on_node_started: Callable,
        needs_approval: bool,
        start_index: int = 0,
        stop_before_node_id: str | None = None,
    ) -> str:
        """执行结构化计划片段，保留嵌套网关的调度语义。"""
        plan_index = start_index
        while plan_index < len(execution_plan):
            step = execution_plan[plan_index]
            step_type = step.get("type")

            if step_type == "parallel_gateway":
                plan_index += 1
                branches: list[dict] = []
                converge_step: dict | None = None
                while plan_index < len(execution_plan):
                    nested_step = execution_plan[plan_index]
                    if nested_step.get("type") == "branch":
                        branches.append(nested_step)
                        plan_index += 1
                    elif nested_step.get("type") == "converge_gateway":
                        converge_step = nested_step
                        plan_index += 1
                        break
                    else:
                        break

                logger.debug(
                    "[ENGINE] 并行网关开始: gateway=%s, 分支数=%d, task=%s",
                    step.get("gateway_id", ""), len(branches), task.task_id,
                )
                outcome = await self._execute_parallel_branches(
                    definition=definition,
                    task=task,
                    branches=branches,
                    converge_step=converge_step or {},
                    disabled_ids=disabled_ids,
                    shared_ws=shared_ws,
                    parent_id=parent_id,
                    on_node_started=on_node_started,
                    needs_approval=needs_approval,
                )
                if outcome in {"failed", "retry_waiting"}:
                    return outcome
                continue

            if step_type == "converge_gateway":
                plan_index += 1
                continue

            if step_type == "condition_gateway":
                if step.get("loop"):
                    outcome = await self._execute_loop(
                        definition=definition,
                        task=task,
                        step=step,
                        disabled_ids=disabled_ids,
                        shared_ws=shared_ws,
                        parent_id=parent_id,
                        on_node_started=on_node_started,
                        needs_approval=needs_approval,
                    )
                    if outcome in {"failed", "retry_waiting"}:
                        return outcome
                    plan_index += 1
                    continue

                outcome = await self._evaluate_condition_gateway(
                    definition=definition,
                    task=task,
                    step=step,
                    disabled_ids=disabled_ids,
                    shared_ws=shared_ws,
                    parent_id=parent_id,
                    on_node_started=on_node_started,
                    needs_approval=needs_approval,
                )
                if outcome in {"failed", "retry_waiting"}:
                    return outcome

                convergence = str(step.get("convergence_node_id") or "")
                if not convergence:
                    plan_index += 1
                    continue
                if convergence == "__end__" or convergence == stop_before_node_id:
                    return "completed"
                convergence_index = self._find_plan_step_index(
                    execution_plan, convergence, plan_index + 1,
                )
                if convergence_index is None:
                    logger.error(
                        "条件网关公共汇合点不在当前执行计划: "
                        "gateway=%s convergence=%s",
                        step.get("gateway_id", ""), convergence,
                    )
                    return "failed"
                plan_index = convergence_index
                continue

            if step_type == "loop_gateway":
                outcome = await self._execute_loop_gateway(
                    definition=definition,
                    task=task,
                    step=step,
                    disabled_ids=disabled_ids,
                    shared_ws=shared_ws,
                    parent_id=parent_id,
                    on_node_started=on_node_started,
                    needs_approval=needs_approval,
                )
                if outcome in {"failed", "retry_waiting"}:
                    return outcome
                plan_index += 1
                continue

            if step_type == "node":
                node_id = str(step.get("node_id") or "")
                if definition.get_node(node_id) is None or node_id in disabled_ids:
                    plan_index += 1
                    continue
                outcome = await self._execute_node_sequence(
                    definition=definition,
                    task=task,
                    node_ids=[node_id],
                    disabled_ids=disabled_ids,
                    shared_ws=shared_ws,
                    parent_id=parent_id,
                    on_node_started=on_node_started,
                    needs_approval=needs_approval,
                    previous_node_id=(
                        str(execution_plan[plan_index - 1].get("node_id") or "")
                        if plan_index > 0 and execution_plan[plan_index - 1].get("type") == "node"
                        else ""
                    ),
                )
                if outcome in {"failed", "retry_waiting"}:
                    return outcome

            plan_index += 1

        return "completed"

    async def _apply_failed_node_policy(
        self,
        *,
        definition: WorkflowDef,
        task: WorkflowTask,
        node_def,
        state: NodeExecutionState,
    ) -> tuple[str, NodeExecutionState]:
        if can_auto_retry(node_def, state):
            state = prepare_node_retry(
                state,
                trigger=AUTO_RETRY_TRIGGER,
                next_retry_at=_retry_deadline(
                    node_def.auto_retry_interval_seconds
                ),
            )
            outcome = "retry_waiting"
        elif should_auto_skip(node_def, state):
            failure_error = state.error
            state = apply_failure_skip(state, completed_at=_now_iso())
            outcome = "skipped"
            logger.info(
                "节点 %s 自动重试耗尽后跳过 (error=%s)",
                node_def.id,
                failure_error[:100],
            )
        else:
            outcome = "failed"
        async with self._node_state_lock:
            task.node_states[node_def.id] = state
        await self._save_task_state(definition.workflow_id, task)
        self._push_wf_task_update(definition.workflow_id, task)
        return outcome, state

    async def _execute_node_sequence(
        self, definition: WorkflowDef, task: WorkflowTask,
        node_ids: list[str], disabled_ids: set[str],
        shared_ws: Path | None, parent_id: str,
        on_node_started: Callable, needs_approval: bool,
        previous_node_id: str = "",
    ) -> str:
        """执行一串串行节点序列。返回 "completed" | "failed"。

        与旧 execute_task 中的 while 循环逻辑相同，包括审批驳回回滚。
        """
        MAX_REJECTION_COUNT = 3
        ids = list(node_ids)
        i = 0
        while i < len(ids):
            node_id = ids[i]
            node_def = definition.get_node(node_id)
            if node_def is None: i += 1; continue

            if node_id in disabled_ids:
                ns = task.node_states.get(node_id, NodeExecutionState(node_id=node_id))
                ns.status = "skipped"; ns.completed_at = _now_iso()
                async with self._node_state_lock:
                    task.node_states[node_id] = ns
                await self._save_task_state(definition.workflow_id, task)
                self._push_wf_task_update(definition.workflow_id, task)
                i += 1; continue

            # 恢复总是从根执行计划进入；规范终态快速跳过，未被明确激活的
            # 失败/等待节点则保持阻塞，避免恢复时意外重放副作用。
            existing_state = task.node_states.get(node_id)
            existing_status = (
                normalize_node_status(existing_state.status)
                if existing_state else ""
            )
            if existing_state and existing_status in ("skipped", "completed"):
                existing_state.status = existing_status
                logger.debug(
                    "[ENGINE] 节点状态 %s，跳过: node=%s, task=%s",
                    existing_state.status, node_id, task.task_id,
                )
                i += 1; continue
            if existing_state and existing_state.status in {"failed", "rejected"}:
                return "failed"
            if existing_state and existing_state.status == "retry_waiting":
                return "retry_waiting"
            if existing_state and existing_state.status == "running":
                logger.error(
                    "恢复时发现未收尾的 running 节点: node=%s, task=%s",
                    node_id, task.task_id,
                )
                return "failed"

            task.current_node_id = node_id
            node_state = task.node_states.get(node_id, NodeExecutionState(node_id=node_id))
            node_state.status = "running"
            logger.debug(
                "[ENGINE] 节点开始: node=%s, task=%s",
                node_id, task.task_id,
            )
            async with self._node_state_lock:
                task.node_states[node_id] = node_state
            # 不在 begin_node_attempt 之前持久化半成品 running 状态。
            # _execute_node 会先冻结输入、递增 Attempt，再在插件执行前统一 checkpoint；
            # 否则此处与该 checkpoint 之间进程退出，会留下 attempt_count=0 且
            # input_snapshot 为空的 running 节点，后续重试将错误复用空输入。

            # 同一下游节点的一次执行只能接受一次 reject_upstream。
            # 回调为同步接口，可能被多个工具调用并发触发，因此用线程锁
            # 将“校验、记账、改状态”收敛为一次原子接受。
            reject_accept_lock = Lock()
            reject_accepted = False
            rejected_upstream_id = ""
            rejection_reason = ""

            # 定义 reject_upstream 回调
            def _on_reject_upstream(downstream_session_id: str, reason: str, target_node_id: str = "") -> dict:
                nonlocal reject_accepted, rejected_upstream_id, rejection_reason
                """处理下游节点拒绝上游产出的回调。"""
                with reject_accept_lock:
                    if reject_accepted:
                        message = (
                            "reject_upstream conflict: 当前下游节点的本次执行"
                            f"已接受对上游节点 {rejected_upstream_id} 的打回请求"
                        )
                        logger.warning(message)
                        return {
                            "success": False,
                            "conflict": True,
                            "error_code": "reject_upstream_conflict",
                            "message": message,
                        }

                    # 目标只来自当前执行序列，不从 edges 或其他分支猜测。
                    upstream_id = ids[i - 1] if i > 0 else previous_node_id
                    if not upstream_id:
                        return {"success": False, "message": "reject_upstream: 当前分支没有紧邻的前一个节点"}
                    if target_node_id and target_node_id != upstream_id:
                        return {"success": False, "message": f"reject_upstream: 只能打回紧邻的前一个节点 {upstream_id}"}

                    upstream_state = task.node_states.get(upstream_id)
                    if not upstream_state or normalize_node_status(upstream_state.status) != "completed":
                        message = f"reject_upstream: 前一个节点 {upstream_id} 没有已完成的产出"
                        logger.warning(message)
                        return {"success": False, "message": message}

                    upstream_node = definition.get_node(upstream_id)
                    if upstream_node is None:
                        message = f"reject_upstream: 上游节点 {upstream_id} 不在工作流定义中"
                        logger.warning(message)
                        return {"success": False, "message": message}

                    # 从这里开始才视为“已接受”；后续调用只返回 conflict。
                    upstream_state.reject_upstream_count += 1
                    reject_accepted = True
                    rejected_upstream_id = upstream_id
                    rejection_reason = reason
                    error_codes = sorted(set(re.findall(r"\[([a-z][a-z0-9_]*)\]", reason)))
                    prior_iteration_rejections = sum(
                        len(item.get("rejection_history") or [])
                        for item in upstream_state.iteration_history
                        if isinstance(item, dict)
                    )
                    rejection_sequence = (
                        prior_iteration_rejections
                        + len(upstream_state.rejection_history)
                        + 1
                    )
                    upstream_state.rejection_history.append({
                        "rejection_id": (
                            f"{task.task_id}:{node_id}:{upstream_id}:"
                            f"{rejection_sequence}"
                        ),
                        "occurred_at": _now_iso(),
                        "validator_node_id": node_id,
                        "target_node_id": upstream_id,
                        "retry_index": upstream_state.automatic_retry_count + 1,
                        "max_retries": max(0, upstream_node.auto_retry_count),
                        "error_codes": error_codes or ["unclassified"],
                        "reason": reason,
                        "resolution": "retrying",
                        "resolved_at": None,
                        "retry_session_id": "",
                        "retry_call_ids": [],
                    })
                    from .retry_context import capture_rejected_output
                    upstream_state.output_retry_context = capture_rejected_output(
                        upstream_node, upstream_state, shared_ws, reason,
                    )
                    # Validator 的后续 checkpoint 不能继续公布已拒绝的 completed 结果。
                    upstream_state.status = "running"
                    upstream_state.completed_at = None
                    task.node_states[upstream_id] = upstream_state
                    task.node_states[node_id] = node_state

                    logger.info(
                        "reject_upstream: 已接受对前一个节点 %s 的校验反馈",
                        upstream_id,
                    )
                    return {
                        "success": True,
                        "message": (
                            f"已接受对前一个节点 {upstream_id} 的校验反馈"
                        ),
                        "upstream_id": upstream_id,
                        "attempt": upstream_state.attempt_count,
                    }

            async def _on_node_checkpoint(
                checkpoint_state: NodeExecutionState,
            ) -> None:
                async with self._node_state_lock:
                    task.node_states[node_id] = checkpoint_state
                await self._save_task_state(definition.workflow_id, task)
                self._push_wf_task_update(definition.workflow_id, task)

            attempt_call_ids = {
                str(item.get("call_id", ""))
                for item in node_state.token_usage_calls
            }
            effective_node_def = _with_rejection_feedback(
                node_def,
                node_state,
            )
            exec_state = await self._execute_node(
                definition, effective_node_def, node_state, shared_ws,
                parent_id=parent_id, on_node_started=on_node_started,
                parameter_values=task.parameter_values,
                node_states=task.node_states,
                workflow_id=definition.workflow_id,
                task_id=task.task_id,
                task_name=task.name,
                execution_order=ids, node_index=i,
                needs_approval=needs_approval,
                on_reject_upstream=_on_reject_upstream,
                on_node_checkpoint=_on_node_checkpoint,
                execution_target=task.execution_target,
            )
            async with self._node_state_lock:
                task.node_states[node_id] = exec_state
            node_state = exec_state
            _update_rejection_retry_audit(
                exec_state,
                previous_call_ids=attempt_call_ids,
                will_retry=(
                    exec_state.status == "failed"
                    and can_auto_retry(node_def, exec_state)
                ),
            )
            logger.debug(
                "[ENGINE] 节点完成: node=%s, status=%s, session_id=%s, task=%s",
                node_id, exec_state.status,
                getattr(exec_state, "session_id", ""),
                task.task_id,
            )

            if reject_accepted:
                upstream_id = rejected_upstream_id
                upstream_state = task.node_states[upstream_id]
                upstream_node_def = definition.get_node(upstream_id)
                _retract_rejected_node_outputs(task.parameter_values, upstream_state, shared_ws)
                upstream_state.outputs = {}
                upstream_state.stdout = ""
                upstream_state.stderr = ""

                # Validator 完成本次检查，等待前一个节点的新产出。
                validator_attempt = record_attempt(
                    replace(node_state, status="completed", error=""),
                    status="completed", completed_at=node_state.completed_at or _now_iso(),
                )
                node_state = replace(
                    deepcopy(validator_attempt), status="pending", rejection_reason="",
                    completed_at=None, session_id="", checkpoint_turn_id=None,
                    error="", summary="", outputs={}, stdout="", stderr="",
                )
                task.node_states[node_id] = node_state
                repairs = upstream_state.output_repair_history
                if repairs and repairs[-1].get("resolution") == "awaiting_validation":
                    repairs[-1].update(resolution="failed", completed_at=_now_iso())
                from .nodes.agent import AgentNode
                repair_session = (
                    AgentNode._resolve_session(self._session_manager, upstream_state.session_id)
                    if upstream_node_def.node_type == "agent" and upstream_state.session_id else None
                )
                prior_calls = {
                    str(item.get("call_id", "")) for item in upstream_state.token_usage_calls
                }
                if (repair_session is not None
                        and upstream_state.output_repair_count < upstream_node_def.output_repair_max_count):
                    upstream_state.output_repair_count += 1
                    repairs.append({
                        "attempt_number": upstream_state.attempt_count,
                        "repair_index": upstream_state.output_repair_count,
                        "validator_node_id": node_id,
                        "reason": rejection_reason,
                        "session_id": upstream_state.session_id,
                        "resolution": "repairing",
                        "started_at": _now_iso(),
                    })

                    async def repair_checkpoint(state):
                        async with self._node_state_lock:
                            task.node_states[upstream_id] = state
                        await self._save_task_state(definition.workflow_id, task)
                        self._push_wf_task_update(definition.workflow_id, task)

                    upstream_state = await self._execute_node(
                        definition, upstream_node_def, upstream_state, shared_ws,
                        parent_id=parent_id, on_node_started=on_node_started,
                        parameter_values=task.parameter_values, node_states=task.node_states,
                        workflow_id=definition.workflow_id, task_id=task.task_id, task_name=task.name,
                        execution_order=ids, node_index=max(0, i - 1), needs_approval=needs_approval,
                        on_node_checkpoint=repair_checkpoint, output_repair_feedback=rejection_reason,
                        execution_target=task.execution_target,
                    )
                    upstream_state.output_repair_history[-1].update(
                        resolution=("awaiting_validation" if upstream_state.status == "completed" else "failed"),
                        checkpoint_turn_id=upstream_state.checkpoint_turn_id,
                        completed_at=_now_iso(),
                    )
                else:
                    upstream_state.status = "failed"
                    upstream_state.error = f"输出校验失败（来自节点 {node_id}）: {rejection_reason}"
                    upstream_state.completed_at = _now_iso()
                    upstream_state = record_attempt(upstream_state, status="failed")
                task.node_states[upstream_id] = upstream_state
                _update_rejection_retry_audit(
                    upstream_state, previous_call_ids=prior_calls,
                    will_retry=(upstream_state.status == "completed" or can_auto_retry(upstream_node_def, upstream_state)),
                )
                if upstream_state.status == "failed":
                    outcome, upstream_state = await self._apply_failed_node_policy(
                        definition=definition, task=task, node_def=upstream_node_def, state=upstream_state,
                    )
                    if outcome in {"retry_waiting", "failed"}:
                        return outcome
                    node_state.status = "skipped"
                    node_state.is_skipped = True
                    node_state.completed_at = _now_iso()
                    task.node_states[node_id] = node_state
                    i += 1
                await self._save_task_state(definition.workflow_id, task)
                self._push_wf_task_update(definition.workflow_id, task)
                continue

            # 只有下游接受新产出后，修正轮才算通过校验。
            if normalize_node_status(exec_state.status) == "completed":
                previous_id = ids[i - 1] if i > 0 else previous_node_id
                previous = task.node_states.get(previous_id)
                if previous and previous.output_repair_history:
                    repair = previous.output_repair_history[-1]
                    if (repair.get("resolution") == "awaiting_validation"
                            and repair.get("validator_node_id") == node_id):
                        repair.update(resolution="passed", completed_at=_now_iso())
                        _update_rejection_retry_audit(previous, previous_call_ids={
                            str(item.get("call_id", "")) for item in previous.token_usage_calls
                        }, will_retry=False)

            if exec_state.status == "rejected":
                feedback = exec_state.error
                limit_reached = False
                if node_def.node_type == "approval":
                    node_state.rejection_count += 1
                    limit_reached = node_state.rejection_count >= MAX_REJECTION_COUNT
                    upstream_id = ids[i - 1] if i > 0 else previous_node_id
                    upstream_node_def = definition.get_node(upstream_id) if upstream_id else None
                    upstream_state = task.node_states.get(upstream_id) if upstream_id else None
                    from .nodes.agent import AgentNode
                    repair_session = (
                        AgentNode._resolve_session(self._session_manager, upstream_state.session_id)
                        if (
                            not limit_reached
                            and upstream_node_def is not None
                            and upstream_node_def.node_type == "agent"
                            and upstream_state is not None
                            and upstream_state.session_id
                            and normalize_node_status(upstream_state.status) == "completed"
                        )
                        else None
                    )
                    if repair_session is not None:
                        # 与 Validator 打回相同：上游在原会话按审批意见修正，完成后重新审批。
                        repair_reason = (
                            f"审批驳回（第 {node_state.rejection_count}/{MAX_REJECTION_COUNT} 次）: {feedback}"
                        )
                        _retract_rejected_node_outputs(task.parameter_values, upstream_state, shared_ws)
                        upstream_state.outputs = {}
                        upstream_state.stdout = ""
                        upstream_state.stderr = ""
                        repairs = upstream_state.output_repair_history
                        if repairs and repairs[-1].get("resolution") == "awaiting_validation":
                            repairs[-1].update(resolution="failed", completed_at=_now_iso())
                        # 修正次数也是原会话修正轮次的身份，审批驳回同样累加。
                        upstream_state.output_repair_count += 1
                        repairs.append({
                            "attempt_number": upstream_state.attempt_count,
                            "repair_index": upstream_state.output_repair_count,
                            "validator_node_id": node_id,
                            "reason": repair_reason,
                            "session_id": upstream_state.session_id,
                            "resolution": "repairing",
                            "started_at": _now_iso(),
                        })
                        node_state.status = "pending"
                        node_state.rejection_reason = feedback
                        node_state.completed_at = None
                        task.node_states[node_id] = node_state

                        async def approval_repair_checkpoint(state):
                            async with self._node_state_lock:
                                task.node_states[upstream_id] = state
                            await self._save_task_state(definition.workflow_id, task)
                            self._push_wf_task_update(definition.workflow_id, task)

                        upstream_state = await self._execute_node(
                            definition, upstream_node_def, upstream_state, shared_ws,
                            parent_id=parent_id, on_node_started=on_node_started,
                            parameter_values=task.parameter_values, node_states=task.node_states,
                            workflow_id=definition.workflow_id, task_id=task.task_id, task_name=task.name,
                            execution_order=ids, node_index=max(0, i - 1), needs_approval=needs_approval,
                            on_node_checkpoint=approval_repair_checkpoint,
                            output_repair_feedback=repair_reason,
                            execution_target=task.execution_target,
                        )
                        upstream_state.output_repair_history[-1].update(
                            resolution=("awaiting_validation" if upstream_state.status == "completed" else "failed"),
                            checkpoint_turn_id=upstream_state.checkpoint_turn_id,
                            completed_at=_now_iso(),
                        )
                        task.node_states[upstream_id] = upstream_state
                        if upstream_state.status == "failed":
                            outcome, upstream_state = await self._apply_failed_node_policy(
                                definition=definition, task=task, node_def=upstream_node_def, state=upstream_state,
                            )
                            if outcome in {"retry_waiting", "failed"}:
                                return outcome
                            node_state.status = "skipped"
                            node_state.is_skipped = True
                            node_state.completed_at = _now_iso()
                            task.node_states[node_id] = node_state
                            i += 1
                        await self._save_task_state(definition.workflow_id, task)
                        self._push_wf_task_update(definition.workflow_id, task)
                        logger.info("审批驳回，上游节点 %s 已在原会话修正", upstream_id)
                        continue
                    if not limit_reached:
                        logger.warning("审批驳回但上游无法在原会话修正: %s", upstream_id or "(无)")
                exec_state.status = "failed"
                exec_state.error = (
                    f"审批驳回已达到上限: {feedback}" if limit_reached else f"审批驳回: {feedback}"
                ).rstrip()
                task.node_states[node_id] = exec_state
                await self._save_task_state(definition.workflow_id, task)
                self._push_wf_task_update(definition.workflow_id, task)
                return "failed"

            if exec_state.status == "failed":
                outcome, exec_state = await self._apply_failed_node_policy(
                    definition=definition,
                    task=task,
                    node_def=node_def,
                    state=exec_state,
                )
                if outcome == "retry_waiting":
                    return "retry_waiting"
                if outcome == "skipped":
                    i += 1
                    continue
                return "failed"
            await self._save_task_state(definition.workflow_id, task)
            self._push_wf_task_update(definition.workflow_id, task)
            i += 1
        return "completed"

    # ============================================================
    # 并行分支调度
    # ============================================================

    async def _execute_parallel_branches(
        self, definition: WorkflowDef, task: WorkflowTask,
        branches: list[dict], converge_step: dict,
        disabled_ids: set[str],
        shared_ws: Path | None, parent_id: str,
        on_node_started: Callable, needs_approval: bool,
    ) -> str:
        """并行执行所有分支。

        为每个分支创建独立 asyncio.Task，等待全部完成。
        任一分支失败即返回 True，但不主动停止其他分支。

        Returns:
            "completed" | "retry_waiting" | "failed"
        """
        async def _run_branch(branch_nodes: list[str]) -> str:
            logger.debug(
                "[ENGINE] 分支开始: nodes=%s, task=%s",
                branch_nodes, task.task_id,
            )
            return await self._execute_node_sequence(
                definition=definition, task=task,
                node_ids=branch_nodes, disabled_ids=disabled_ids,
                shared_ws=shared_ws, parent_id=parent_id,
                on_node_started=on_node_started,
                needs_approval=needs_approval,
            )

        branch_tasks = [asyncio.create_task(_run_branch(b.get("nodes", []))) for b in branches]
        logger.debug(
            "[ENGINE] 并行分支已创建: task=%s, 分支数=%d",
            task.task_id, len(branch_tasks),
        )
        outcomes: list[str] = []

        try:
            for coro in asyncio.as_completed(branch_tasks):
                try:
                    result = await coro
                    outcomes.append(result)
                    logger.debug(
                        "[ENGINE] 分支完成: task=%s, result=%s, 已完成/总数=%d/%d",
                        task.task_id, result,
                        len([bt for bt in branch_tasks if bt.done()]),
                        len(branch_tasks),
                    )
                except asyncio.CancelledError:
                    if asyncio.current_task().cancelling():
                        raise
                    outcomes.append("failed")
                except Exception:
                    logger.exception("[ENGINE] 分支执行异常: task=%s", task.task_id)
                    outcomes.append("failed")
        except asyncio.CancelledError:
            from src.core.process_groups import finish_cleanup
            for branch_task in branch_tasks:
                if not branch_task.done():
                    branch_task.cancel()
            await finish_cleanup(asyncio.gather(*branch_tasks, return_exceptions=True))
            raise

        # 不因一条分支失败而取消其他分支。这样已在运行的副作用会自然收尾，
        # 成功分支形成持久 checkpoint，恢复时不会被重复执行。
        if "retry_waiting" in outcomes:
            return "retry_waiting"
        if "failed" in outcomes:
            logger.warning(f"[ENGINE] 并行分支有失败 (task={task.task_id})")
            return "failed"

        # 合并所有分支的最终节点摘要
        logger.debug(
            "[ENGINE] 并行分支全部完成，开始汇聚合并: task=%s, 分支数=%d",
            task.task_id, len(branches),
        )
        await self._merge_branch_summaries(definition, task, branches, converge_step)
        logger.debug(
            "[ENGINE] 汇聚合并完成: task=%s, converge_gateway=%s",
            task.task_id, converge_step.get("gateway_id", ""),
        )
        return "completed"

    async def _merge_branch_summaries(
        self, definition: WorkflowDef, task: WorkflowTask,
        branches: list[dict], converge_step: dict,
    ):
        """合并所有分支最终节点的摘要，写入汇聚网关的虚拟状态。

        字符串拼接格式，下游节点通过 _get_upstream_summary 读取。
        """
        cid = converge_step.get("gateway_id", "")
        if not cid:
            return
        parts: list[str] = []
        for bi, branch in enumerate(branches):
            b_nodes = branch.get("nodes", [])
            if not b_nodes:
                continue
            last_id = b_nodes[-1]
            last_state = task.node_states.get(last_id)
            if last_state and last_state.summary:
                parts.append(f"并行分支{bi + 1} (节点 {last_id}):\n{last_state.summary}")
        if not parts:
            return
        merged = "\n\n".join(parts)
        if cid not in task.node_states:
            task.node_states[cid] = NodeExecutionState(node_id=cid)
        task.node_states[cid].summary = merged
        task.node_states[cid].status = "completed"
        await self._save_task_state(definition.workflow_id, task)
        logger.info(f"并行分支摘要已合并 (converge={cid}, branches={len(parts)})")

    # ============================================================
    # 条件网关 & 循环调度
    # ============================================================

    async def _evaluate_condition_gateway(
        self, definition: WorkflowDef, task: WorkflowTask,
        step: dict, disabled_ids: set[str],
        shared_ws: Path | None, parent_id: str,
        on_node_started: Callable, needs_approval: bool,
    ) -> str:
        """冻结分支选择并执行完整分支，支持从分支内失败点恢复。"""

        branches = step.get("branches", [])
        if not branches:
            logger.error("条件网关无分支定义")
            return "failed"

        gateway_id = step.get("gateway_id", "")
        convergence = step.get("convergence_node_id", "")
        condition_states = task.control_flow_state.setdefault("conditions", {})
        gateway_state = condition_states.get(gateway_id, {})
        selected_target = gateway_state.get("selected_target", "")

        if not selected_target:
            variable_pool = dict(task.parameter_values or {})
            for ns in task.node_states.values():
                if ns.status == "completed" and ns.outputs:
                    variable_pool.update(ns.outputs)

            default_branch = next(
                (
                    branch for branch in branches
                    if (branch.get("condition") or {}).get("is_default")
                ),
                None,
            )
            selected_branch: dict | None = None
            for branch in branches:
                condition = branch.get("condition") or {}
                expression = condition.get("expression", "")
                if condition.get("is_default") or not expression.strip():
                    continue
                try:
                    resolved = await resolve_placeholders(expression, variable_pool)
                    if evaluate_condition(resolved):
                        selected_branch = branch
                        break
                except Exception as exc:
                    logger.warning(
                        "条件分支评估失败，跳过: gateway=%s error=%s",
                        gateway_id, exc,
                    )
            selected_branch = selected_branch or default_branch
            if selected_branch is None:
                logger.error("条件网关：无满足条件且无默认分支")
                return "failed"
            selected_target = selected_branch["target"]
            gateway_state = {
                "selected_target": selected_target,
                "convergence_node_id": convergence,
                "status": "running",
            }
            condition_states[gateway_id] = gateway_state

            node_ids = {node.id for node in definition.nodes}
            for branch in branches:
                if branch["target"] == selected_target:
                    continue
                for nid in definition._collect_branch_nodes(
                    definition.edges,
                    node_ids,
                    branch["target"],
                    convergence,
                ):
                    state = task.node_states.get(
                        nid, NodeExecutionState(node_id=nid),
                    )
                    state.status = "skipped"
                    state.completed_at = _now_iso()
                    state.outputs = {}
                    task.node_states[nid] = state
            await self._save_task_state(definition.workflow_id, task)

        gateway_state.pop("branch_nodes", None)
        gateway_state["convergence_node_id"] = convergence
        branch_plan = definition.get_execution_plan(
            start_node_id=selected_target,
            stop_before_node_id=convergence or None,
        )
        if not branch_plan and selected_target != convergence:
            logger.error(
                "条件网关选中分支无法生成执行计划: gateway=%s target=%s",
                gateway_id, selected_target,
            )
            outcome = "failed"
            gateway_state["status"] = outcome
            condition_states[gateway_id] = gateway_state
            await self._save_task_state(definition.workflow_id, task)
            return outcome
        outcome = await self._execute_plan_segment(
            definition=definition, task=task,
            execution_plan=branch_plan,
            disabled_ids=disabled_ids,
            shared_ws=shared_ws, parent_id=parent_id,
            on_node_started=on_node_started,
            needs_approval=needs_approval,
            stop_before_node_id=convergence or None,
        )
        gateway_state["status"] = outcome
        condition_states[gateway_id] = gateway_state
        await self._save_task_state(definition.workflow_id, task)
        return outcome
