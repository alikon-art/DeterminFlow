"""AgentNode 创建工作流子会话，注入上下文并等待完成信号。"""
from __future__ import annotations

from functools import partial
import asyncio
import json
import logging
import time

from src.config import WORKFLOW_NODE_TIMEOUT_SECONDS
from src.agent.session_errors import workflow_agent_failure_info
from src.workflow.json_output import detect_output_format
from src.workflow.output_validation import validate_agent_output
from src.workflow.output_repair import prepare_json_file_output

from .base import BaseNodePlugin, NodeContext, NodeResult
from ..definition import resolve_placeholders
from ..failure_policy import AUTO_RETRY_TRIGGER, RECOVERY_REISSUE_TRIGGER
from src.core.moderation_recovery import (
    mark_recovery_submitted,
    settle_node_recovery,
)
from ..variable_resolution import resolve_workspace_file_path
from ..retry_context import append_validation_retry, validation_context
from .agent_cancellation import abandon_timed_out_agent

logger = logging.getLogger(__name__)

MAX_REJECTION_COUNT = 3


class AgentNode(BaseNodePlugin):
    node_type = "agent"
    label = "Agent 节点"

    @property
    def params_schema(self) -> list[dict]:
        from .agent_schema import params_schema
        return params_schema()

    async def execute(self, ctx: NodeContext, *, repair_feedback: str | None = None) -> NodeResult:
        """执行 Agent 节点：创建子会话 → 等待完成 → 可选审批。"""
        sm = ctx.session_manager
        node_def = ctx.node_def
        pv = ctx.parameter_values
        workflow_id = ctx.workflow_id
        from ..checkpoint_recovery import checkpointed_session
        resume_session = (
            checkpointed_session(ctx.node_state.session_id)
            if repair_feedback is None and ctx.node_state.next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            else None
        )

        # 变量替换（含嵌套引用 + 文件变量读取）
        variables = ctx.definition.variables
        shared_ws = str(ctx.shared_ws) if ctx.shared_ws else ""
        from ..output_artifacts import OUTPUT_CLEANUP_ERROR_PREFIX, clear_output_before_attempt

        try:
            if resume_session is None and repair_feedback is None:
                await clear_output_before_attempt(node_def, pv, shared_ws, variables)
        except (OSError, ValueError) as exc:
            return NodeResult(status="failed", error=f"{OUTPUT_CLEANUP_ERROR_PREFIX} 输出文件清理失败: {exc}")
        resolved_agent_type = resolved_system_prompt = resolved_first_message = ""
        if repair_feedback is None:
            resolved_agent_type = await resolve_placeholders(node_def.agent_type, pv, variables, shared_ws)
            resolved_system_prompt = await resolve_placeholders(node_def.system_prompt_template, pv, variables, shared_ws)
            resolved_first_message = await resolve_placeholders(node_def.first_message, pv, variables, shared_ws)
            resolved_first_message = append_validation_retry(
                resolved_first_message, node_def, ctx.node_state,
            )

        # 读取节点配置
        auto_flow = getattr(node_def, "auto_flow", False)
        enable_complete_node_task = getattr(node_def, "enable_complete_node_task", True)
        output_var_key = getattr(node_def, "output_variable", "")
        enable_reject_upstream = getattr(node_def, "enable_reject_upstream", False)
        disable_compression = getattr(node_def, "disable_compression", False) is True
        save_output_to_file = getattr(node_def, "save_output_to_file", False)
        output_file_path_raw = getattr(node_def, "output_file_path", "")
        require_non_empty_output = getattr(
            node_def, "require_non_empty_output", False,
        )
        json_output_field = getattr(node_def, "json_output_field", "")
        json_output_field_min_chars = getattr(
            node_def, "json_output_field_min_chars", 0,
        )
        model_override_raw = getattr(node_def, "model_override", "")
        model_override = (await resolve_placeholders(model_override_raw, pv, variables, shared_ws)) if model_override_raw and repair_feedback is None else None
        from ..task_overrides import MODEL_PARAMS_OVERRIDE_KEY

        # 旧 Task 快照里残留的模型参数覆盖不生效。它的冻结哈希含这份覆盖，无法再核对。
        has_legacy_params_override = bool((node_def.node_params or {}).get(
            MODEL_PARAMS_OVERRIDE_KEY
        ))

        # 新 Task 在快照中冻结 Agent prompt/model 运行身份。每次创建新的
        # sub session 前重新核验，防止长任务中途配置漂移。
        from ..runtime_guards import RUNTIME_GUARD_KEY, RUNTIME_GUARD_SCHEMA

        runtime_guard = (node_def.node_params or {}).get(RUNTIME_GUARD_KEY) if repair_feedback is None else None
        effective_agent_type = resolved_agent_type
        if runtime_guard is not None:
            if not isinstance(runtime_guard, dict) or runtime_guard.get(
                "schema_version"
            ) != RUNTIME_GUARD_SCHEMA:
                return NodeResult(
                    status="failed",
                    error="Workflow Agent 运行身份守卫无效",
                )
            expected_agent_type = runtime_guard.get("agent_type")
            expected_model_override = runtime_guard.get("model_override", "")
            expected_sha256 = runtime_guard.get(
                "effective_agent_definition_sha256"
            )
            if (
                expected_agent_type != resolved_agent_type
                or expected_model_override != (model_override or "")
                or not expected_sha256
            ):
                return NodeResult(
                    status="failed",
                    error=(
                        "Workflow Agent 节点解析结果与 Task 冻结身份不一致，"
                        "拒绝启动新 session"
                    ),
                )
            verifier = getattr(sm, "verify_effective_agent_definition", None)
            if not callable(verifier):
                return NodeResult(
                    status="failed",
                    error="SessionManager 未提供 Agent 运行身份核验器",
                )
            try:
                effective_agent_type = verifier(
                    resolved_agent_type,
                    expected_sha256=None if has_legacy_params_override else expected_sha256,
                    model_override=model_override,
                )
            except Exception as exc:
                logger.error(
                    "Agent 节点 %s 运行身份核验失败: %s",
                    node_def.id,
                    exc,
                )
                return NodeResult(status="failed", error=str(exc))

        # 读取并解析自定义变量块（template_values）
        raw_template_vars = (node_def.node_params or {}).get("template_values", {}) if repair_feedback is None else {}
        # 兼容两种格式：前端保存的 JSON 字符串 或 直接传入的 dict
        if isinstance(raw_template_vars, str):
            try:
                raw_template_vars = json.loads(raw_template_vars) or {}
            except (json.JSONDecodeError, TypeError):
                raw_template_vars = {}
        if not isinstance(raw_template_vars, dict):
            raw_template_vars = {}
        resolved_template_vars: dict[str, str] = {}
        if raw_template_vars:
            for key, value in raw_template_vars.items():
                if value:
                    # 解析变量块值中的 workflow 变量引用（如 {{file_content}}）
                    resolved_template_vars[key] = await resolve_placeholders(value, pv, variables, shared_ws)
                else:
                    resolved_template_vars[key] = ""

        # 完成信号
        completion_event = asyncio.Event()
        completion_result = {
            "summary": "",
            "status": "success",
            "error": "",
            "moderation_recovery": None,
        }
        node_result = NodeResult
        recovered_snapshot = None
        def freeze_result_turn(session_id):
            nonlocal node_result
            if node_result is NodeResult:
                from ..checkpoint_results import checkpoint_result_turn
                turn = ((recovered_snapshot.values.get("metadata") or {}).get("checkpoint_turn_id")
                        if recovered_snapshot is not None else checkpoint_result_turn(sm, session_id))
                extras = {}
                if recovered_snapshot is not None:
                    extras["token_usage_calls"] = (recovered_snapshot.values.get("session_usage") or {}).get("token_usage_calls", [])
                node_result = partial(NodeResult, checkpoint_turn_id=turn, **extras)
                ctx.node_state.checkpoint_turn_id = turn
        _complete_called = False  # 标记 complete_node_task 是否已显式调用
        approval_requested = False
        # 超时退出后关掉本节点回调和审批等待，避免迟到结果覆盖终态。
        node_closed = {"value": False}
        approval_task_box: dict[str, asyncio.Task | None] = {"task": None}
        approval_wait: dict[str, asyncio.Event | None] = {"event": None}
        recovery_submission = None
        if (
            repair_feedback is None
            and ctx.node_state.next_attempt_trigger == AUTO_RETRY_TRIGGER
            and workflow_id
            and ctx.task_id
            and node_def.id
        ):
            recovery_submission = mark_recovery_submitted(
                ctx.node_state.moderation_recovery
            )

        def _observed_recovery(session_id: str) -> dict | None:
            session = self._resolve_session(sm, session_id)
            observed = getattr(session, "moderation_recovery", None) if session else None
            if isinstance(observed, dict):
                return observed
            return None

        def completion_error_info(session_id: str, error: str) -> dict:
            session = self._resolve_session(sm, session_id) if recovered_snapshot is None else None
            delivered = getattr(session, "_workflow_completion_error", None)
            return workflow_agent_failure_info(error=error,
                error_info=delivered[1] if delivered and delivered[0] == error else None)

        def _remember_completion(session_id: str, summary: str, status: str, error: str) -> None:
            observed = _observed_recovery(session_id)
            settled = settle_node_recovery(
                recovery_submission or ctx.node_state.moderation_recovery,
                observed,
                submitted=recovery_submission is not None,
                success=status == "success",
            )
            if status != "success" and settled:
                summary = ""
            completion_result["summary"] = summary
            completion_result["status"] = status
            completion_result["error"] = error
            completion_result["error_info"] = completion_error_info(session_id, error) if status != "success" else {}
            completion_result["moderation_recovery"] = settled

        async def handle_approval(summary: str, status: str, error: str) -> None:
            nonlocal completion_result
            if node_closed["value"]:
                return
            approval_error = await self._handle_approval(
                ctx, summary, status, error, completion_event, sm,
                closed=lambda: node_closed["value"],
                wait_slot=approval_wait,
                feedback_start=reset_feedback_turn,
            )
            if node_closed["value"]:
                return
            if approval_error:
                completion_result = {
                    "summary": summary,
                    "status": "failed",
                    "error": approval_error,
                }

        def reset_feedback_turn():
            nonlocal node_result, _complete_called, approval_requested, recovered_snapshot
            node_result = NodeResult
            recovered_snapshot = None
            _complete_called = False
            approval_requested = False

        def request_approval(summary: str, status: str, error: str, error_info: dict) -> None:
            nonlocal approval_requested, completion_result
            if node_closed["value"] or approval_requested:
                return
            approval_requested = True
            if node_closed["value"]:
                return
            completion_result = {
                "summary": summary,
                "status": status,
                "error": error,
                "error_info": error_info if status != "success" else {},
            }
            task = asyncio.create_task(handle_approval(summary, status, error))
            approval_task_box["task"] = task
            if node_closed["value"]:
                task.cancel()

        def on_node_complete(session_id: str, summary: str, status: str, error: str):
            nonlocal _complete_called
            if node_closed["value"]:
                return
            freeze_result_turn(session_id)
            _complete_called = True
            moderated_failure = status != "success" and (
                recovery_submission is not None
                or _observed_recovery(session_id) is not None
            )
            if ctx.needs_approval and (repair_feedback is None or status == "success") and not moderated_failure:
                request_approval(summary, status, error, completion_error_info(session_id, error))
            else:
                _remember_completion(session_id, summary, status, error)
                # 最终回复可能还没结束，由 on_auto_complete 统一发完成信号。
                self._push_node_status(workflow_id, node_def.id, session_id, summary, status, error)

        def on_auto_complete(session_id: str, summary: str, status: str, error: str):
            """graph 完全结束后触发（_auto_first_message 的 finally 块中调用）。"""
            nonlocal _complete_called
            if node_closed["value"]:
                return
            freeze_result_turn(session_id)
            logger.debug(
                "[AGENT-NODE] on_auto_complete 触发: node=%s, session=%s, status=%s",
                node_def.id, session_id, status,
            )
            moderated_failure = status != "success" and (
                recovery_submission is not None or _observed_recovery(session_id) is not None
            )
            if ctx.needs_approval and (repair_feedback is None or status == "success") and not moderated_failure:
                if not _complete_called:
                    _complete_called = True
                    request_approval(summary, status, error, completion_error_info(session_id, error))
                return
            if _complete_called and (repair_feedback is None or status == "success") and not moderated_failure:
                # on_node_complete 已存储结果，只需触发事件
                completion_event.set()
                return
            _complete_called = True
            _remember_completion(session_id, summary, status, error)
            completion_event.set()
            self._push_node_status(
                workflow_id,
                node_def.id,
                session_id,
                completion_result["summary"],
                completion_result["status"],
                completion_result["error"],
            )

        if resume_session is not None:
            from src.agent.checkpoint_native_turns import find_workflow_turn, native_graph_complete
            from src.agent.session_checkpoint import CheckpointNotResumable
            try:
                recovered = await find_workflow_turn(resume_session, ctx.node_state,
                    workflow_id=workflow_id, task_id=ctx.task_id, node_id=node_def.id)
            except CheckpointNotResumable as error:
                return NodeResult(status="failed", session_id=resume_session.session_id,
                    checkpoint_turn_id=ctx.node_state.checkpoint_turn_id,
                    token_usage=ctx.node_state.token_usage, token_usage_calls=ctx.node_state.token_usage_calls,
                    error=f"checkpoint_resume_required: {error}")
            if recovered is not None and (recovered.values.get("metadata") or {}).get("checkpoint_turn_id") != (resume_session.session_checkpoint or {}).get("turn_id"):
                if not native_graph_complete(recovered):
                    return NodeResult(status="failed", session_id=resume_session.session_id,
                                      error="checkpoint_resume_required: 历史轮次尚未完成")
                recovered_snapshot = recovered
        reissuing_approval = (
            ctx.needs_approval
            and ctx.node_state.next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            and bool(ctx.node_state.session_id)
            and bool(ctx.node_state.summary)
            and resume_session is None
        )
        if repair_feedback is not None:
            session_id = ctx.node_state.session_id
            session = self._resolve_session(sm, session_id)
            if session is None:
                return NodeResult(status="failed", error="原会话修正失败: Agent Session 不存在")
            try:
                from .agent_feedback import start_output_repair
                async with asyncio.timeout(WORKFLOW_NODE_TIMEOUT_SECONDS):
                    await start_output_repair(
                        ctx, session, repair_feedback,
                        on_node_complete=on_node_complete, on_auto_complete=on_auto_complete,
                    )
            except asyncio.CancelledError:
                await abandon_timed_out_agent(sm, session_id, resolve_session=self._resolve_session,
                    closed=node_closed, approval_task_box=approval_task_box, approval_wait=approval_wait)
                raise
            except asyncio.TimeoutError:
                await abandon_timed_out_agent(sm, session_id, resolve_session=self._resolve_session,
                    closed=node_closed, approval_task_box=approval_task_box, approval_wait=approval_wait)
                return NodeResult(status="failed", session_id=session_id, error="原会话修正准备超时",
                                  checkpoint_turn_id=ctx.node_state.checkpoint_turn_id)
            except Exception as exc:
                node_closed["value"] = True
                return NodeResult(status="failed", session_id=session_id, error=str(exc),
                                  error_info=workflow_agent_failure_info(exception=exc),
                                  checkpoint_turn_id=ctx.node_state.checkpoint_turn_id)
        elif recovered_snapshot is not None:
            # Historical delivery reads native values only. Never reconfigure,
            # project, or save the Session that now displays another turn.
            from src.agent.checkpoint_native_turns import completion_calls, snapshot_output
            session_id = resume_session.session_id
            for args in completion_calls(recovered_snapshot):
                on_node_complete(session_id, args.get("summary", ""), args.get("status", "success"), args.get("error") or "")
            on_auto_complete(session_id, snapshot_output(recovered_snapshot), "success", "")
        elif reissuing_approval:
            session_id = ctx.node_state.session_id
            node_result = partial(NodeResult, checkpoint_turn_id=ctx.node_state.checkpoint_turn_id)
            completion_result = {
                "summary": ctx.node_state.summary,
                "status": "success",
                "error": "",
            }
            await handle_approval(
                completion_result["summary"],
                completion_result["status"],
                completion_result["error"],
            )
        else:
            # 创建子会话
            try:
                from src.agent.checkpoint_native_turns import workflow_recipient
                if recovery_submission is not None:
                    ctx.node_state.moderation_recovery = recovery_submission
                    if ctx.checkpoint:
                        await ctx.checkpoint()
                result = await sm.create_sub_session(
                    task_description=resolved_first_message,
                    custom_prompt=resolved_system_prompt,
                    agent_type=resolved_agent_type if resume_session else effective_agent_type,
                    workspace_path=str(ctx.shared_ws) if ctx.shared_ws else None,
                    is_workflow_node=True,
                    on_node_complete=on_node_complete,
                    parent_id=ctx.parent_id,
                    workflow_id=workflow_id,
                    task_id=ctx.task_id,
                    upstream_summary=ctx.upstream_summary,
                    node_id=node_def.id,
                    auto_flow=auto_flow,
                    enable_complete_node_task=enable_complete_node_task,
                    disable_compression=disable_compression,
                    on_auto_complete=on_auto_complete,
                    template_vars=resolved_template_vars or None,
                    on_reject_upstream=(
                        ctx.on_reject_upstream if enable_reject_upstream else None
                    ),
                    model_override=model_override,
                    input_snapshot=(
                        ctx.node_state.input_snapshot
                        if ctx.node_state.input_snapshot
                        else dict(ctx.parameter_values)
                    ),
                    moderation_recovery=recovery_submission,
                    checkpoint_recipient=workflow_recipient(ctx),
                    **({"resume_session_id": resume_session.session_id} if resume_session else {}),
                )
            except Exception as e:
                logger.exception(f"Agent 节点 {node_def.id} 创建子会话失败")
                return NodeResult(
                    status="failed",
                    error=str(e),
                    error_info=workflow_agent_failure_info(exception=e),
                    moderation_recovery=settle_node_recovery(
                        recovery_submission or ctx.node_state.moderation_recovery,
                        None,
                        submitted=recovery_submission is not None,
                        success=False,
                    ),
                )

            if not result.get("success"):
                return NodeResult(
                    status="failed",
                    error=result.get("message", "创建子会话失败"),
                    error_info=workflow_agent_failure_info(error_info={"code": result.get("error")}),
                    moderation_recovery=settle_node_recovery(
                        recovery_submission or ctx.node_state.moderation_recovery,
                        None,
                        submitted=recovery_submission is not None,
                        success=False,
                    ),
                )

            session_id = result["session_id"]
            ctx.node_state.session_id = session_id
            if ctx.checkpoint:
                await ctx.checkpoint()
            logger.debug(
                "[AGENT-NODE] 子会话已创建: node=%s, session=%s, task_id=%s",
                node_def.id, session_id, ctx.task_id,
            )
        # 等待常规执行或恢复后的审批结果（带超时）。
        try:
            timeout = WORKFLOW_NODE_TIMEOUT_SECONDS
            logger.debug(
                "[AGENT-NODE] 等待 completion_event: node=%s, session=%s, task=%s, timeout=%ds",
                node_def.id, session_id, ctx.task_id, timeout,
            )
            wait_start = time.time()
            if repair_feedback is None:
                await asyncio.wait_for(completion_event.wait(), timeout=timeout)
            else:
                async with asyncio.timeout(timeout):
                    await completion_event.wait()
            wait_elapsed = time.time() - wait_start
            logger.debug(
                "[AGENT-NODE] completion_event 被唤醒: node=%s, session=%s, task=%s, 等待时长=%.1fs",
                node_def.id, session_id, ctx.task_id, wait_elapsed,
            )
        except asyncio.TimeoutError:
            await abandon_timed_out_agent(
                sm,
                session_id,
                resolve_session=self._resolve_session,
                closed=node_closed,
                approval_task_box=approval_task_box,
                approval_wait=approval_wait,
            )
            node_token_usage = self._get_session_token_usage(sm, session_id)
            from ..checkpoint_recovery import pending_checkpoint_failure
            session = self._resolve_session(sm, session_id)
            checkpoint_error = await pending_checkpoint_failure(session)
            input_error = getattr(session, "current_input_not_received_error", lambda: None)()
            if input_error is not None:
                from src.agent.session_errors import workflow_agent_failure_error
                checkpoint_error = workflow_agent_failure_error(session_status=session.status, exception=input_error)
            return node_result(
                status="failed", error=checkpoint_error or f"节点执行超时 ({timeout}秒)",
                session_id=session_id,
                token_usage=node_token_usage,
                moderation_recovery=settle_node_recovery(
                    recovery_submission or ctx.node_state.moderation_recovery,
                    _observed_recovery(session_id),
                    submitted=recovery_submission is not None,
                    success=False,
                ),
            )
        except asyncio.CancelledError:
            await abandon_timed_out_agent(sm, session_id, resolve_session=self._resolve_session,
                closed=node_closed, approval_task_box=approval_task_box, approval_wait=approval_wait)
            raise
        node_closed["value"] = True
        # 从 session 读取累计 token 消耗
        node_token_usage = ((recovered_snapshot.values.get("session_usage") or {}).get("token_usage_cumulative")
                            if recovered_snapshot is not None else self._get_session_token_usage(sm, session_id))
        from ..checkpoint_recovery import pending_checkpoint_failure
        checkpoint_error = (None if recovered_snapshot is not None
                            else await pending_checkpoint_failure(self._resolve_session(sm, session_id)))
        if checkpoint_error:
            return node_result(
                status="failed", error=checkpoint_error, session_id=session_id,
                token_usage=node_token_usage,
                moderation_recovery=completion_result.get("moderation_recovery") or {},
            )
        recovery_field = completion_result.get("moderation_recovery")
        if completion_result["status"] != "success" and recovery_field:
            try:
                await clear_output_before_attempt(node_def, pv, shared_ws, variables)
            except (OSError, ValueError) as exc:
                return node_result(
                    status="failed",
                    error=f"{OUTPUT_CLEANUP_ERROR_PREFIX} 输出文件清理失败: {exc}",
                    session_id=session_id,
                    outputs={},
                    token_usage=node_token_usage,
                    moderation_recovery=recovery_field,
                )

        validation_enabled = bool(
            require_non_empty_output
            or json_output_field
            or json_output_field_min_chars
        )
        validated_output = ""
        if completion_result["status"] == "success" and validation_enabled:
            validated_output = (snapshot_output(recovered_snapshot) if recovered_snapshot is not None
                                else self._get_latest_ai_message(sm, session_id))
            validation = validate_agent_output(
                validated_output,
                require_non_empty=require_non_empty_output,
                json_field=json_output_field,
                json_field_min_chars=json_output_field_min_chars,
            )
            if not validation.success:
                error_code = validation.error_code or "output_validation_failed"
                field_path = (
                    f" field_path={validation.field_path}"
                    if validation.field_path else ""
                )
                return node_result(
                    summary=completion_result["summary"],
                    status="failed",
                    error=(
                        f"LLM 输出校验失败 [{error_code}]{field_path}: "
                        f"{validation.error}"
                    ),
                    session_id=session_id,
                    outputs={},
                    token_usage=node_token_usage,
                    moderation_recovery={},
                    output_retry_context=validation_context(
                        node_def, ctx.node_state, validated_output,
                        f"[{error_code}]{field_path}: {validation.error}",
                    ),
                )
        # 构建 NodeResult，提取输出变量
        outputs: dict[str, str] = {}
        if output_var_key and completion_result["status"] == "success":
            last_msg = (
                validated_output if validation_enabled
                else snapshot_output(recovered_snapshot) if recovered_snapshot is not None
                else self._get_latest_ai_message(sm, session_id)
            )
            if last_msg:
                outputs[output_var_key] = last_msg
        # ---- 保存最后输出到文件 ----
        if save_output_to_file and output_file_path_raw and completion_result["status"] == "success":
            last_msg_for_file = outputs.get(output_var_key) if output_var_key else \
                (
                    validated_output if validation_enabled
                    else snapshot_output(recovered_snapshot) if recovered_snapshot is not None
                    else self._get_latest_ai_message(sm, session_id)
                )
            if last_msg_for_file:
                try:
                    # 解析路径中的 {{key}} 占位符
                    resolved_path = await resolve_placeholders(
                        output_file_path_raw, pv, variables, shared_ws,
                    )
                    file_path = resolve_workspace_file_path(
                        shared_ws,
                        resolved_path,
                    )

                    output_text = last_msg_for_file
                    json_meta: dict[str, str] = {}
                    output_format = detect_output_format(str(file_path), node_def.node_params)
                    if output_format == "json":
                        json_result = await self._prepare_json_output(
                            raw_output=last_msg_for_file,
                            node_params=node_def.node_params,
                            output_file_path=str(file_path),
                        )
                        if recovered_snapshot is None:
                            node_token_usage = self._get_session_token_usage(sm, session_id)
                        if not json_result["success"]:
                            return node_result(
                                summary=completion_result["summary"],
                                status="failed",
                                error=json_result.get("error", "JSON 输出校验失败"),
                                session_id=session_id,
                                outputs={},
                                token_usage=node_token_usage,
                                moderation_recovery={},
                                output_retry_context=validation_context(
                                    node_def, ctx.node_state, last_msg_for_file,
                                    json_result.get("error", "JSON 输出校验失败"),
                                ),
                            )
                        output_text = json_result["text"]
                        json_meta = json_result.get("meta", {})
                        if output_var_key:
                            outputs[output_var_key] = output_text
                        outputs.update(json_meta)

                    # 所有输出门禁通过后才创建目录并落盘。
                    file_path.parent.mkdir(parents=True, exist_ok=True)

                    # 文件已存在则警告
                    if file_path.exists():
                        logger.warning(f"覆盖已存在文件: {file_path}")

                    # 写入文件
                    file_path.write_text(output_text, encoding="utf-8")
                    outputs["_output_file"] = str(file_path)
                    logger.info(f"LLM输出已保存到文件: {file_path}")
                    if json_meta:
                        completion_result["summary"] = self._append_json_summary(
                            completion_result["summary"], json_meta,
                        )
                except ValueError as e:
                    # 占位符解析失败
                    return node_result(
                        summary=completion_result["summary"],
                        status="failed",
                        error=f"保存输出文件路径占位符解析失败: {e}",
                        session_id=session_id,
                        outputs={},
                        moderation_recovery={},
                    )
                except Exception as e:
                    # IO 错误
                    logger.exception(f"保存LLM输出到文件失败: {e}")
                    return node_result(
                        summary=completion_result["summary"],
                        status="failed",
                        error=f"保存输出文件失败: {e}",
                        session_id=session_id,
                        outputs={},
                        moderation_recovery={},
                    )
            else:
                error = (
                    f"节点 {node_def.id} 开启了 save_output_to_file，"
                    "但没有最终 AI 输出可保存"
                )
                logger.error(error)
                return node_result(
                    summary=completion_result["summary"],
                    status="failed",
                    error=error,
                    session_id=session_id,
                    outputs={},
                    token_usage=node_token_usage,
                    moderation_recovery={},
                )

        return node_result(
            summary=completion_result["summary"],
            status="completed" if completion_result["status"] == "success" else "failed",
            error=completion_result.get("error", ""),
            error_info=completion_result.get("error_info", {}),
            session_id=session_id,
            outputs=outputs,
            token_usage=node_token_usage,
            moderation_recovery=completion_result.get("moderation_recovery"),
        )

    async def _prepare_json_output(
        self,
        raw_output: str,
        node_params: dict | None,
        output_file_path: str,
    ) -> dict:
        return await prepare_json_file_output(
            raw_output=raw_output,
            node_params=node_params,
            output_file_path=output_file_path,
        )

    @staticmethod
    def _append_json_summary(summary: str, meta: dict[str, str]) -> str:
        """在节点摘要中附加 JSON 输出处理结果。"""
        attempts = meta.get("_json_retry_attempts", "0")
        repairs = meta.get("_json_repair_applied", "")
        note = f"JSON 输出已校验并格式化；重试次数: {attempts}"
        if repairs:
            note += f"；安全修复: {repairs}"
        return f"{summary}\n\n{note}" if summary else note

    @staticmethod
    def _resolve_session(sm, session_id: str):
        """优先读取热会话，必要时使用 SessionManager 的统一查询入口。"""
        session = sm.sessions.get(session_id) if hasattr(sm, "sessions") else None
        if session is not None:
            return session
        getter = getattr(sm, "get_session", None)
        return getter(session_id) if callable(getter) else None

    @staticmethod
    def _get_latest_ai_message(sm, session_id: str) -> str:
        """读取最新 assistant 消息；不得用更早的非空消息替代空输出。"""
        session = AgentNode._resolve_session(sm, session_id)
        if not session:
            return ""
        for msg in reversed(session.record):
            if msg.get("type") == "assistant":
                content = msg.get("content")
                return content if isinstance(content, str) else ""
        return ""

    @staticmethod
    def _get_session_token_usage(sm, session_id: str) -> dict | None:
        """读取已完成会话按模型累计的 token 用量，缺失时返回 None。"""
        session = AgentNode._resolve_session(sm, session_id)
        if not session or not hasattr(session, "get_cumulative_token_usage"):
            return None
        cumulative = session.get_cumulative_token_usage()
        return cumulative if cumulative else None

    # ----------------------------------------------------------
    # 审批处理（从 engine._handle_approval_request 迁移）
    # ----------------------------------------------------------

    async def _fail_approval_delivery(
        self,
        ctx: NodeContext,
        summary: str,
        completion_event: asyncio.Event,
        reason: str,
    ) -> str:
        failure_error = f"审批请求发送失败: {reason}"
        ctx.node_state.status = "failed"
        ctx.node_state.error = failure_error
        if ctx.checkpoint:
            await ctx.checkpoint()
        logger.error(
            "审批请求发送失败: node=%s, main=%s, reason=%s",
            ctx.node_def.id,
            ctx.parent_id,
            reason,
        )
        self._push_node_status(
            ctx.workflow_id,
            ctx.node_def.id,
            ctx.node_state.session_id,
            summary,
            "failed",
            failure_error,
        )
        completion_event.set()
        return failure_error

    async def _handle_approval(
        self, ctx: NodeContext, summary: str, status: str, error: str,
        completion_event: asyncio.Event, sm,
        *,
        closed=None,
        wait_slot: dict | None = None,
        feedback_start=None,
    ) -> str | None:
        """向 workflow-main 发送审批请求，等待 approve_node 工具调用。"""
        from src.workflow.prompt_injector import build_workflow_summary_for_approval
        from src.workflow.engine import get_current_engine

        def _timed_out() -> bool:
            return bool(closed and closed())

        async def _fail_if_open(reason: str) -> str | None:
            if _timed_out():
                return None
            return await self._fail_approval_delivery(
                ctx, summary, completion_event, reason,
            )

        engine = get_current_engine()
        if engine is None:
            return await _fail_if_open("WorkflowEngine 未初始化")
        approval_key = (ctx.workflow_id, ctx.task_id, ctx.node_def.id)
        approval_event = asyncio.Event()
        if wait_slot is not None:
            wait_slot["event"] = approval_event
        engine._pending_approvals[approval_key] = approval_event
        engine._approval_results[approval_key] = {}

        result_: dict = {}
        try:
            if _timed_out():
                return None
            ctx.node_state.status = "waiting_approval"
            ctx.node_state.summary = summary if status == "success" else error
            if ctx.checkpoint:
                await ctx.checkpoint()

            # 找到 main session
            main_id = ctx.parent_id
            if not (main_id and main_id in sm.sessions):
                return await _fail_if_open(
                    f"main session {main_id or '<empty>'} 不存在",
                )
            approval_msg = build_workflow_summary_for_approval(
                ctx.definition,
                ctx.task_id,
                ctx.node_def.id,
                summary,
                ctx.node_state.attempt_count,
            )
            try:
                if _timed_out():
                    return None
                route_result = await sm.route_message(
                    from_session_id=ctx.node_state.session_id or main_id,
                    to_session_id=main_id, content=approval_msg,
                )
            except Exception as e:
                return await _fail_if_open(str(e))
            if _timed_out():
                return None
            if not isinstance(route_result, dict):
                return await _fail_if_open("消息路由未返回有效结果")
            if route_result.get("success") is not True:
                return await _fail_if_open(
                    str(route_result.get("message") or "消息路由拒绝请求"),
                )
            logger.info(f"审批请求已发送到 main {main_id}: node={ctx.node_def.id}")

            try:
                await asyncio.wait_for(approval_event.wait(), timeout=3600)
            except asyncio.TimeoutError:
                if _timed_out():
                    return None
                logger.warning(f"审批超时: node={ctx.node_def.id}，自动通过")
                engine._approval_results[approval_key] = {
                    "approved": True,
                    "feedback": "审批超时，自动通过",
                }
            if _timed_out():
                return None
        finally:
            result_ = engine._approval_results.pop(approval_key, {})
            engine._pending_approvals.pop(approval_key, None)
            if wait_slot is not None:
                wait_slot["event"] = None
        if _timed_out():
            return None
        approved = result_.get("approved", True)
        feedback = result_.get("feedback", "")

        if approved:
            logger.info(f"节点通过审批: {ctx.node_def.id}")
            ctx.node_state.status = "running"
            if ctx.checkpoint:
                await ctx.checkpoint()
            completion_event.set()
            self._push_node_status(
                ctx.workflow_id, ctx.node_def.id, ctx.node_state.session_id,
                summary, "success", "",
            )
        else:
            ctx.node_state.rejection_count += 1
            ctx.node_state.rejection_reason = feedback
            if ctx.node_state.rejection_count >= MAX_REJECTION_COUNT:
                logger.warning(f"节点 {ctx.node_def.id} 已被拒绝 {ctx.node_state.rejection_count} 次，强制通过")
                ctx.node_state.status = "running"
                if ctx.checkpoint:
                    await ctx.checkpoint()
                completion_event.set()
                self._push_node_status(
                    ctx.workflow_id, ctx.node_def.id, ctx.node_state.session_id,
                    summary + f"\n[强制通过: 已拒绝 {ctx.node_state.rejection_count} 次]",
                    "success", "",
                )
            else:
                logger.info(f"节点被拒绝: {ctx.node_def.id} (第 {ctx.node_state.rejection_count} 次)")
                self._push_node_status(
                    ctx.workflow_id, ctx.node_def.id, ctx.node_state.session_id,
                    summary, "waiting_approval",
                    f"被拒绝 {ctx.node_state.rejection_count} 次: {feedback}",
                )
                rejection_msg = (
                    f"## 审批拒绝\n\n"
                    f"你的产出被 Main Agent 拒绝了（第 {ctx.node_state.rejection_count}/{MAX_REJECTION_COUNT} 次）。\n"
                    f"拒绝原因: {feedback}\n\n"
                    f"请根据以上反馈重新完成任务，完成后再次调用 complete_node_task。"
                )
                sub_sid = ctx.node_state.session_id
                if sub_sid and sub_sid in sm.sessions:
                    sub_session = sm.sessions[sub_sid]
                    # The persisted rejection consumes the previous result and
                    # resolves its external approval wait before feedback starts.
                    ctx.node_state.status = "running"
                    if ctx.checkpoint:
                        await ctx.checkpoint()
                    if getattr(sub_session, "invocation_active", False):
                        await sub_session.wait_invocation_complete()
                    from src.agent.checkpoint_turns import acknowledge_turn_result
                    await acknowledge_turn_result(sub_session, strict=False,
                        expected_turn_id=ctx.node_state.checkpoint_turn_id)
                    # The rejected result has been consumed. A future result
                    # must bind its own native turn, including after cold resume.
                    ctx.node_state.checkpoint_turn_id = None
                    ctx.node_state.summary = ""
                    if ctx.checkpoint:
                        await ctx.checkpoint()
                    if feedback_start is not None:
                        feedback_start()
                    from src.agent.checkpoint_native_turns import workflow_recipient
                    await sub_session.enqueue(
                        content=rejection_msg, priority=1,
                        source=f"approval:{main_id}",
                        event_callback=sm._make_event_callback(sub_sid),
                        checkpoint_recipient=workflow_recipient(ctx),
                    )

    @staticmethod
    def _push_node_status(workflow_id: str, node_id: str, session_id: str,
                           summary: str, status: str, error: str):
        """推送节点状态事件 — 委托给 nodes/base.py 公共函数。"""
        from src.workflow.nodes.base import push_node_status
        push_node_status(workflow_id, node_id, session_id, summary, status, error)
