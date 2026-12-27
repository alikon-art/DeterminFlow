"""Existing runtime owners create independent Workflow/Cron history Sessions."""
from __future__ import annotations

from copy import deepcopy
from uuid import uuid4

from src.agent.checkpoint_branches import branch_error, message_id_number, validate_branches
from src.agent.checkpoint_branch_access import (
    CONTROL_TOOLS, assert_branch_entry, origin_summary,
)
from src.agent.session_checkpoint import checkpoint_enabled, checkpoint_kind
from src.agent.session_history import history_busy, history_cut, history_restriction, history_settled, restored_input, ForkHistory
from src.config import terminal_enabled
from src.core.tool_images import copy_record_images
from src.core.turn_inputs import is_steer_entry, is_turn_start_entry
from src.core.utils import is_visible_to_frontend


def workflow_history_source(session):
    # v1 historical_conversation changed runtime_scope but retained these IDs.
    if session is None:
        return False
    identity = tuple(getattr(session, key, "") for key in ("workflow_id", "task_id", "node_id"))
    return bool(all(identity) or getattr(session, "session_type", "") == "sub" and any(identity))


def clean_fork_record(prefix):
    record = deepcopy(prefix)
    for entry in record:
        for key in ("checkpoint_ref", "checkpoint_native_id", "token_usage", "usage", "usage_metadata",
                    "response_metadata", "model_run_id", "run_id"):
            entry.pop(key, None)
        if (entry.get("input_receipt") or {}).get("state") == "preparing":
            entry["input_receipt"]["state"] = "not_received"
    return record


def latest_answer_id(record):
    """The last shown message of the newest turn that has an answer; None without one."""
    anchor, answered = None, False
    for entry in reversed(record):
        if is_turn_start_entry(entry):
            if answered and anchor is not None:
                return anchor
            anchor, answered = None, False
            continue
        if is_steer_entry(entry):
            continue
        if anchor is None and is_visible_to_frontend(entry) and message_id_number(entry.get("id")) is not None:
            anchor = entry["id"]
        answered = answered or (entry.get("type") or entry.get("role")) == "assistant"
    return None


def main_fork_cut(source, message_id, *, through_answer):
    """``message_id=None`` forks through the newest finished answer."""
    restriction = history_restriction(source)
    if restriction:
        raise branch_error(f"{restriction}不支持新式分叉", code="branching_not_allowed")
    if message_id is None:
        if history_busy(source):
            raise branch_error("这一轮尚未结束，暂时无法分叉", code="turn_not_finished")
        message_id = latest_answer_id(source.record)
        if message_id is None:
            raise branch_error("还没有已完成的回答，暂时无法分叉", code="no_answer")
    target, end = history_cut(source.record, message_id, through_answer=through_answer)
    if through_answer and end == len(source.record) and (history_busy(source) or not history_settled(source)):
        raise branch_error("这一轮尚未结束，暂时无法分叉", code="turn_not_finished")
    return target, end, message_id


class CheckpointBranchRuntimeMixin:
    async def fork_main_history(self, session_id, message_id, *, through_answer):
        source = self.get_session(session_id)
        if source is None:
            raise LookupError("未找到会话")
        assert_branch_entry(source)
        main_fork_cut(source, message_id, through_answer=through_answer)
        if message_id is None and source._invoke_lock.locked():
            # The latest answer is asked for from a menu: refuse instead of waiting for the turn.
            raise branch_error("这一轮尚未结束，暂时无法分叉", code="turn_not_finished")
        async with source._invoke_lock:
            assert_branch_entry(source)
            target, end, message_id = main_fork_cut(source, message_id, through_answer=through_answer)
            from src.session_runtime.availability import check_saved_native_model
            check_saved_native_model(source)
            prefix = clean_fork_record(source.record[:end])
            for entry in prefix:
                entry.pop("inherited_from_session_id", None)
            title = source.display_title or "新会话"
            if not title.endswith("（分叉）"):
                title += "（分叉）"
            draft = None if through_answer else restored_input(target)
            history = ForkHistory({"session_id": session_id, "message_id": message_id},
                                  title, prefix, deepcopy(source.model_params))
            agent_type, model_id, workspace = source.agent_type, source.model_id, source.workspace_path
        result = await self.create_main_session(
            agent_type=agent_type, model_id=model_id, workspace_path=workspace, fork_history=history,
        )
        if not result["success"]:
            return result
        await copy_record_images(prefix, session_id, result["session_id"])
        return {"success": True, "session_id": result["session_id"], "reply": None,
                "source_session_id": session_id, "source_message_id": message_id,
                "workspace_inherited": True, **({"restored_input": draft} if draft is not None else {})}

    def _branch_session(self, session_id):
        session = self.get_session(session_id)
        if session is None:
            raise LookupError("未找到会话")
        assert_branch_entry(session)
        if session.runtime_scope == "workflow" or workflow_history_source(session):
            workflow = getattr(self, "_workflow_manager", None)
            policy = workflow.get_workflow_execution_policy(session.workflow_id) if workflow is not None else None
            if policy != "public":
                raise PermissionError("工作流只允许原业务授权入口访问")
            if not all((session.workflow_id, session.task_id, session.node_id)):
                raise branch_error("工作流来源身份缺损", code="checkpoint_owner_mismatch")
        validate_branches(session)
        session._checkpoint_manager = self
        return session

    def _configure_branch_session(self, session, *, register=True):
        if session.compiled_graph is not None:
            return
        from src.agent.definition import get_agent_definition
        from src.core.llm_client import create_llm
        definition = get_agent_definition(session.agent_type)
        assembler = getattr(self, "_tool_assembler", None)
        if definition is None or assembler is None:
            raise branch_error("会话缺少 Agent 或工具配置")
        from src.agent.session_scope import is_interactive_delegated_sub
        tools = assembler.build(
            session.agent_type,
            session_type="sub" if session.session_type == "sub" else "main",
            interactive_sub=is_interactive_delegated_sub(session),
            is_workflow_node=False, agent_definition=definition,
            workspace_path=session.workspace_path or "",
            enable_complete_node_task=False, enable_reject_upstream=False,
            **({"session": session} if session.runtime_kind == "native" and terminal_enabled() else {}),
        )
        allowed = (session.session_checkpoint or {}).get("tools")
        if isinstance(allowed, list):
            tools = [tool for tool in tools if tool.name in allowed]
        session.setup_graph(create_llm(model_override=session.model_id, streaming=True,
                                      model_params=session.model_params or {}), tools)
        if register:
            self.register_runtime_session(session)

    @staticmethod
    def _history_root(session):
        origin = (session.session_checkpoint or {}).get("origin") or {}
        return origin.get("root_session_id", session.session_id)

    async def related_sessions(self, session_id):
        source = self._branch_session(session_id)
        root = self._history_root(source)
        ids = {item.session_id for item in self._session_catalog.values()} | set(self.sessions)
        visible = []
        for candidate_id in sorted(ids):
            metadata = self._session_catalog.get(candidate_id)
            if (metadata is not None and not metadata.checkpoint_restricted and candidate_id != root
                    and metadata.checkpoint_origin.get("root_session_id") != root):
                continue
            try:
                candidate = self._branch_session(candidate_id)
                if self._history_root(candidate) == root:
                    visible.append({"session_id": candidate.session_id, "created_at": candidate.created_at,
                                    **origin_summary(candidate)})
            except (PermissionError, LookupError, RuntimeError, TypeError, KeyError, AttributeError):
                continue  # A lineage ID never grants authority to its nodes.
        return {"session_id": source.session_id, "root_session_id": root, "sessions": visible}

    async def list_session_checkpoint_branches(self, session_id):
        return await self.related_sessions(session_id)

    async def session_checkpoint_history(self, session_id, branch_id=None):
        return await self._branch_session(session_id).checkpoint_history(branch_id)

    async def open_related_session(self, session_id, target_session_id):
        source = self._branch_session(session_id)
        source.assert_checkpoint_idle()
        if source.runtime_scope == "workflow" or workflow_history_source(source):
            return await self._workflow_manager.switch_checkpoint_history(source.workflow_id, source.task_id,
                source.node_id, source.session_id, target_session_id)
        if checkpoint_kind(source) == "cron":
            self._assert_cron_history_settled(source)
        target = self._branch_session(target_session_id)
        if self._history_root(source) != self._history_root(target):
            raise branch_error("未找到同源会话", code="session_not_related", status_code=404)
        if target.runtime_scope == "workflow" or workflow_history_source(target):
            return await self._workflow_manager.switch_checkpoint_history(target.workflow_id, target.task_id,
                target.node_id, target.session_id, target.session_id)
        if checkpoint_kind(target) == "cron":
            self._assert_cron_history_settled(target)
        return {"success": True, "session_id": target.session_id, **origin_summary(target)}

    async def switch_session_checkpoint_branch(self, session_id, branch_id):
        return await self.open_related_session(session_id, branch_id)

    async def fork_session_checkpoint(self, session_id, message_id=None, new_content=None, *, user_index=None,
                                       event_callback=None):
        session = self._branch_session(session_id)
        from src.session_runtime.availability import reject_operation
        reject_operation(session, "CLI 会话尚未挂接，无法创建历史分叉")
        session.assert_checkpoint_idle()
        if not checkpoint_enabled(session):
            raise branch_error("当前会话类型未启用历史分叉", code="checkpoint_disabled")
        if session.runtime_scope == "workflow" or workflow_history_source(session):
            return await self._workflow_manager.fork_checkpoint_history(session.workflow_id, session.task_id, session.node_id,
                session_id, message_id, new_content, user_index=user_index)
        if checkpoint_kind(session) == "cron":
            self._assert_cron_history_settled(session)
        async with session._invocation_lock_scope():
            session.assert_checkpoint_idle()
            if checkpoint_kind(session) == "cron":
                self._assert_cron_history_settled(session)
            result = await self._fork_independent_checkpoint(session, message_id, None, user_index=user_index)
        return await self._continue_history_fork(result, new_content, event_callback=event_callback)

    async def fork_workflow_message(self, session_id, content, *, attachments=None, max_rounds=None):
        """Manual input never activates or writes the original Workflow SID."""
        source = self.get_session(session_id)
        if source is not None and getattr(source, "runtime_kind", "native") != "native":
            return None
        scoped_node = (source is not None and source.runtime_scope == "workflow" and source.session_type == "sub")
        if not workflow_history_source(source) and not scoped_node:
            return None
        source = self._branch_session(session_id)
        manager = getattr(self, "_workflow_manager", None)
        if manager is None:
            raise branch_error("缺少所属工作流历史入口", code="checkpoint_owner_mismatch")
        return await manager.fork_checkpoint_history(source.workflow_id, source.task_id, source.node_id,
            session_id, new_content=content, at_end=True, attachments=attachments, max_rounds=max_rounds)

    def _assert_cron_history_settled(self, session):
        session.assert_checkpoint_idle()
        source = (session.session_checkpoint or {}).get("cron_source")
        if (not isinstance(source, dict) or not isinstance(source.get("job_id"), str) or not source["job_id"]
                or source.get("session_id") != session.session_id or source.get("settled") is not True
                or source.get("published") is not True):
            raise branch_error("定时任务原运行尚未完成结果发布，或历史来源无法验证", code="cron_history_not_settled")
        running = self._sub_tasks.get(session.session_id)
        if running is not None and not running.done():
            raise branch_error("定时任务仍在执行", code="cron_history_not_settled")

    async def _continue_history_fork(self, result, content, *, event_callback=None, max_rounds=None):
        replacement = result.pop("_fork_input", None)
        from src.agent.session_lifecycle import SESSIONS_DIR
        if self.get_session(result["session_id"]) is None:
            self._session_catalog.refresh(SESSIONS_DIR, result["session_id"])
        session = self._branch_session(result["session_id"])
        if content is None:
            return result
        if not isinstance(replacement, dict):
            raise branch_error("分叉已创建，但本次编辑输入交接缺损", session_id=session.session_id)
        from src.core.message_attachments import retain_message_attachments
        try:
            self._configure_branch_session(session)
            result["reply"] = await session.send_message(content,
                event_callback=event_callback or self._make_event_callback(session.session_id),
                attachments=retain_message_attachments(replacement.get("attachments"), content),
                max_rounds=max_rounds)
        except Exception as error:
            unavailable = "target_session_id" in result and getattr(error, "code", None) == "checkpoint_unavailable"
            raise branch_error("独立会话已创建，执行未完成，可在新会话继续",
                code="checkpoint_unavailable" if unavailable else "checkpoint_branch_execution_failed",
                status_code=503 if unavailable else 409,
                **{key: value for key, value in result.items() if key in {"session_id", "target_session_id",
                    "source_session_id", "source_message_id", "root_session_id", "origin_kind", "source_task_id", "source_position"}}) from error
        return result

    async def _fork_independent_checkpoint(self, source, message_id, new_content, *, user_index=None,
                                           at_end=False, attachments=None):
        source.assert_checkpoint_idle()
        validate_branches(source)
        kind = "workflow" if workflow_history_source(source) else checkpoint_kind(source)
        policy = "public"
        if kind == "workflow":
            policy = self._workflow_manager.get_workflow_execution_policy(source.workflow_id)
            if policy not in {"public", "internal_only"}:
                raise branch_error("工作流来源执行策略不可验证")
        if policy != "public" or source.resource_owner:
            raise PermissionError("来源属于插件或服务工作流，拒绝创建独立会话")
        if not at_end and not checkpoint_enabled(kind="standalone"):
            raise branch_error("目标会话类型未启用历史分叉", code="checkpoint_disabled")
        if at_end:
            from src.agent.checkpoint_branch_access import validate_origin
            validate_origin(source)
            if not source.record or not isinstance(source.record[-1].get("id"), str):
                raise branch_error("来源完整历史缺少末尾消息身份", code="message_not_found")
            target = {"id": source.record[-1]["id"], "attachments": deepcopy(attachments)}
            prefix = deepcopy(source.record)
        else:
            target, prefix = await source._branch_fork_point(message_id, user_index)
        allowed = (source.session_checkpoint or {}).get("tools")
        if not isinstance(allowed, list):
            if at_end and not source.tools:
                # v1 cold history policy: use today's generic Agent definition.
                # A persisted source ceiling, when present, is never widened.
                from src.agent.definition import get_agent_definition
                definition = get_agent_definition(source.agent_type)
                assembler = getattr(self, "_tool_assembler", None)
                if definition is None or assembler is None:
                    raise branch_error("来源缺少 Agent 或工具配置")
                from src.agent.session_scope import is_interactive_delegated_sub
                allowed = sorted(tool.name for tool in assembler.build(
                    source.agent_type,
                    session_type="sub" if source.session_type == "sub" else "main",
                    interactive_sub=is_interactive_delegated_sub(source),
                    is_workflow_node=False, agent_definition=definition, workspace_path=source.workspace_path or "",
                    enable_complete_node_task=False, enable_reject_upstream=False))
            else:
                allowed = sorted(tool.name for tool in source.tools)
        if any(not isinstance(name, str) for name in allowed):
            raise branch_error("来源工具允许范围缺损")
        origin = (source.session_checkpoint or {}).get("origin")
        if isinstance(origin, dict):
            allowed = [name for name in allowed if name in origin["tool_allowlist"]]
        allowed = sorted(set(allowed) - CONTROL_TOOLS)
        from src.agent.session import AgentSession
        session = AgentSession(session_type="sub", agent_type=source.agent_type, runtime_scope="interactive",
            task_description="由历史分叉的独立会话", system_prompt=source.system_prompt,
            lifecycle_profile="historical_conversation", scope_hash=source.scope_hash, external_ref=f"history:{uuid4().hex}",
            model_params=deepcopy(source.model_params))
        session.model_id = source.model_id
        session.max_turns = getattr(source, "max_turns", None)
        session._checkpoint_kind = "standalone"
        if self._workspace_manager is not None:
            session.workspace_path = str(self._workspace_manager.create_workspace(session.session_id))
        session.record = clean_fork_record(prefix)
        for entry in session.record:
            entry["inherited_from_session_id"] = source.session_id
        session._msg_counter = max((int(str(entry.get("id", ""))[4:]) for entry in session.record
            if str(entry.get("id", "")).startswith("msg_") and str(entry["id"])[4:].isdigit()), default=0)
        origin = {"source_session_id": source.session_id, "source_message_id": target["id"],
                  "root_session_id": self._history_root(source), "origin_kind": kind,
                  "affects_origin_task": False, "source_resource_owner": "", "scope_hash": source.scope_hash,
                  "access_entry": "core", "source_http_execution_policy": policy,
                  "inherited_record_count": len(session.record), "tool_allowlist": allowed}
        if at_end:
            origin["source_position"] = "tail"
        if kind in {"workflow", "cron"}:
            origin["task_id" if kind == "workflow" else "cron_job_id"] = source.task_id if kind == "workflow" else source.session_checkpoint["cron_source"]["job_id"]
        session.session_checkpoint = {"origin": origin, "tools": allowed, "kind": "standalone", "independent_history": True}
        session._restore_lc_from_record()
        session.status = "completed"
        session._sync_context_snapshot(force=True)
        try:
            await session.async_save(force=True, strict=True)
        except Exception as error:
            raise branch_error("独立会话保存失败，原会话保持不变", code="checkpoint_branch_create_failed",
                status_code=503, session_id=session.session_id,
                **({"target_session_id": session.session_id, "source_session_id": source.session_id,
                    "source_message_id": target["id"], "root_session_id": origin["root_session_id"],
                    "origin_kind": kind, "source_task_id": source.task_id, "source_position": "tail"} if at_end else {})) from error
        await copy_record_images(session.record, source.session_id, session.session_id)
        self.register_runtime_session(session)
        result = {"success": True, "session_id": session.session_id, "reply": None,
                  **origin_summary(session), "tool_allowlist": allowed, "workspace_inherited": False,
                  "history_attachment_files_copied": False,
                  "history_attachment_notice": "历史附件仅保留原路径引用；新工作区为空，来源删除后原文件可能不可读",
                  "_fork_input": {"attachments": deepcopy(target.get("attachments"))}}
        if at_end:
            result["target_session_id"] = session.session_id
        if kind == "workflow" and getattr(self._workflow_manager, "_local_executor_identity", None) is not None:
            from src.agent.session_final_save import final_runtime_save
            await final_runtime_save(session, detach=lambda: self.detach_saved_runtime_session(
                session.session_id, expected_session=session, clear_events=False))
        return result
