"""从 session.py 移出的会话快照序列化和恢复。"""
import json
from copy import deepcopy

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from src.agent.input_receipt import unaccepted_input
from src.agent.session_checkpoint import parse_checkpoint_kind, parse_checkpoint_reference
from src.agent.session_history import stored_message_high_water
from src.agent.session_merge import steer_source_fields
from src.core.message_attachments import retain_message_attachments
from src.core.portable_model_history import assistant_replay_metadata
from src.core.turn_inputs import restore_user_message
from src.core.utils import _sanitize_tool_pairs

MAX_FAILED_TURNS = 20


def parse_failed_turns(raw: object) -> list[dict]:
    """Validate persisted failed_turns entries, dropping malformed ones."""
    if not isinstance(raw, list):
        return []
    parsed: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        failure_id = item.get("failure_id")
        content = item.get("content")
        if not (isinstance(failure_id, str) and failure_id and isinstance(content, str)):
            continue
        raw_after = item.get("after_message_id")
        after_message_id = raw_after if isinstance(raw_after, str) and raw_after else None
        raw_attachments = item.get("attachments")
        attachments = deepcopy(raw_attachments) if isinstance(raw_attachments, list) else []
        raw_steers = item.get("steers")
        steers: list[dict] = []
        if isinstance(raw_steers, list):
            for steer in raw_steers:
                if not isinstance(steer, dict):
                    continue
                steer_content = steer.get("content")
                if not isinstance(steer_content, str):
                    continue
                steer_msg_id = steer.get("message_id")
                steers.append({
                    "message_id": (
                        steer_msg_id
                        if isinstance(steer_msg_id, str) and steer_msg_id
                        else None
                    ),
                    "content": steer_content,
                    "attachments": (
                        deepcopy(steer["attachments"])
                        if isinstance(steer.get("attachments"), list)
                        else []
                    ),
                    **steer_source_fields(steer),
                })
        raw_error = item.get("error")
        error = None
        if isinstance(raw_error, dict):
            error = {
                "code": raw_error["code"] if isinstance(raw_error.get("code"), str) else None,
                "message": raw_error["message"] if isinstance(raw_error.get("message"), str) else None,
                "occurred_at": (
                    raw_error["occurred_at"]
                    if isinstance(raw_error.get("occurred_at"), str)
                    else None
                ),
            }
        raw_failed_at = item.get("failed_at")
        failed_at = raw_failed_at if isinstance(raw_failed_at, str) else ""
        parsed.append({
            "failure_id": failure_id,
            "after_message_id": after_message_id,
            "content": content,
            "attachments": attachments,
            "steers": steers,
            "error": error,
            "failed_at": failed_at,
            **({"agent_source": deepcopy(item["agent_source"])}
               if isinstance(item.get("agent_source"), dict) else {}),
        })
    return parsed[-MAX_FAILED_TURNS:]


MAX_TURN_FAILURES = 20


def parse_turn_failure_error(raw: object) -> dict | None:
    if not isinstance(raw, dict):
        return None
    code = raw.get("code")
    if not isinstance(code, str) or not code:
        return None
    message = raw.get("message")
    return {"code": code, "message": message if isinstance(message, str) else None}


def parse_turn_failures(raw: object) -> list[dict]:
    """Validate persisted turn_failures markers, dropping malformed ones."""
    if not isinstance(raw, list):
        return []
    parsed: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        failure_id = item.get("failure_id")
        message_id = item.get("message_id")
        if not (isinstance(failure_id, str) and failure_id and isinstance(message_id, str) and message_id):
            continue
        failed_at = item.get("failed_at")
        parsed.append({
            "failure_id": failure_id,
            "message_id": message_id,
            "error": parse_turn_failure_error(item.get("error")),
            "tool_started": item.get("tool_started") is True,
            "failed_at": failed_at if isinstance(failed_at, str) else "",
        })
    return parsed[-MAX_TURN_FAILURES:]


class SessionStateMixin:
    def to_dict(self) -> dict:
        with self._follow_up_state_lock:
            return self._to_dict_locked()

    def _to_dict_locked(self) -> dict:
        # 序列化 record（自有格式，完整历史）
        # 优化：不再逐字段 json.dumps 校验可序列化性（高并发时 CPU 开销显著），
        # 改为整体序列化时统一 try/except
        result = {

            "session_id": self.session_id,

            "storage_revision": self.storage_revision,

            "session_type": self.session_type,

            "parent_id": self.parent_id,

            "status": self.status,

            "task_description": self.task_description,

            "system_prompt": self.system_prompt,

            "agent_type": self.agent_type,

            "runtime_scope": self.runtime_scope,

            "lifecycle_profile": self.lifecycle_profile,

            "resource_owner": self.resource_owner,

            "external_ref": self.external_ref,

            "scope_hash": self.scope_hash,

            "model_id": self.model_id,

            "model_params": self.model_params,

            **({"disable_compression": True} if self.disable_compression else {}),

            "created_at": self.created_at,

            "updated_at": self.updated_at,

            "record": list(self.record),
            "context": dict(self.context),
            "message_id_high_water": self._msg_counter,
            **deepcopy(self._stored_follow_ups()),
            **({"rolled_back_turns": self.rolled_back_turns} if self.rolled_back_turns else {}),
            **({"forked_from": self.forked_from} if self.forked_from else {}),
            **({"custom_title": self.custom_title} if self.custom_title else {}),
            **({"auto_title": self.auto_title} if self.auto_title else {}),
            **({"origin_session_id": self.origin_session_id} if self.origin_session_id else {}),
            **({"origin_depth": self.origin_depth} if self.origin_depth else {}),
            **({"project_id": self.project_id} if self.project_id else {}),
            **({"workspace_mode": self.workspace_mode} if self.workspace_mode else {}),
            **({"worktree": dict(self.worktree)} if self.worktree else {}),
            **({"pending_input": deepcopy(self.pending_input)} if self.pending_input is not None else {}),
            **({"awaiting_reply": True} if self.awaiting_reply else {}),
            **({"task_plan": deepcopy(self.task_plan)} if self.task_plan else {}),
            **({"proposals": deepcopy(self.proposals)} if self.proposals else {}),

        }

        if self.token_usage:
            result["token_usage"] = self.token_usage
        if self.runtime_kind != "native":
            result["runtime_kind"] = self.runtime_kind
            if self.runtime_terminated:
                result["runtime_terminated"] = True
            if self.delegate_append_prompt is not None:
                result["delegate_append_prompt"] = self.delegate_append_prompt
            if self.runtime_label:
                result["runtime_label"] = self.runtime_label
            if self.runtime_has_history:
                result["runtime_has_history"] = True
        if self.execution_target != "local":
            result["execution_target"] = self.execution_target
        if self.external_session_id:
            result["external_session_id"] = self.external_session_id

        if self.last_error:
            result["last_error"] = self.last_error

        if self.failed_turn:
            result["failed_turn"] = self.failed_turn
            if self.failed_turn.get("steers") and self._failed_steer_follow_up_ids:
                result["failed_steer_follow_up_ids"] = self._failed_steer_follow_up_ids

        if self.failed_turns:
            result["failed_turns"] = deepcopy(self.failed_turns)

        if self.turn_failures:
            result["turn_failures"] = deepcopy(self.turn_failures)

        if self.held_messages:
            result["held_messages"] = deepcopy(self.held_messages)
        if self.merged_taken:
            result["merged_taken"] = deepcopy(self.merged_taken)

        if self.pending_tool_resolutions:
            result["pending_tool_resolutions"] = self.pending_tool_resolutions
            result["pending_tool_remaining_rounds"] = self.pending_tool_remaining_rounds
        if self.session_checkpoint:
            result["session_checkpoint"] = deepcopy(self.session_checkpoint)
        checkpoint_kind = parse_checkpoint_kind(self._checkpoint_kind)
        if checkpoint_kind is not None:
            result["session_checkpoint_kind"] = checkpoint_kind

        # 持久化累计 token 使用数据（按 model_id 分组）
        if self._token_usage_cumulative:
            result["token_usage_cumulative"] = self._token_usage_cumulative

        if self._token_usage_calls:
            result["token_usage_calls"] = self._token_usage_calls

        if self.workspace_path:

            result["workspace_path"] = self.workspace_path

        # Workflow 字段：workflow session 恢复后需要保留这些信息
        if self.workflow_id:
            result["workflow_id"] = self.workflow_id
        if self.task_id:
            result["task_id"] = self.task_id
        if self.node_id:
            result["node_id"] = self.node_id

        return result



    @classmethod
    def from_dict(cls, data: dict) -> "AgentSession":

        session = cls(
            session_type=data.get("session_type", "sub"),
            parent_id=data.get("parent_id"),
            task_description=data.get("task_description", ""),
            system_prompt=data.get("system_prompt", ""),
            session_id=data.get("session_id"),
            agent_type=data.get("agent_type", "default"),
            workspace_path=data.get("workspace_path"),
            workflow_id=data.get("workflow_id"),
            task_id=data.get("task_id"),
            runtime_scope=data.get("runtime_scope"),
            model_params=data.get("model_params"),
            lifecycle_profile=data.get("lifecycle_profile", "task"),
            resource_owner=data.get("resource_owner", ""),
            external_ref=data.get("external_ref", ""),
            scope_hash=data.get("scope_hash", ""),
        )
        session.node_id = data.get("node_id", "")
        from src.cli_agent.capabilities import normalize_runtime_kind
        session.runtime_kind = normalize_runtime_kind(data.get("runtime_kind"))
        session.execution_target = data.get("execution_target") or "local"
        if session.runtime_kind != "native":
            session.runtime_terminated = data.get("runtime_terminated") is True
            session._termination_requested = session.runtime_terminated
            append_prompt = data.get("delegate_append_prompt")
            session.delegate_append_prompt = append_prompt if isinstance(append_prompt, str) else None
        runtime_label = data.get("runtime_label")
        session.runtime_label = runtime_label if isinstance(runtime_label, str) else None
        external_session_id = data.get("external_session_id")
        session.external_session_id = external_session_id if isinstance(external_session_id, str) and external_session_id else None
        from src.session_index.journal import storage_revision
        session.storage_revision = storage_revision(data)
        session.session_checkpoint = parse_checkpoint_reference(data.get("session_checkpoint"), session.session_id)
        if (session.session_checkpoint is None and isinstance(data.get("session_checkpoint"), dict)
                and any(key in data["session_checkpoint"] for key in ("origin", "independent_history", "branches"))):
            # Retain corrupt access metadata for fail-closed validation.
            session.session_checkpoint = deepcopy(data["session_checkpoint"])
        session._checkpoint_kind = parse_checkpoint_kind(data.get("session_checkpoint_kind"))
        session.model_id = data.get("model_id")
        session.disable_compression = data.get("disable_compression") is True

        session.status = data.get("status", "completed")
        raw_pending = data.get("pending_tool_resolutions")
        if isinstance(raw_pending, dict):
            session.pending_tool_resolutions = {
                str(tool_call_id): dict(value)
                for tool_call_id, value in raw_pending.items()
                if isinstance(tool_call_id, str)
                and tool_call_id
                and isinstance(value, dict)
            }
        raw_remaining = data.get("pending_tool_remaining_rounds")
        if isinstance(raw_remaining, int):
            session.pending_tool_remaining_rounds = raw_remaining
        session.created_at = data.get("created_at", session.created_at)
        session.updated_at = data.get("updated_at", session.updated_at)

        # 恢复 token 监控数据
        session.token_usage = data.get("token_usage")
        from src.session_runtime.errors import quota_reset_fields
        raw_last_error = data.get("last_error")
        if isinstance(raw_last_error, dict):
            code = raw_last_error.get("code")
            message = raw_last_error.get("message")
            occurred_at = raw_last_error.get("occurred_at")
            if all(
                isinstance(value, str) and value
                for value in (code, message, occurred_at)
            ):
                last_error = {
                    "code": code,
                    "message": message,
                    "occurred_at": occurred_at,
                }
                provider_error_code = raw_last_error.get("provider_error_code")
                if isinstance(provider_error_code, str):
                    from src.core.provider_errors import PUBLIC_PROVIDER_ERROR_CODES

                    if provider_error_code in PUBLIC_PROVIDER_ERROR_CODES:
                        last_error["provider_error_code"] = provider_error_code
                session.last_error = {**last_error, **quota_reset_fields(raw_last_error)}
        raw_failed_turn = data.get("failed_turn")
        if isinstance(raw_failed_turn, dict):
            failure_id = raw_failed_turn.get("failure_id")
            content = raw_failed_turn.get("content")
            retryable = raw_failed_turn.get("retryable")
            tool_started = raw_failed_turn.get("tool_started")
            attempt_count = raw_failed_turn.get("attempt_count")
            if (
                isinstance(failure_id, str)
                and failure_id
                and isinstance(content, str)
                and isinstance(retryable, bool)
                and isinstance(tool_started, bool)
                and isinstance(attempt_count, int)
                and attempt_count >= 1
            ):
                raw_attachments = raw_failed_turn.get("attachments", [])
                attachments = retain_message_attachments(raw_attachments)
                raw_failed_error = raw_failed_turn.get("error")
                failed_error = None
                if isinstance(raw_failed_error, dict):
                    failed_error_code = raw_failed_error.get("code")
                    failed_error_message = raw_failed_error.get("message")
                    failed_error_at = raw_failed_error.get("occurred_at")
                    if all(
                        isinstance(value, str) and value
                        for value in (
                            failed_error_code,
                            failed_error_message,
                            failed_error_at,
                        )
                    ):
                        failed_error = {
                            "code": failed_error_code,
                            "message": failed_error_message,
                            "occurred_at": failed_error_at,
                            **quota_reset_fields(raw_failed_error),
                        }
                        from src.core.provider_errors import PUBLIC_PROVIDER_ERROR_CODES
                        provider_code = raw_failed_error.get("provider_error_code")
                        if isinstance(provider_code, str) and provider_code in PUBLIC_PROVIDER_ERROR_CODES:
                            failed_error["provider_error_code"] = provider_code
                session.failed_turn = {
                    "failure_id": failure_id,
                    "content": content,
                    "attachments": attachments,
                    "source": str(raw_failed_turn.get("source") or "human"),
                    "source_name": str(raw_failed_turn.get("source_name") or ""),
                    "max_rounds": raw_failed_turn.get("max_rounds")
                    if isinstance(raw_failed_turn.get("max_rounds"), int)
                    else None,
                    "retryable": retryable,
                    "retry_block_reason": raw_failed_turn.get("retry_block_reason")
                    if isinstance(raw_failed_turn.get("retry_block_reason"), str)
                    else None,
                    "tool_started": tool_started,
                    "attempt_count": attempt_count,
                    "model_id": raw_failed_turn.get("model_id")
                    if isinstance(raw_failed_turn.get("model_id"), str)
                    else None,
                    "error": failed_error or deepcopy(session.last_error),
                    **({"agent_source": deepcopy(raw_failed_turn["agent_source"])}
                       if isinstance(raw_failed_turn.get("agent_source"), dict) else {}),
                }
                raw_steers = raw_failed_turn.get("steers")
                if isinstance(raw_steers, list):
                    steers = [
                        {"message_id": item["message_id"], "content": item["content"],
                         "attachments": deepcopy(item["attachments"]) if isinstance(item.get("attachments"), list) else [],
                         **steer_source_fields(item)}
                        for item in raw_steers if isinstance(item, dict)
                        and isinstance(item.get("message_id"), str) and isinstance(item.get("content"), str)
                    ]
                    if steers:
                        session.failed_turn["steers"] = steers
                        ids = data.get("failed_steer_follow_up_ids")
                        if isinstance(ids, dict):
                            session._failed_steer_follow_up_ids = {
                                row["message_id"]: ids[row["message_id"]]
                                for row in steers if isinstance(ids.get(row["message_id"]), str)
                            }
                if session.runtime_kind != "native":
                    from src.session_runtime.host import provider_turn_metadata
                    session.failed_turn.update(provider_turn_metadata(raw_failed_turn))
        session.failed_turns = parse_failed_turns(data.get("failed_turns"))
        session.turn_failures = parse_turn_failures(data.get("turn_failures"))
        from src.agent.session_held import parse_held_messages
        session.held_messages = parse_held_messages(data.get("held_messages"))
        session._load_merged(data)
        session._llm_call_count = session.token_usage.get("llm_call_count", 0) if session.token_usage else 0
        # 恢复累计 token 数据（从磁盘恢复的 dict key 可能是 str，需要确保 int 类型）
        raw_cumulative = data.get("token_usage_cumulative", {})
        if isinstance(raw_cumulative, dict):
            session._token_usage_cumulative = {
                model_key: {k: int(v) for k, v in model_data.items()}
                for model_key, model_data in raw_cumulative.items()
                if isinstance(model_data, dict)
            }

        raw_calls = data.get("token_usage_calls", [])
        if isinstance(raw_calls, list):
            session._token_usage_calls = [
                dict(item) for item in raw_calls if isinstance(item, dict)
            ]
        if session._token_usage_calls:
            call_indexes: list[int] = []
            for item in session._token_usage_calls:
                try:
                    call_indexes.append(int(item.get("call_index", 0) or 0))
                except (TypeError, ValueError):
                    continue
            session._llm_call_count = max(
                session._llm_call_count,
                max(call_indexes, default=0),
            )

        # 加载 record（新格式）或 messages（旧格式兼容）
        if "record" in data:
            session.record = data["record"]
        else:
            old_messages = data.get("messages", [])
            session.record = []
            for msg in old_messages:
                role = msg.get("role", "")
                if msg.get("display"):
                    entry = {"id": f"msg_{session._msg_counter + 1:05d}", "type": msg["display"]}
                    if msg.get("compression_event"):
                        entry["event"] = msg["compression_event"]
                    if msg.get("strategy"):
                        entry["strategy"] = msg["strategy"]
                    session._msg_counter += 1
                elif role == "system":
                    if session._msg_counter == 0 and not session.record:
                        continue
                else:
                    session._msg_counter += 1
                    entry = {"id": f"msg_{session._msg_counter:05d}", "type": role}
                    if msg.get("content"):
                        entry["content"] = msg["content"]
                    if msg.get("name"):
                        entry["name"] = msg["name"]
                    if msg.get("source"):
                        entry["source"] = msg["source"]
                    if "input_receipt" in msg:
                        entry["input_receipt"] = deepcopy(msg["input_receipt"])
                    if msg.get("reasoning_content"):
                        entry["reasoning_content"] = msg["reasoning_content"]
                    if msg.get("tool_calls"):
                        entry["tool_calls"] = msg["tool_calls"]
                    if msg.get("tool_call_id"):
                        entry["tool_call_id"] = msg["tool_call_id"]
                    if msg.get("status"):
                        entry["status"] = msg["status"]
                    if msg.get("tool_status"):
                        entry["tool_status"] = msg["tool_status"]
                session.record.append(entry)

        session._load_follow_ups(data)
        session._msg_counter = max(session._msg_counter, stored_message_high_water(data))
        archive = data.get("rolled_back_turns")
        if isinstance(archive, list):
            session.rolled_back_turns = archive
        from src.storage_retention.units import SAFE_ID_PATTERN
        forked_from = data.get("forked_from")
        if isinstance(forked_from, dict):
            source_id, message_id = forked_from.get("session_id"), forked_from.get("message_id")
            if (isinstance(source_id, str) and SAFE_ID_PATTERN.fullmatch(source_id)
                    and isinstance(message_id, str) and message_id):
                session.forked_from = {"session_id": source_id, "message_id": message_id}
        custom_title = data.get("custom_title")
        session.custom_title = custom_title if isinstance(custom_title, str) and custom_title else None
        auto_title = data.get("auto_title")
        session.auto_title = auto_title if isinstance(auto_title, str) and auto_title else None
        raw_origin_id = data.get("origin_session_id")
        session.origin_session_id = raw_origin_id if isinstance(raw_origin_id, str) and raw_origin_id else None
        raw_origin_depth = data.get("origin_depth")
        session.origin_depth = (
            raw_origin_depth
            if isinstance(raw_origin_depth, int) and not isinstance(raw_origin_depth, bool) and raw_origin_depth >= 0
            else 0
        )
        raw_project_id = data.get("project_id")
        session.project_id = raw_project_id if isinstance(raw_project_id, str) and raw_project_id else None
        raw_workspace_mode = data.get("workspace_mode")
        session.workspace_mode = raw_workspace_mode if raw_workspace_mode in {"shared", "worktree"} else None
        from src.agent.session_catalog import normalize_worktree_data
        session.worktree = normalize_worktree_data(data.get("worktree"))
        from src.core.user_input_manager import parse_pending_input
        from src.agent.session_proposals import parse_proposals, parse_task_plan
        session.pending_input = parse_pending_input(data.get("pending_input"))
        session.awaiting_reply = data.get("awaiting_reply") is True
        session.task_plan = parse_task_plan(data.get("task_plan"))
        session.proposals = parse_proposals(data.get("proposals"))

        # 优先从 record 重建完整 lc_messages（record 永不压缩，是最可靠的数据源）
        # 只有 record 不可用时才降级到 context.messages
        if session.runtime_kind != "native":
            # 委托会话的记录只用于显示，模型历史由外部运行时持有。
            from src.session_runtime.availability import legacy_context_has_history
            session.runtime_has_history = legacy_context_has_history(data)
            session.lc_messages = []
            session.context = {"messages": []}
        elif "record" in data and data["record"]:
            session.context = {"messages": []}
            session._restore_lc_from_record()
        elif "context" in data and data["context"].get("messages"):
            session.context = data["context"]
            session._restore_lc_from_context()
        else:
            session.context = {"messages": []}

        return session

    def _restore_lc_from_context(self) -> None:
        """从 context.messages 恢复 lc_messages（OpenAI 标准格式）。

        向后兼容：旧磁盘 session 的 context.messages 可能不含 system role 条目，
        此时从 self.system_prompt 补回 SystemMessage 到 lc_messages[0]。
        """
        self.lc_messages = []
        for m in self.context.get("messages", []):
            if unaccepted_input(m):
                continue
            role = m.get("role", "")
            content = m.get("content", "")
            if role == "system":
                self.lc_messages.append(SystemMessage(content=content))
            elif role == "user":
                self.lc_messages.append(restore_user_message(m, content))
            elif role == "assistant":
                entry = AIMessage(content=content)
                if m.get("name"):
                    entry.name = m["name"]
                if m.get("tool_calls"):
                    entry.tool_calls = [
                        {"id": tc.get("id", ""), "name": tc["function"]["name"],
                         "args": json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]}
                        for tc in m["tool_calls"]
                    ]
                self.lc_messages.append(entry)
            elif role == "tool":
                raw_status = m.get("tool_status") or m.get("status") or "success"
                self.lc_messages.append(ToolMessage(
                    content=content,
                    tool_call_id=m.get("tool_call_id", ""),
                    status="error" if raw_status in {"error", "failed", "cancelled"} else "success",
                    additional_kwargs={"tool_status": raw_status},
                ))

        # 向后兼容：旧磁盘 session 的 context.messages 可能不含 system 条目
        if self.system_prompt:
            if not (self.lc_messages and isinstance(self.lc_messages[0], SystemMessage)):
                self.lc_messages.insert(0, SystemMessage(content=self.system_prompt))

        # [持久化层] 从磁盘恢复时清理不完整的 tool_calls/tool 配对
        if not self.pending_tool_resolutions:
            self.lc_messages = _sanitize_tool_pairs(self.lc_messages)

    def _restore_lc_from_record(self, *, record_offset: int = 0, message_offset: int = 0) -> None:
        """重建入模历史，或在已准备好的入模前缀后重建当前轮次。"""
        self.lc_messages = self.lc_messages[:message_offset]
        if message_offset == 0 and self.system_prompt:
            self.lc_messages.append(SystemMessage(content=self.system_prompt))
        for msg in self.record[record_offset:]:
            if unaccepted_input(msg):
                continue
            msg_type = msg.get("type", "")
            if msg_type in (
                "system_prompt", "compression_divider", "plan_progress",
                "content_safety_warning", "content_safety_diagnostic",
                "recursion_limit_reached",
            ):
                continue
            content = msg.get("content_blocks", msg.get("content", ""))
            if msg_type == "user":
                self.lc_messages.append(restore_user_message(msg, content))
            elif msg_type == "assistant":
                entry = AIMessage(content=content, additional_kwargs=assistant_replay_metadata(msg))
                if msg.get("name"):
                    entry.name = msg["name"]
                if msg.get("tool_calls"):
                    entry.tool_calls = [
                        {"id": tc.get("id", ""), "name": tc["function"]["name"],
                         "args": json.loads(tc["function"]["arguments"]) if isinstance(tc["function"]["arguments"], str) else tc["function"]["arguments"]}
                        for tc in msg["tool_calls"]
                    ]
                self.lc_messages.append(entry)
            elif msg_type == "tool":
                raw_status = msg.get("tool_status") or msg.get("status") or "success"
                self.lc_messages.append(ToolMessage(
                    content=content,
                    tool_call_id=msg.get("tool_call_id", ""),
                    status="error" if raw_status in {"error", "failed", "cancelled"} else "success",
                    additional_kwargs={"tool_status": raw_status},
                ))

        # 修复 record 中可能存在的悬挂 tool_calls（服务异常中断导致）
        if not self.pending_tool_resolutions:
            self.lc_messages = _sanitize_tool_pairs(self.lc_messages)

    def __repr__(self):

        return (

            f"<AgentSession id={self.session_id} type={self.session_type} "

            f"agent_type={self.agent_type} status={self.status} msgs={len(self.record)}>"

        )

