"""从 session.py 移出的记录追加、诊断、标题和摘要。"""
from datetime import datetime, timezone

from langchain_core.messages import BaseMessage, SystemMessage

from src.agent.record_projection import merge_record_tail, model_record_entry, record_matches_prefix
from src.agent.session_catalog import display_title
from src.core.turn_inputs import is_turn_start_message


class SessionRecordMixin:
    # ============================================================
    # 消息序列化辅助（统一 record 追加逻辑）
    # ============================================================

    async def _append_to_record(self, msg: BaseMessage) -> dict | None:
        """
        将单条 LangChain 消息序列化为 record 条目并追加到 self.record。

        Args:
            msg: AIMessage / ToolMessage / HumanMessage 等
        Returns:
            追加的 record 条目 dict，SystemMessage 返回 None
        """
        if isinstance(msg, SystemMessage):
            return None

        with self._follow_up_state_lock:
            entry = self._checkpoint_record_entry(msg, checkpoint_projection=False)
            if entry.get("id"):
                existing = next((row for row in self.record if row.get("id") == entry["id"]), None)
                if existing is not None:
                    return existing
            else:
                entry["id"] = self._next_message_id()
            self.record.append(entry)

        # workflow 实时推送：通知 _on_record_append 回调
        if self._on_record_append and self.workflow_id and self.node_id:
            try:
                await self._on_record_append(entry)
            except Exception:
                self._logger.exception("_on_record_append 回调失败")

        return entry

    # ============================================================
    # Display 消息管理（仅存在于 record，不进入 lc_messages）
    # ============================================================

    async def _add_display_message(self, display_type: str, **extra_fields) -> dict:
        """
        在 record 末尾追加一条 display 消息。
        record 只增不减，display 消息作为时间线标记插入。

        Args:
            display_type: 类型标识 ("compression_divider", "plan_progress", ...)
            **extra_fields: 类型相关附加字段
        Returns:
            追加的消息 dict
        """
        self._msg_counter += 1
        marker = {
            "id": f"msg_{self._msg_counter:05d}",
            "type": display_type,
            **extra_fields,
        }
        self.record.append(marker)
        self.updated_at = datetime.now(timezone.utc).isoformat()
        await self.async_save()
        return marker

    def _remove_display_messages(self, display_type: str | None = None) -> int:
        """从 record 中移除指定类型（或全部）的 display 消息。返回移除数量。"""
        before = len(self.record)
        if display_type is None:
            self.record = [m for m in self.record if m.get("type") not in (
                "compression_divider", "plan_progress",
                "content_safety_warning", "content_safety_diagnostic",
                "recursion_limit_reached",
            )]
        else:
            self.record = [m for m in self.record if m.get("type") != display_type]
        return before - len(self.record)

    # ============================================================
    # Content Safety 诊断
    # ============================================================

    async def run_content_safety_diagnostic(self) -> dict:
        """在与普通生成相同的会话调用锁内运行内容安全诊断。"""
        async with self._invocation_scope():
            return await self._run_content_safety_diagnostic()

    async def _run_content_safety_diagnostic(self) -> dict:
        """
        运行内容安全诊断：通过二分排除法定位触发 Content Exists Risk 的具体消息。

        使用 self._safety_diagnostic_snapshot 中保存的完整消息快照，
        调用 ContentSafetyDiagnostic 逐子集测试，最后将诊断结果以
        display 消息追加到 record。

        Returns:
            诊断结果 dict，包含 triggered_by / steps 等字段
        """
        from src.agent.content_safety import ContentSafetyDiagnostic
        from src.core.llm_client import create_llm

        snapshot = self._safety_diagnostic_snapshot
        if not snapshot:
            return {
                "success": False,
                "message": "没有可用的消息快照，可能错误已过期或未触发 Content Exists Risk",
            }

        # 创建 LLM 实例用于诊断（与 session 使用相同模型配置）
        try:
            llm = create_llm()
        except Exception as e:
            return {
                "success": False,
                "message": f"无法创建 LLM 实例: {e}",
            }

        diagnostic = ContentSafetyDiagnostic(llm, snapshot)
        result = await diagnostic.diagnose()

        # 将诊断结果追加为 display 消息
        await self._add_display_message(
            "content_safety_diagnostic",
            diagnostic_result={
                "triggered_by": result.triggered_by,
                "identified_message_type": result.identified_message_type,
                "message_preview": result.message_preview,
                "summary": result.summary,
                "diagnostic_steps": result.diagnostic_steps,
            },
        )

        return {
            "success": True,
            "triggered_by": result.triggered_by,
            "summary": result.summary,
        }

    # ============================================================

    # System Prompt 管理

    # ============================================================



    def refresh_system_prompt(self, new_prompt: str) -> None:

        """刷新 system prompt（运行时动态更新，委托给 property setter）。"""

        self.system_prompt = new_prompt



    # ============================================================

    # 消息同步

    # ============================================================



    async def _sync_messages(
        self,
        final_messages: list[BaseMessage],
        skip_count: int = 0,
        new_start_index: int | None = None,
        record_start_index: int | None = None,
        first_input: dict | None = None,
    ) -> None:

        """
        同步消息：更新 lc_messages + 增量追加新消息到 record + 更新 context。

        仅在已保存条目与图输出前缀对应时按计数补尾，否则按图顺序修复本轮。
        """

        self.lc_messages = list(final_messages)

        # 找到最后一个 HumanMessage（本轮用户输入）
        if new_start_index is None:
            new_start_index = len(final_messages)
            for i in range(len(final_messages) - 1, -1, -1):
                if is_turn_start_message(final_messages[i]):
                    new_start_index = i + 1
                    break

        new_messages = final_messages[new_start_index:]
        if record_start_index is not None:
            existing = self.record[record_start_index:]
            comparable = [entry for entry in existing if model_record_entry(entry) or entry is first_input]
            canonical = [self._checkpoint_record_entry(msg, checkpoint_projection=False) for msg in new_messages
                         if not isinstance(msg, SystemMessage)]
            if first_input is not None and canonical and is_turn_start_message(new_messages[0]):
                model_input = new_messages[0]
                display_content = model_input.additional_kwargs.get("display_content", model_input.content)
                if first_input["content"] == display_content:
                    canonical[0] = first_input
            if len(comparable) == skip_count and record_matches_prefix(comparable, canonical):
                for message in new_messages[skip_count:]:
                    await self._append_to_record(message)
            else:
                with self._follow_up_state_lock:
                    tail = merge_record_tail(existing, canonical, self._next_message_id)
                    self.record = [*self.record[:record_start_index], *tail]
        else:
            for message in new_messages[skip_count:]:
                await self._append_to_record(message)

        # 更新 context 快照（OpenAI 标准格式）
        self._sync_context_snapshot()

        # 实时落盘：LLM 回复已写入 record 和 context
        self.updated_at = datetime.now(timezone.utc).isoformat()
        await self.async_save()

    # ============================================================

    # 原有数据方法（保持向后兼容）

    # ============================================================



    def _next_message_id(self) -> str:
        self._msg_counter += 1
        return f"msg_{self._msg_counter:05d}"

    async def add_message(self, role: str, content: str, **extra):
        """在 record 末尾追加一条消息（自动生成递增 ID），异步落盘。"""
        with self._follow_up_state_lock:
            message_id = extra.pop("id", None) or self._next_message_id()
            msg = {"id": message_id, "type": role, "content": content, **extra}
            self.record.append(msg)
            self.updated_at = datetime.now(timezone.utc).isoformat()
        await self.async_save()
        return msg



    def get_last_assistant_message(self) -> str:
        """返回最新一条 assistant 消息，不用更早的非空正文替代它。"""
        for msg in reversed(self.record):
            if msg.get("type") == "assistant":
                content = msg.get("content")
                return content if isinstance(content, str) else ""

        return ""



    @property
    def display_title(self) -> str:
        """See ``display_title`` in ``session_catalog``."""
        return display_title(self.custom_title, self.auto_title, self.task_description, self.record)

    @property
    def git_branch(self) -> str | None:
        """仅 workspace_mode == 'worktree' 时返回当前分支。"""
        from src.agent.session_catalog import compute_session_git_branch

        return compute_session_git_branch(self.workspace_mode, self.workspace_path, self.worktree)

    def get_summary(self) -> dict:

        msg_count = len([m for m in self.record if m.get("type") not in ("system_prompt", "compression_divider")])

        from src.core.user_input_manager import derived_session_status
        derived_status, derived_label = derived_session_status(self)
        summary = {

            "session_id": self.session_id,

            "type": self.session_type,

            "parent_id": self.parent_id,

            "status": derived_status,

            "task": self.display_title[:100],

            "message_count": msg_count,

            "created_at": self.created_at,

            "updated_at": self.updated_at,

            "last_message": self.get_last_assistant_message()[:200],

            "agent_type": self.agent_type,
            "runtime_scope": self.runtime_scope,
            "lifecycle_profile": self.lifecycle_profile,
            "resource_owner": self.resource_owner,
            "runtime_kind": self.runtime_kind,
            "origin_session_id": self.origin_session_id,
            "origin_depth": self.origin_depth,
            "project_id": self.project_id,
            "workspace_mode": self.workspace_mode,
            "git_branch": self.git_branch,

        }
        if derived_label is not None:
            summary["status_label"] = derived_label
        if self.external_session_id:
            summary["external_session_id"] = self.external_session_id
        from src.agent.checkpoint_branch_access import origin_summary, generic_branch_visible
        if generic_branch_visible(self):
            summary.update(origin_summary(self))
        else:
            summary["_checkpoint_restricted"] = True

        if self.workspace_path:

            summary["workspace_path"] = self.workspace_path

        if self.workflow_id:
            summary["workflow_id"] = self.workflow_id
        if self.task_id:
            summary["task_id"] = self.task_id
        if self.node_id:
            summary["node_id"] = self.node_id

        return summary
