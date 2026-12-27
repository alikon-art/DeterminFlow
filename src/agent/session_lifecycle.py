"""SessionManager 的驻留、查询与销毁生命周期实现。"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from src.agent.session import AgentSession
from src.agent.session_follow_ups import FOLLOW_UP_EVENTS
from src.agent.session_rehydration import (
    SessionRehydrationMixin,
    _HISTORICAL_CONVERSATION_PROFILE,
)
from src.agent.session_catalog import SessionMetadata
from src.agent.session_catalog_hydration import hydrate_session_catalog
from src.config import SESSIONS_DIR, WORKFLOWS_DIR
from src.agent.session_lifecycle_operations import SessionLifecycleOperationsMixin

logger = logging.getLogger(__name__)

_ACTIVE_SUB_STATUSES = {"running", "streaming"}
_SUB_TERMINAL_STATUSES = {"completed", "error", "stopped", "cancelled"}
_SUB_RESULT_MAX_CHARS = 20_000
def _try_emit_event(event: dict) -> None:
    try:
        from src.web.event_bus import event_bus

        loop = asyncio.get_running_loop()
        loop.create_task(event_bus.emit_event(event))
    except RuntimeError:
        logger.debug("无法发送事件：无运行中的事件循环")
    except Exception:
        logger.debug("事件推送失败", exc_info=True)


class SessionLifecycleMixin(SessionLifecycleOperationsMixin, SessionRehydrationMixin):
    """把历史目录与热运行时分离，并管理可靠释放边界。"""

    sessions: dict[str, AgentSession]
    _storage_hold: set[str]
    _cold_cache_max_entries: int
    _workspace_manager: Any
    _runtime_attach_locks: Any
    _runtime_shutting_down: bool


    def get_session(self, session_id: str) -> AgentSession | None:
        if session_id in self._storage_hold:
            # Its files are being moved by storage retention; it is not loaded again meanwhile.
            return None
        session = self.sessions.get(session_id)
        if session is not None:
            session.schedule_follow_up_reconciliation(deferred_only=True)
            if session_id in self._cold_session_lru:
                self._cold_session_lru.move_to_end(session_id)
            return session
        # A miss may be a row the index hid behind a transient intent; one
        # single-file refresh settles it before the session is declared absent.
        if self._session_catalog.get(session_id) is None and not self._session_catalog.refresh(
            SESSIONS_DIR, session_id
        ):
            return None
        session = AgentSession.load(session_id)
        if session is None:
            return None
        self._normalize_loaded_status(session)
        session._checkpoint_receipt_external_read = bool(
            session.runtime_scope == "workflow" and (
                self._preserve_external_workflow_runtime
                or getattr(getattr(self, "_workflow_manager", None), "_execution_delegate", None) is not None
            )
        )
        session._default_event_callback = self._make_event_callback(session_id)
        self.sessions[session_id] = session
        session._checkpoint_manager = self
        from src.agent.session import _persistence_manager

        _persistence_manager.register(session)
        self._session_catalog.upsert_session(session)
        from src.agent.checkpoint_branch_access import generic_branch_visible
        if not generic_branch_visible(session):
            from src.web.event_bus import event_bus
            event_bus.protect_history_session(session.session_id)
        self._cold_session_lru[session_id] = None
        session.schedule_follow_up_reconciliation(deferred_only=True)
        self._evict_cold_sessions()
        return session

    def refresh_external_session(self, session_id: str) -> bool:
        """Invalidate a cold read replica and refresh its single catalog entry.

        Hot runtime Sessions are never displaced; this is only for Sessions whose
        authoritative writer lives in another local process.
        """
        if session_id in self.sessions and session_id not in self._cold_session_lru:
            return False
        cached = self.sessions.get(session_id)
        if cached is not None and (cached.compiled_graph is not None or cached._invocation_active):
            return False
        if cached is not None and cached._save_dirty:
            logger.warning("拒绝刷新仍有未落盘修改的冷 Session: %s", session_id)
            return False
        if not self._detach_runtime_registries(session_id, expected_session=cached):
            return False
        return self._session_catalog.refresh(SESSIONS_DIR, session_id)


    def _normalize_loaded_status(self, session: AgentSession) -> None:
        session._mark_loaded_follow_ups()
        from src.core.user_input_manager import resolve_user_input_manager
        resolve_user_input_manager(session, self).normalize_session_on_load(session)
        if (
            getattr(session, "lifecycle_profile", "task") == _HISTORICAL_CONVERSATION_PROFILE
            and session.status in {"running", "streaming"}
        ):
            session.status = "completed"
            return
        if (
            getattr(self, "_preserve_external_workflow_runtime", False)
            and session.runtime_scope == "workflow"
        ):
            return
        if session.session_type == "main" and session.status == "streaming":
            session.status = "running"
        elif session.session_type == "sub" and session.status in {"running", "streaming"}:
            session.status = "error"


    def _refresh_unloaded_main_catalog_entries(self) -> None:
        """从索引回填、尚未读取扩展字段的交互主会话条目，使用前按文件刷新。"""
        for metadata in list(self._session_catalog.values()):
            if (
                metadata.session_type == "main"
                and metadata.runtime_scope == "interactive"
                and not metadata.model_fields_loaded
                and metadata.session_id not in self.sessions
            ):
                self._session_catalog.refresh(SESSIONS_DIR, metadata.session_id)

    def _get_session_metadata(self, session_id: str):
        metadata = self._session_catalog.get(session_id)
        if metadata is None or not metadata.model_fields_loaded:
            self._session_catalog.refresh(SESSIONS_DIR, session_id)
            metadata = self._session_catalog.get(session_id)
        return metadata


    def _make_event_callback(self, session_id: str):
        """为 Session 创建统一的 Chat/Event 流回调。"""
        async def callback(event: dict):
            from src.web.event_bus import event_bus

            session = self.sessions.get(session_id)
            if session is not None:
                from src.agent.checkpoint_branch_access import generic_branch_visible
                if not generic_branch_visible(session):
                    return
            event["session_id"] = session_id
            event_type = event.get("type", "")
            if event_type in {"stream_start", "stream_end", "error"}:
                self._signal_session_update(session_id)
            if event_type == "stream_end" and session:
                from src.agent.invocation_events import forward_stream_end
                await forward_stream_end(event_bus, session_id, session, event)
                return
            if event_type in FOLLOW_UP_EVENTS or event_type in (
                "stream_start", "stream_end", "token", "reasoning_token",
                "tool_call_delta", "error", "tool_start", "tool_end", "llm_usage", "input_receipt",
            ):
                await event_bus.emit_chat(event)
            if event_type == "stream_start":
                await event_bus.emit_event({
                    "type": "session_update",
                    "action": "status_changed",
                    "session_id": session_id,
                    "status": "streaming",
                })
            elif event_type == "error" and event.get("terminal") is not False:
                await event_bus.emit_event({
                    "type": "session_update",
                    "action": "status_changed",
                    "session_id": session_id,
                    "status": session.status if session else "error",
                })
        return callback

    @staticmethod
    def _sub_wait_state(summary: dict, *, task_active: bool) -> tuple[bool, bool]:
        status = str(summary.get("status") or "")
        terminal = status in _SUB_TERMINAL_STATUSES
        attention_required = (
            status in {"waiting", "awaiting_input"}
            or (status in _ACTIVE_SUB_STATUSES and not task_active)
        )
        return terminal, attention_required

    def _attach_sub_result(self, summary: dict) -> dict:
        session = self.get_session(summary["session_id"])
        if session is None:
            return summary
        output = session.get_last_assistant_message()
        if not output:
            return summary
        enriched = dict(summary)
        enriched["final_output"] = output[:_SUB_RESULT_MAX_CHARS]
        enriched["final_output_truncated"] = len(output) > _SUB_RESULT_MAX_CHARS
        return enriched


    async def stop_session(
        self,
        session_id: str,
        *,
        caller_session_id: str | None = None,
    ) -> dict:
        """只停止目标会话当前这一轮并清空其待消费 inbox，会话保留可继续续接（方案 3.4）。"""
        if not session_id:
            return {"success": False, "code": "session_required", "message": "请指定要停止的会话 ID"}

        session = self.sessions.get(session_id)
        metadata = self._get_session_metadata(session_id) if session is None else None
        target_info = session or metadata
        if target_info is None:
            return {"success": False, "message": f"未找到会话 {session_id}"}

        if caller_session_id:
            is_own_sub = (
                getattr(target_info, "session_type", None) == "sub"
                and getattr(target_info, "parent_id", None) == caller_session_id
            )
            is_own_originated = getattr(target_info, "origin_session_id", None) == caller_session_id
            if not (is_own_sub or is_own_originated):
                return {
                    "success": False,
                    "code": "permission_denied",
                    "message": f"无权停止会话 {session_id}，只能停止自己的子代理或自己直接发起的会话",
                }

        if session is None:
            return {
                "success": True,
                "session_id": session_id,
                "status": getattr(metadata, "status", "completed"),
                "cleared_inbox_count": 0,
                "turn_state": "idle",
                "message": f"会话 {session_id} 当前未在内存中执行",
            }

        if session.runtime_kind != "native":
            host = getattr(session, "_delegate_host", None)
            if host is None:
                return {
                    "success": False,
                    "code": "runtime_unavailable",
                    "message": f"会话 {session_id} 的 CLI 运行时尚未挂接，无法停止本轮",
                }
            if not getattr(host, "interruptible", False):
                return {
                    "success": False,
                    "code": "interrupt_not_supported",
                    "message": f"会话 {session_id} 的 CLI 运行时不支持中断本轮",
                }

        # 下一轮会换新的结果对象，所以等待之前先取本轮的引用。
        turn_outcome = session._turn_outcome if session.invocation_active else None
        from src.agent.session_message import next_message_seq
        stop_seq = next_message_seq()
        cleared = session.clear_pending_inbox()
        await session.abort()
        if session.invocation_active:
            try:
                await asyncio.wait_for(session.wait_invocation_complete(), timeout=5.0)
            except asyncio.TimeoutError:
                return {
                    "success": False,
                    "code": "stop_timeout",
                    "message": f"会话 {session_id} 未能在超时内停止本轮",
                }

        sub_task = self._sub_tasks.get(session_id)
        if sub_task is not None and sub_task is not asyncio.current_task() and not sub_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(sub_task), timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                pass

        # 本轮取走又退回的消息不能在清空之后重新出现。留存的不动。
        cleared += session.discard_returned_inbox(stop_seq)
        session._abort_requested = False
        if session.status in {"error", "streaming"} and not session.termination_requested:
            session.status = "running" if session.session_type == "main" else "completed"
        session.updated_at = datetime.now(timezone.utc).isoformat()
        await session.async_save()
        self._session_catalog.upsert_session(session)
        self._signal_session_update(session_id)
        _try_emit_event({
            "type": "session_update",
            "action": "status_changed",
            "session_id": session_id,
            "status": session.status,
        })
        return {
            "success": True,
            "session_id": session_id,
            "status": session.status,
            "cleared_inbox_count": cleared,
            "turn_state": (
                "idle" if turn_outcome is None
                else "rolled_back" if turn_outcome["rolled_back"] else "kept"
            ),
            "message": f"已停止会话 {session_id} 本轮执行，会话已保留，可通过 send_message 续接",
        }


    async def kill_session(self, session_id: str) -> dict:
        session = self.sessions.get(session_id)
        if not session:
            return {"success": False, "message": f"未找到会话 {session_id}"}
        if (
            getattr(self, "_preserve_external_workflow_runtime", False)
            and session.runtime_scope == "workflow"
            and session.workflow_id
            and session.task_id
            and self._workflow_manager is not None
        ):
            return await self._workflow_manager.stop_task(
                session.workflow_id,
                session.task_id,
            )
        delegated = session.runtime_kind != "native"
        if (session.status not in {"running", "waiting", "completed", "streaming"}
                and not (delegated and session.runtime_terminated)):
            return {
                "success": False,
                "message": f"子会话 {session_id} 当前状态为 {session.status}，无法终止",
            }
        if delegated:
            session.runtime_terminated = True
            session.request_termination()
            await session.stop_consumer()
        elif not await session.cancel_active_invocation(timeout=5.0):
            return {"success": False, "message": f"会话 {session_id} 仍在停止中，请稍后重试"}
        task = self._sub_tasks.get(session_id)
        if task and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        session.status = "error"
        if delegated:
            from src.session_runtime.deactivation import persist_delegate_termination

            if not await persist_delegate_termination(session):
                return {"success": False, "message": f"会话 {session_id} 的终止标记保存失败，请重试终止"}
            self._session_catalog.upsert_session(session)
        from src.web.event_bus import event_bus

        await event_bus.emit_chat({
            "type": "error",
            "message": f"会话 {session_id} 已被终止",
            "session_id": session_id,
            "terminal": True,
        })
        if not delegated:
            session.updated_at = datetime.now(timezone.utc).isoformat()
            await session.async_save()
        self._signal_session_update(session_id)
        logger.info("Sub session %s 已被终止", session_id)
        _try_emit_event({
            "type": "session_update",
            "action": "killed",
            "session_id": session_id,
            "status": "error",
        })
        return {"success": True, "message": f"子会话 {session_id} 已终止"}


    async def _delete_session_record(
        self,
        session_id: str,
        *,
        cancel_active: bool,
    ) -> dict:
        session = self.get_session(session_id)
        if not session:
            return {"success": True, "session_id": session_id}
        if not cancel_active and (
            session.status == "streaming"
            or session.invocation_active
            or session._invoke_lock.locked()
        ):
            return {
                "success": False,
                "message": "会话正在生成中，请先终止后再删除",
            }

        session.request_termination()
        task = self._sub_tasks.get(session_id)
        if task and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        self._sub_tasks.pop(session_id, None)

        if cancel_active and not await session.cancel_active_invocation(timeout=5.0):
            return {
                "success": False,
                "message": f"会话 {session_id} 未能在超时内停止",
            }
        await session.stop_consumer()

        from src.terminal.manager import terminal_manager

        if terminal_manager.owns_terminals(session_id):
            from src.terminal.session import TerminalError

            # Tree deletion visits descendants before their root.
            try:
                if session.session_type != "main":
                    await self._stop_remaining_terminal_callers(session_id)
                await terminal_manager.close_root(session_id)
            except TerminalError as error:
                return {"success": False, "message": str(error)}
        if session.runtime_kind.startswith("cli_"):
            from src.session_runtime.launch import remove_launch_directory
            await asyncio.to_thread(remove_launch_directory, session_id)


        await session.wait_for_history_write()
        await session.delete_checkpoint()
        from src.core.tool_images import remove_session_images
        await asyncio.to_thread(remove_session_images, session_id)
        if self._workspace_manager and session.session_type == "sub":
            self._workspace_manager.cleanup_workspace(session_id)
        try:
            import src.config as cfg
            from src.core.execution.resolver import execution_environment_for_session

            environment = execution_environment_for_session(session)
            await environment.remove_worktree(cfg.DATA_DIR / "worktrees", session_id)
        except Exception:
            logger.warning("清理会话 %s 的 worktree 失败", session_id, exc_info=True)
        from src.agent.session import _persistence_manager
        from src.session_index.sync import remove_source

        _persistence_manager.unregister(session_id)
        # Remove the file (and its index row) while the hot object is still
        # registered: a concurrent get_session must not re-read it after the
        # catalog entry is gone and resurrect the session.
        await asyncio.to_thread(
            remove_source, "session", SESSIONS_DIR / f"{session_id}.json", data_dir=SESSIONS_DIR.parent,
        )
        self.sessions.pop(session_id, None)
        self._cold_session_lru.pop(session_id, None)
        self._session_catalog.remove(session_id)
        self.session_pins().discard([session_id])
        self._signal_session_update(session_id)
        from src.web.event_bus import event_bus

        await event_bus.emit_chat({
            "type": "error",
            "message": f"会话 {session_id} 已被删除",
            "session_id": session_id,
            "terminal": True,
        })
        event_bus.clear_session(session_id)
        _try_emit_event({
            "type": "session_update",
            "action": "deleted",
            "session_id": session_id,
        })
        logger.info("会话 %s 已删除", session_id)
        return {"success": True, "session_id": session_id}


    def load_sessions(self, *, hot_runtime_scope: str | None = None):
        """Index all sessions and optionally restrict which Main sessions are hot.

        ``None`` preserves the legacy single-process policy. ``interactive`` is
        used by the Controller in split mode; ``workflow`` and ``catalog`` are
        reserved for execution-plane hydration without stealing interactive
        Session ownership and never run index maintenance.
        """
        if hot_runtime_scope not in {None, "interactive", "workflow", "catalog"}:
            raise ValueError("unsupported hot_runtime_scope")
        self._preserve_external_workflow_runtime = hot_runtime_scope == "interactive"
        scan_result = hydrate_session_catalog(
            self._session_catalog,
            sessions_dir=SESSIONS_DIR,
            allow_backfill=hot_runtime_scope in {None, "interactive"},
        )
        if hot_runtime_scope in {None, "interactive"}:
            from src.agent.session_restart_scan import scan_interrupted_sessions
            scan_interrupted_sessions(self)
        from src.web.event_bus import event_bus
        for metadata in self._session_catalog.values():
            if metadata.checkpoint_restricted:
                event_bus.protect_history_session(metadata.session_id)
        prune_result = {"errors": 0, "deleted": [], "deleted_bytes": 0}
        hot_metadata = [] if hot_runtime_scope == "catalog" else [
            metadata for metadata in self._session_catalog.values()
            if metadata.session_type == "main"
            and (
                (
                    hot_runtime_scope is None
                    and (
                        metadata.runtime_scope == "interactive"
                        or metadata.status == "running"
                    )
                )
                or metadata.runtime_scope == hot_runtime_scope
            )
        ]
        hot_metadata.sort(
            key=lambda metadata: (
                metadata.runtime_scope == "interactive",
                metadata.updated_at,
                metadata.session_id,
            ),
            reverse=True,
        )
        for metadata in hot_metadata:
            try:
                session = AgentSession.load(metadata.session_id)
                if session:
                    was_waiting = (
                        isinstance(session.pending_input, dict)
                        and session.pending_input.get("status") == "waiting"
                    )
                    self._normalize_loaded_status(session)
                    if was_waiting:
                        session.save()
                    self.register_runtime_session(session)
            except Exception as exc:
                logger.error("加载 session %s 失败: %s", metadata.session_id, exc)
        logger.info(
            "Session 目录索引完成: source=%s backfill=%s scanned=%s total=%s hot=%s errors=%s "
            "cache_limit=%s history_limit=%s pruned=%s freed_bytes=%s",
            scan_result["source"],
            (scan_result["backfill"] or {}).get("outcome"),
            scan_result["scanned"],
            self.get_total_session_count(),
            len(self.sessions),
            scan_result["errors"] + prune_result["errors"],
            self._cold_cache_max_entries,
            self._history_max_entries,
            len(prune_result["deleted"]),
            prune_result["deleted_bytes"],
        )

    @staticmethod
    def _task_allows_history_prune(metadata: SessionMetadata) -> bool:
        from src.storage_retention.units import TASK_ALLOWS_HISTORY_PRUNE, inspect_task

        reason, _task = inspect_task(metadata, workflows_dir=WORKFLOWS_DIR)
        if reason not in TASK_ALLOWS_HISTORY_PRUNE:
            logger.warning(
                "Session 关联 Task 未确认终态，跳过历史清理: session=%s workflow=%r task=%r reason=%s",
                metadata.session_id,
                metadata.workflow_id,
                metadata.task_id,
                reason,
            )
        return reason in TASK_ALLOWS_HISTORY_PRUNE

    def _prune_terminal_workflow_history(self) -> dict[str, Any]:
        result = self._session_catalog.prune_terminal_workflow_history(
            SESSIONS_DIR,
            max_entries=self._history_max_entries,
            protected_session_ids=self.sessions,
            can_delete=self._task_allows_history_prune,
        )
        if result["deleted"]:
            from src.web.event_bus import event_bus

            for session_id in result["deleted"]:
                event_bus.clear_session(session_id)
            logger.info(
                "Workflow Session 历史已裁剪: deleted=%s freed_bytes=%s limit=%s",
                len(result["deleted"]),
                result["deleted_bytes"],
                self._history_max_entries,
            )
        return result

