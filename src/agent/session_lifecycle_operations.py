"""SessionLifecycleMixin 的查询、删除与运行时释放。"""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone

from src.agent.session import AgentSession

logger = logging.getLogger("src.agent.session_lifecycle")


class SessionLifecycleOperationsMixin:
    def _signal_session_update(self, session_id: str) -> None:
        self._session_changes.publish(session_id)

    async def _wait_for_session_update(
        self,
        session_id: str,
        timeout_seconds: float | None,
    ) -> bool:
        return await self._session_changes.wait(session_id, timeout_seconds)

    def register_main(self, session: AgentSession):
        session.session_type = "main"
        session.runtime_scope = "interactive"
        # A project folder chosen at creation stays the working directory; only a session
        # without one gets its own managed folder.
        if self._workspace_manager and not session.workspace_path:
            ws_path = self._workspace_manager.create_workspace(session.session_id)
            session.workspace_path = str(ws_path)
        self.register_runtime_session(session)
        logger.info(
            "Main session 已注册: %s, workspace=%s",
            session.session_id,
            session.workspace_path or "none",
        )

    def register_runtime_session(self, session: AgentSession) -> None:
        """注册需要 Graph/consumer 的热会话。"""
        session._checkpoint_receipt_external_read = False
        session._checkpoint_manager = self
        self._cold_session_lru.pop(session.session_id, None)
        self.sessions[session.session_id] = session
        session._default_event_callback = self._make_event_callback(session.session_id)
        self._session_catalog.upsert_session(session)
        session.schedule_follow_up_reconciliation(deferred_only=True)

        from src.agent.checkpoint_branch_access import generic_branch_visible
        if not generic_branch_visible(session):
            from src.web.event_bus import event_bus
            event_bus.protect_history_session(session.session_id)

    def _evict_cold_sessions(self) -> None:
        blocked_examined = 0
        while len(self._cold_session_lru) > self._cold_cache_max_entries:
            session_id = next(iter(self._cold_session_lru))
            session = self.sessions.get(session_id)
            if session is not None and (
                session.compiled_graph is not None or session.invocation_active
            ):
                self._cold_session_lru.pop(session_id, None)
                continue
            attach_lock = self._runtime_attach_locks.get(session_id)
            if ((attach_lock is not None and attach_lock.locked())
                    or (session is not None and (session._save_dirty or session._invoke_lock.locked()
                                                or session.follow_up_work_pending))):
                self._cold_session_lru.move_to_end(session_id)
                blocked_examined += 1
                if blocked_examined >= len(self._cold_session_lru):
                    break
                continue
            if session is not None:
                self._session_catalog.upsert_session(session)
            if not self._detach_runtime_registries(session_id, expected_session=session):
                self._cold_session_lru.move_to_end(session_id)
                blocked_examined += 1
                if blocked_examined >= len(self._cold_session_lru):
                    break

    def _is_session_executing(self, session: AgentSession | None) -> bool:
        """判断会话是否正在执行轮次（运行中或队列非空，不看 status）。"""
        if session is None:
            return False
        task = self._sub_tasks.get(session.session_id)
        return bool(
            session.invocation_active
            or session._invoke_lock.locked()
            or not session.inbox.empty()
            or (task is not None and not task.done())
        )

    def _is_session_awaiting_approval(self, session_id: str) -> bool:
        """判断会话是否在等待审批或外部工具结果恢复。"""
        from src.agent.tool_resume import blocks_new_user_message

        approval_mgr = getattr(self, "_approval_manager", None)
        if approval_mgr is not None:
            for req in getattr(approval_mgr, "pending_approvals", {}).values():
                if (
                    getattr(req, "session_id", None) == session_id
                    and getattr(req, "status", None) == "pending"
                ):
                    return True
        session = self.sessions.get(session_id)
        if session is not None and (
            blocks_new_user_message(session) or session.status == "awaiting_tool_resolution"
        ):
            return True
        return False

    def get_session_summaries(self) -> list[dict]:
        self._refresh_unloaded_main_catalog_entries()
        summaries = {
            metadata.session_id: metadata.to_summary()
            for metadata in self._session_catalog.values()
        }
        summaries.update({
            session_id: session.get_summary()
            for session_id, session in self.sessions.items()
        })
        from src.session_runtime.catalog import describe_delegate_summaries
        return sorted(
            self.with_pins(describe_delegate_summaries(self, summaries)),
            key=lambda item: (item.get("updated_at", ""), item["session_id"]),
            reverse=True,
        )

    def get_main_session_summaries(self) -> list[dict]:
        self._refresh_unloaded_main_catalog_entries()
        summaries = {
            metadata.session_id: metadata.to_summary()
            for metadata in self._session_catalog.values()
            if metadata.session_type == "main"
        }
        summaries.update({
            session_id: session.get_summary()
            for session_id, session in self.sessions.items()
            if session.session_type == "main"
        })
        from src.session_runtime.catalog import describe_delegate_summaries
        return sorted(
            self.with_pins(describe_delegate_summaries(self, summaries)),
            key=lambda item: (item.get("updated_at", ""), item["session_id"]),
            reverse=True,
        )

    def get_total_session_count(self) -> int:
        return len({metadata.session_id for metadata in self._session_catalog.values()} | set(self.sessions))

    def get_active_sub_count(self) -> int:
        return sum(
            1 for session in self.sessions.values()
            if session.session_type == "sub"
            and session.status in {"running", "streaming"}
        )

    def get_all_sub_sessions(self) -> list[AgentSession]:
        return [
            session for session in self.sessions.values()
            if session.session_type == "sub"
        ]

    def get_main_sessions(self) -> list[AgentSession]:
        """返回当前热驻留的 main 类型会话。"""
        return [
            session for session in self.sessions.values()
            if session.session_type == "main"
        ]

    def _get_delegation_root(self, session_id: str) -> str | None:
        visited: set[str] = set()
        while session_id and session_id not in visited:
            session = self.sessions.get(session_id) or self._session_catalog.get(session_id)
            if session is None:
                return None
            if not session.parent_id:
                return session_id
            visited.add(session_id)
            session_id = session.parent_id
        return None

    def _decorate_progress_summary(self, summary: dict) -> dict:
        sid = summary["session_id"]
        enriched = dict(summary)
        awaiting_approval = self._is_session_awaiting_approval(sid)
        enriched["awaiting_approval"] = awaiting_approval
        if awaiting_approval:
            enriched["status"] = "awaiting_approval"
            enriched["status_label"] = "等待审批"
        if enriched.get("type") == "main":
            live = self.sessions.get(sid)
            executing = self._is_session_executing(live)
            awaiting_input = enriched.get("status") == "awaiting_input"
            enriched["turn_finished"] = (
                (not executing) and (not awaiting_approval) and (not awaiting_input)
            )
        return enriched

    async def check_sub_progress(
        self,
        session_id: str = "",
        wait_for: str = "none",
        timeout_seconds: float | None = 0,
        caller_session_id: str | None = None,
    ) -> dict:
        if wait_for != "none" and not session_id:
            return {
                "success": False,
                "message": "等待子会话时必须提供 session_id",
                "error": "session_id_required_for_wait",
            }

        def _is_eligible(item: dict) -> bool:
            if caller_session_id:
                return (
                    (item.get("type") == "sub" and item.get("parent_id") == caller_session_id)
                    or item.get("origin_session_id") == caller_session_id
                )
            return item.get("type") == "sub" or bool(item.get("origin_session_id"))

        started_at = time.monotonic()
        waited_for_change = False
        while True:
            all_summaries = self.get_session_summaries()
            summaries = [item for item in all_summaries if _is_eligible(item)]
            summary = next(
                (item for item in summaries if item["session_id"] == session_id),
                None,
            ) if session_id else None

            if session_id and not summary:
                exists = any(item["session_id"] == session_id for item in all_summaries)
                if caller_session_id and exists:
                    return {
                        "success": False,
                        "code": "permission_denied",
                        "message": f"无权查看会话 {session_id}，只能查看自己的子代理或自己直接发起的会话",
                    }
                return {"success": False, "message": f"未找到会话 {session_id}"}

            if summary is not None:
                awaiting_approval = self._is_session_awaiting_approval(session_id)
                awaiting_input = summary.get("status") == "awaiting_input"
                if summary.get("type") == "main":
                    executing = self._is_session_executing(self.sessions.get(session_id))
                    attention_required = awaiting_approval or awaiting_input
                    terminal = (not executing) and (not awaiting_approval) and (not awaiting_input)
                else:
                    task = self._sub_tasks.get(session_id)
                    task_active = task is not None and not task.done()
                    if awaiting_approval or awaiting_input:
                        terminal, attention_required = False, True
                    else:
                        terminal, attention_required = self._sub_wait_state(
                            summary, task_active=task_active,
                        )
            else:
                terminal, attention_required = False, False

            if wait_for == "none":
                break
            if terminal or attention_required:
                wait_outcome = "terminal" if terminal else "attention_required"
                break
            if wait_for == "change" and waited_for_change:
                wait_outcome = "changed"
                break

            elapsed = time.monotonic() - started_at
            remaining = (
                None
                if timeout_seconds is None
                else max(0.0, timeout_seconds - elapsed)
            )
            changed = await self._wait_for_session_update(session_id, remaining)
            if not changed:
                wait_outcome = "timeout"
                break
            waited_for_change = True

        if session_id:
            assert summary is not None
            decorated = self._decorate_progress_summary(summary)
            if summary.get("type") == "main" or (wait_for != "none" and terminal):
                result_summary = self._attach_sub_result(decorated)
            else:
                result_summary = decorated
            result = {"success": True, "sessions": [result_summary]}
            if wait_for != "none":
                result.update({
                    "wait_outcome": wait_outcome,
                    "elapsed_seconds": round(time.monotonic() - started_at, 3),
                    "terminal": terminal,
                    "attention_required": attention_required,
                })
            return result

        decorated_list = [self._decorate_progress_summary(item) for item in summaries]
        if not decorated_list:
            return {"success": True, "message": "当前没有子代理或发起的会话", "sessions": []}
        return {
            "success": True,
            "active_count": self.get_active_sub_count(),
            "total_count": len(decorated_list),
            "sessions": decorated_list,
        }

    async def check_main_progress(self, session_id: str = "") -> dict:
        summaries = self.get_main_session_summaries()
        if session_id:
            summary = next(
                (item for item in summaries if item["session_id"] == session_id),
                None,
            )
            if not summary:
                return {"success": False, "message": f"未找到会话 {session_id}"}
            return {"success": True, "sessions": [summary]}
        if not summaries:
            return {"success": True, "message": "当前没有主会话", "sessions": []}
        return {
            "success": True,
            "total_count": len(summaries),
            "sessions": summaries,
        }

    def _session_tree_ids(self, root_session_id: str) -> list[str]:
        """返回持久化会话树中的根节点和全部后代。"""
        children_by_parent: dict[str, list[str]] = {}
        for summary in self.get_session_summaries():
            parent_id = summary.get("parent_id")
            if parent_id:
                children_by_parent.setdefault(parent_id, []).append(
                    summary["session_id"]
                )

        session_ids: list[str] = []
        pending = [root_session_id]
        visited: set[str] = set()
        while pending:
            current_id = pending.pop()
            if current_id in visited:
                continue
            visited.add(current_id)
            session_ids.append(current_id)
            pending.extend(children_by_parent.get(current_id, []))
        return session_ids

    def _session_ids_for_workflow_tasks(
        self,
        task_refs: list[dict[str, str]],
    ) -> list[str]:
        """找出 Workflow Main 与其 Agent 节点会话。"""
        task_keys = {
            (ref.get("workflow_id"), ref.get("task_id"))
            for ref in task_refs
        }
        return [
            summary["session_id"]
            for summary in self.get_session_summaries()
            if (
                summary.get("workflow_id"),
                summary.get("task_id"),
            ) in task_keys
        ]

    async def _delete_main_session_tree(self, session_id: str) -> dict:
        root_session = self.get_session(session_id)
        if root_session is None:
            return {"success": False, "message": f"未找到会话 {session_id}"}
        if not await root_session.cancel_active_invocation(timeout=5.0):
            return {
                "success": False,
                "message": f"主会话 {session_id} 未能在超时内停止",
            }

        workflow_manager = getattr(self, "_workflow_manager", None)
        delete_tasks = getattr(
            workflow_manager,
            "delete_tasks_for_main_session",
            None,
        )
        deleted_task_ids: list[str] = []
        deleted_task_refs: list[dict[str, str]] = []
        if callable(delete_tasks):
            task_result = await delete_tasks(session_id)
            if not task_result.get("success"):
                return {
                    "success": False,
                    "message": task_result.get("message", "删除关联工作流任务失败"),
                    "deleted_task_ids": task_result.get("deleted_task_ids", []),
                }
            deleted_task_ids = task_result.get("deleted_task_ids", [])
            deleted_task_refs = task_result.get("deleted_tasks", [])

        session_ids: list[str] = self._session_tree_ids(session_id)
        for task_session_id in self._session_ids_for_workflow_tasks(
            deleted_task_refs,
        ):
            session_ids.extend(self._session_tree_ids(task_session_id))
        ordered_session_ids = list(dict.fromkeys(session_ids))

        deleted_session_ids: list[str] = []
        for descendant_id in reversed(ordered_session_ids):
            result = await self._delete_session_record(
                descendant_id,
                cancel_active=True,
            )
            if not result["success"]:
                return {
                    "success": False,
                    "message": result["message"],
                    "deleted_session_ids": deleted_session_ids,
                    "deleted_task_ids": deleted_task_ids,
                }
            deleted_session_ids.append(descendant_id)

        return {
            "success": True,
            "message": f"主会话 {session_id} 及其关联内容已删除",
            "deleted_session_ids": deleted_session_ids,
            "deleted_task_ids": deleted_task_ids,
        }

    async def delete_session(self, session_id: str) -> dict:
        session = self.get_session(session_id)
        if not session:
            return {"success": False, "message": f"未找到会话 {session_id}"}
        if (
            getattr(self, "_preserve_external_workflow_runtime", False)
            and session.runtime_scope == "workflow"
            and session.status in {"running", "streaming", "waiting"}
        ):
            return {
                "success": False,
                "message": "Workflow Session 正由 Executor 执行，请先停止所属 Task",
            }
        from src.terminal.manager import terminal_manager

        # A parentless historical sub-session can be a terminal owner.
        if session.parent_id and not terminal_manager.owns_terminals(session_id):
            return await self._delete_session_by_type(session)
        with terminal_manager.block_root(session_id):
            return await self._delete_session_by_type(session)

    async def _stop_remaining_terminal_callers(self, root_id: str) -> None:
        """Stop work in a parentless Sub's descendants before closing its PTYs."""
        from src.terminal.session import TerminalError

        for child_id in self._session_tree_ids(root_id)[1:]:
            child = self.sessions.get(child_id)
            task = self._sub_tasks.get(child_id)
            task_active = task is not None and task is not asyncio.current_task() and not task.done()
            if task_active:
                task.cancel()
            if child is not None and (child.invocation_active or task_active):
                if not await child.cancel_active_invocation(timeout=5.0):
                    raise TerminalError(409, f"会话 {child_id} 未能在超时内停止")
            if task_active:
                _, pending = await asyncio.wait({task}, timeout=5.0)
                if pending:
                    raise TerminalError(409, f"会话 {child_id} 未能在超时内停止")

    async def _delete_session_by_type(self, session: AgentSession) -> dict:
        session_id = session.session_id
        if session.session_type == "main":
            return await self._delete_main_session_tree(session_id)

        result = await self._delete_session_record(
            session_id,
            cancel_active=False,
        )
        if not result["success"]:
            return result
        return {
            "success": True,
            "message": f"会话 {session_id} 已删除",
            "deleted_session_ids": [session_id],
            "deleted_task_ids": [],
        }

    async def delete_sessions(self, session_ids: list[str]) -> dict:
        results = []
        success_count = 0
        fail_count = 0
        for session_id in session_ids:
            result = await self.delete_session(session_id)
            results.append({"session_id": session_id, **result})
            if result["success"]:
                success_count += 1
            else:
                fail_count += 1
        return {
            "success": fail_count == 0,
            "message": f"删除完成: {success_count} 成功, {fail_count} 失败",
            "total": len(session_ids),
            "success_count": success_count,
            "fail_count": fail_count,
            "details": results,
        }

    def get_session_tree(self, main_id: str | None = None) -> dict:
        summaries = self.get_session_summaries()
        by_id = {summary["session_id"]: summary for summary in summaries}

        def root_main_id(session_id: str) -> str | None:
            session = by_id.get(session_id)
            visited: set[str] = set()
            while session and session["session_id"] not in visited:
                if session.get("type") == "main":
                    return session["session_id"]
                visited.add(session["session_id"])
                session = by_id.get(session.get("parent_id", ""))
            return None

        if main_id:
            main = by_id.get(main_id)
            if not main or main.get("type") != "main":
                return {"error": f"未找到主会话 {main_id}"}
            children = [
                summary for summary in summaries
                if summary.get("type") == "sub"
                and root_main_id(summary["session_id"]) == main_id
            ]
            return {"main": main, "children": children}

        mains = [summary for summary in summaries if summary.get("type") == "main"]
        children_by_main: dict[str, list[dict]] = {}
        for summary in summaries:
            if summary.get("type") != "sub":
                continue
            root_id = root_main_id(summary["session_id"])
            if root_id:
                children_by_main.setdefault(root_id, []).append(summary)
        return {
            "trees": [
                {
                    "main": main,
                    "children": children_by_main.get(main["session_id"], []),
                }
                for main in mains
            ],
        }

    def save_all(self):
        for session in self.sessions.values():
            session.save()

    async def release_workflow_task_sessions(
        self,
        workflow_id: str,
        task_id: str,
    ) -> dict[str, int]:
        candidates = [
            session_id
            for session_id, session in list(self.sessions.items())
            if session.workflow_id == workflow_id
            and session.task_id == task_id
            and getattr(session, "runtime_scope", "interactive") == "workflow"
        ]
        released = 0
        retained = 0
        for session_id in candidates:
            if await self._release_runtime_session(session_id):
                released += 1
            else:
                retained += 1
        return {"matched": len(candidates), "released": released, "retained": retained}

    async def _release_runtime_session(self, session_id: str) -> bool:
        session = self.sessions.get(session_id)
        if session is None:
            return True
        if getattr(session, "_checkpoint_run", None) is not None and session.invocation_active:
            return False
        session.request_termination()
        sub_task = self._sub_tasks.get(session_id)
        current_task = asyncio.current_task()
        if sub_task is not None and sub_task is not current_task and not sub_task.done():
            sub_task.cancel()
            try:
                await asyncio.wait_for(sub_task, timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
        if not await session.cancel_active_invocation(timeout=5.0):
            logger.error("Session 仍有活跃调用，保留驻留: %s", session_id)
            return False
        await session.stop_consumer()
        if session.status in {"running", "streaming", "waiting"}:
            session.status = "error"
        session.updated_at = datetime.now(timezone.utc).isoformat()
        try:
            from src.agent.session_final_save import final_runtime_save
            await final_runtime_save(session, detach=lambda: self.detach_saved_runtime_session(
                session_id, expected_session=session,
            ))
        except Exception:
            logger.exception("Session 最终保存失败，保留驻留: %s", session_id)
            return False
        logger.info("Workflow Session 已释放: %s", session_id)
        return True

    def _detach_runtime_registries(self, session_id: str, *, expected_session=None) -> bool:
        """Do not displace an owner while its disk worker or replacement is live."""
        from src.agent.session import _persistence_manager

        session = self.sessions.get(session_id)
        if (getattr(session, "_checkpoint_run", None) is not None
                and getattr(session, "invocation_active", False)):
            return False
        if expected_session is not None and session is not expected_session:
            return False
        save_lock = getattr(session, "_save_lock", None)
        if save_lock is not None and save_lock.locked():
            return False
        registered = _persistence_manager._sessions.get(session_id)
        if expected_session is not None and registered is not None and registered is not expected_session:
            return False
        self.sessions.pop(session_id, None)
        self._cold_session_lru.pop(session_id, None)
        self._sub_tasks.pop(session_id, None)
        _persistence_manager.unregister(session_id)
        return True

    def detach_saved_runtime_session(
        self, session_id: str, *, expected_session=None, clear_events: bool = True,
    ) -> bool:
        """在调用方完成严格保存后，从运行时注册表中分离 Session。"""
        session = self.sessions.get(session_id)
        if session is not None and session._save_dirty:
            return False
        if not self._detach_runtime_registries(session_id, expected_session=expected_session):
            return False
        if session is not None:
            self._session_catalog.upsert_session(session)
        if clear_events:
            from src.web.event_bus import event_bus
            event_bus.clear_session(session_id)
        return True

    async def shutdown(self):
        from src.agent.session import _persistence_manager

        self._runtime_shutting_down = True
        for session in list(self.sessions.values()):
            session.hold_queued_messages()
            await session.stop_merge_reconciliation()
        for session in list(self.sessions.values()):
            await session.stop_follow_up_tasks()
        for session in list(self.sessions.values()):
            if session._delegate_host is not None:
                session._delegate_host.deactivate("会话管理器正在关闭")
        for session in list(self.sessions.values()):
            if session._delegate_host is not None:
                await session.stop_consumer()
        for session_id, task in list(self._sub_tasks.items()):
            if not task.done():
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=5.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
        for session in list(self.sessions.values()):
            if session.session_id in self._cold_session_lru:
                if session._save_dirty:
                    await session.async_save(force=True)
                continue
            if session.session_type == "main" and session.record:
                await self._notify_session_end(session)
            await session.stop_consumer()
            from src.agent.session_held import shutdown_status
            session.status = shutdown_status(session)
            await session.async_save(force=True)

        # Keep failed saves registered for the persistence manager's final flush.
        await _persistence_manager.stop()
        retained = []
        for session_id, session in list(self.sessions.items()):
            # Hot metadata-only sessions may never have attached a runtime.
            if session._save_dirty and session_id not in _persistence_manager._sessions:
                await session.async_save(force=True)
            if session._save_dirty or not self._detach_runtime_registries(session_id, expected_session=session):
                retained.append(session_id)
        if retained:
            raise RuntimeError(f"会话关停保存或分离失败，保留驻留: {', '.join(retained)}")
        logger.info("SessionManager 已关闭，所有 session 状态已保存")
