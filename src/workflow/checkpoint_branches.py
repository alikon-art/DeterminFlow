"""History branching preserves the original Task's execution owner and result."""
from __future__ import annotations

from src.agent.checkpoint_branches import CheckpointBranchError, branch_error


class WorkflowCheckpointBranchesMixin:
    async def fork_checkpoint_history(self, workflow_id, task_id, node_id, session_id,
                                       message_id=None, new_content=None, *, user_index=None,
                                       at_end=False, attachments=None, max_rounds=None):
        return await self._checkpoint_history_operation(workflow_id, task_id, node_id, session_id,
            message_id=message_id, new_content=new_content, user_index=user_index,
            at_end=at_end, attachments=attachments, max_rounds=max_rounds)

    async def switch_checkpoint_history(self, workflow_id, task_id, node_id, session_id, branch_id):
        return await self._checkpoint_history_operation(workflow_id, task_id, node_id, session_id,
                                                         branch_id=branch_id)

    async def _checkpoint_history_operation(self, workflow_id, task_id, node_id, session_id, *,
            message_id=None, new_content=None, user_index=None, branch_id=None,
            at_end=False, attachments=None, max_rounds=None):
        if not self.is_workflow_owner_enabled(workflow_id):
            return self._workflow_read_only_result(workflow_id)
        task = self._load_task(workflow_id, task_id)
        if task is None:
            return {"success": False, "error": "task_not_found"}
        arguments = dict(workflow_id=workflow_id, task_id=task_id, node_id=node_id, session_id=session_id)
        operation = "switch_checkpoint_history" if branch_id is not None else "fork_checkpoint_history"
        if branch_id is not None:
            arguments["branch_id"] = branch_id
        else:
            arguments.update(message_id=message_id, new_content=new_content, user_index=user_index,
                             at_end=at_end, attachments=attachments, max_rounds=max_rounds)
        if self._should_delegate_task(task):
            client = self._delegate_client_for_task(task, allow_assignment=False)
            error = self._delegate_identity_error(task, client)
            if error is not None:
                return error
            # The original owner validates and copies the local record prefix.
            # New inference belongs to the independent interactive
            # Session on the caller, outside the old Task's RPC lifetime.
            if branch_id is None:
                arguments["new_content"] = None
            result = await client.call(operation, **arguments)
            if result.get("success") and branch_id is None:
                return await self._session_manager._continue_history_fork(
                    result, new_content, max_rounds=max_rounds)
            return result
        error = self._task_ownership_error(task)
        if error is not None:
            return error
        async with self._task_control_lock(task_id):
            task = self._load_task(workflow_id, task_id)
            if task is None:
                return {"success": False, "error": "task_not_found"}
            running = self._running_tasks.get(task_id)
            def active(states):
                return any(state.status in {"running", "retry_waiting"} or active(state.child_states) for state in states.values())
            if (task.status not in {"completed", "failed", "stopped", "cancelled"}
                    or (not at_end and running is not None and not running.done()) or active(task.node_states)):
                return {"success": False, "code": "task_running", "error": "task_running", "status_code": 409}
            def contains(states):
                return any((state.node_id == node_id and state.session_id == session_id) or contains(state.child_states)
                           for state in states.values())
            source = self._session_manager.get_session(session_id)
            if (not contains(task.node_states) or source is None
                    or (source.workflow_id, source.task_id, source.node_id) != (workflow_id, task_id, node_id)):
                return {"success": False, "error": "checkpoint_owner_mismatch", "status_code": 409}
            try:
                source.assert_checkpoint_idle()
                async with source._invoke_lock:
                    source.assert_checkpoint_idle()
                    source.assert_checkpoint_history_complete()
                    if branch_id is not None:
                        from src.agent.session_lifecycle import SESSIONS_DIR
                        from src.agent.checkpoint_branch_access import origin_summary
                        self._session_manager._session_catalog.refresh(SESSIONS_DIR, branch_id)
                        target = self._session_manager._branch_session(branch_id)
                        if self._session_manager._history_root(source) != self._session_manager._history_root(target):
                            raise branch_error("未找到同源会话", code="session_not_related", status_code=404)
                        return {"success": True, "session_id": target.session_id, **origin_summary(target)}
                    result = await self._session_manager._fork_independent_checkpoint(source, message_id, None,
                        user_index=user_index,
                        at_end=at_end, attachments=attachments)
            except CheckpointBranchError as error:
                return {"success": False, "code": error.code, "error": error.code, "message": str(error),
                        "status_code": error.status_code, **error.fields}

        if self._local_executor_identity is not None:
            return result  # Private in-memory/RPC input handoff to Controller.
        return await self._session_manager._continue_history_fork(result, new_content,
                                                                   max_rounds=max_rounds)
