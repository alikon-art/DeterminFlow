"""Route stop/status to the existing Task owner without serializing execution."""
from __future__ import annotations


class WorkflowCheckpointControlMixin:
    async def stop_checkpoint_session(self, workflow_id: str, task_id: str, node_id: str, session_id: str) -> dict:
        return await self._checkpoint_session_control(workflow_id, task_id, node_id, session_id, stop=True)

    async def checkpoint_session_status(self, workflow_id: str, task_id: str, node_id: str, session_id: str) -> dict:
        return await self._checkpoint_session_control(workflow_id, task_id, node_id, session_id, stop=False)

    async def _checkpoint_session_control(self, workflow_id, task_id, node_id, session_id, *, stop):
        if not self.is_workflow_owner_enabled(workflow_id):
            return self._workflow_read_only_result(workflow_id)
        task = self._load_task(workflow_id, task_id)
        if task is None:
            return {"success": False, "error": "task_not_found"}
        arguments = dict(workflow_id=workflow_id, task_id=task_id, node_id=node_id, session_id=session_id)
        if self._should_delegate_task(task):
            # A control read/stop must never assign a new Executor or epoch.
            client = self._delegate_client_for_task(task, allow_assignment=False)
            error = self._delegate_identity_error(task, client)
            if error is not None:
                return error
            operation = "stop_checkpoint_session" if stop else "checkpoint_session_status"
            return await client.call(operation, **arguments)
        error = self._task_ownership_error(task)
        if error is not None:
            return error

        def contains(states):
            return any(
                (state.node_id == node_id and state.session_id == session_id)
                or contains(state.child_states)
                for state in states.values()
            )

        if not session_id or not contains(task.node_states):
            return {"success": False, "error": "checkpoint_owner_mismatch"}
        session = self._session_manager.get_session(session_id)
        if session is None:
            return {"success": False, "error": "session_not_found"}
        if (session.workflow_id, session.task_id, session.node_id) != (workflow_id, task_id, node_id):
            return {"success": False, "error": "checkpoint_owner_mismatch"}
        return await (session.stop_checkpoint() if stop else session.checkpoint_status())
