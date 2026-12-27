"""Explicit Session checkpoint recovery through its existing runtime owner."""
from __future__ import annotations

from src.agent.session_checkpoint import CheckpointNotResumable
from src.config import terminal_enabled


class CheckpointRuntimeMixin:
    async def refresh_session_checkpoint_projection(self, session_id: str) -> None:
        """Read through the existing owner before interpreting a cold replica."""
        session = self.get_session(session_id)
        if session is None:
            return
        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(session)
        if getattr(session, "_checkpoint_receipt_external_read", False):
            from src.workflow.executor_client import ExecutorUnavailable
            try:
                result = await self.checkpoint_session_status(session_id)
            except (CheckpointNotResumable, ExecutorUnavailable):
                return  # No authorized owner proof: retain preparing.
            if not result.get("success"):
                return
            self.refresh_external_session(session_id)
            session = self.get_session(session_id)
        if session is not None:
            await session.reconcile_follow_ups()
            await session.reconcile_merged_messages()
            if not session._follow_up_reconciling:
                await session.refresh_checkpoint_projection(persist=False)
                await session._publish_follow_up_change()

    async def _checkpoint_control(self, session_id: str, *, stop: bool) -> dict:
        session = self.get_session(session_id)
        if session is None:
            raise LookupError(f"未找到会话 {session_id}")
        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(session)
        from src.agent.checkpoint_branch_runtime import workflow_history_source
        if session.runtime_scope == "workflow" or workflow_history_source(session):
            manager = getattr(self, "_workflow_manager", None)
            if manager is None or not session.workflow_id or not session.task_id or not session.node_id:
                raise CheckpointNotResumable("会话缺少所属工作流控制入口")
            if manager.get_workflow_execution_policy(session.workflow_id) not in {"public", "not_found", None, ""}:
                raise CheckpointNotResumable("服务工作流必须经所属业务 API 的授权入口控制")
            method = manager.stop_checkpoint_session if stop else manager.checkpoint_session_status
            return await method(session.workflow_id, session.task_id, session.node_id, session.session_id)
        return await (session.stop_checkpoint() if stop else session.checkpoint_status())

    async def stop_checkpoint_session(self, session_id: str) -> dict:
        return await self._checkpoint_control(session_id, stop=True)

    async def checkpoint_session_status(self, session_id: str) -> dict:
        return await self._checkpoint_control(session_id, stop=False)

    async def resume_checkpoint_session(self, session_id: str, event_callback=None) -> dict:
        session = self.get_session(session_id)
        if session is None:
            raise LookupError(f"未找到会话 {session_id}")
        from src.agent.checkpoint_branch_access import assert_branch_entry
        assert_branch_entry(session)
        from src.session_runtime.availability import check_native_checkpoint_resume
        check_native_checkpoint_resume(session)
        if session.invocation_active:
            session._raise_if_checkpoint_stopping()
            raise CheckpointNotResumable("会话正在执行")
        from src.agent.checkpoint_branch_runtime import workflow_history_source
        if session.runtime_scope == "workflow" or workflow_history_source(session):
            manager = getattr(self, "_workflow_manager", None)
            if manager is None or not session.workflow_id or not session.task_id or not session.node_id:
                raise CheckpointNotResumable("会话缺少所属工作流恢复入口")
            policy = manager.get_workflow_execution_policy(session.workflow_id)
            if policy not in {"public", "not_found", None, ""}:
                raise CheckpointNotResumable("服务工作流必须经所属业务 API 的授权入口恢复")
            return await manager.resume_checkpoint_session(
                workflow_id=session.workflow_id, task_id=session.task_id,
                node_id=session.node_id, session_id=session.session_id,
            )
        await session.refresh_input_receipts()
        if session.session_checkpoint is None:
            session._raise_unreceived_input()
        if session.latest_input_not_received_error() is not None:
            snapshot = await session._checkpoint_snapshot()
            if snapshot is None or not snapshot.next:
                session._raise_unreceived_input()
        from src.agent.session_checkpoint import checkpoint_kind
        from src.agent.checkpoint_turns import result_saved
        from src.agent.checkpoint_native_turns import turn_recipient
        cron_source = (session.session_checkpoint or {}).get("cron_source") or {}
        if checkpoint_kind(session) == "cron" and result_saved(session) and (
                turn_recipient(session)["kind"] == "cron" or cron_source.get("settled") is not True):
            from src.cron.checkpoint_history import redeliver_cron_result
            receipt = await redeliver_cron_result(self, session)
            return {"success": True, "session_id": session_id,
                    "reply": receipt.get("reply", ""), "cron_result": receipt,
                    "checkpoint_recovery": {"unknown_tool_calls": []}}
        if session.compiled_graph is None:
            from src.agent.definition import get_agent_definition
            from src.core.llm_client import create_llm

            definition = get_agent_definition(session.agent_type)
            assembler = getattr(self, "_tool_assembler", None)
            if definition is None or assembler is None:
                raise CheckpointNotResumable("会话缺少 Agent 或工具配置")
            from src.agent.session_scope import is_interactive_delegated_sub
            tools = assembler.build(
                session.agent_type,
                session_type="sub" if session.session_type == "sub" else "main",
                interactive_sub=is_interactive_delegated_sub(session),
                is_workflow_node=False,
                agent_definition=definition,
                workspace_path=session.workspace_path or "",
                enable_complete_node_task=False, enable_reject_upstream=False,
                **({"session": session} if terminal_enabled() else {}),
            )
            allowed = (session.session_checkpoint or {}).get("tools")
            if isinstance(allowed, list):
                tools = [tool for tool in tools if tool.name in allowed]
            llm = create_llm(model_override=session.model_id, streaming=True,
                             model_params=session.model_params or {})
            session.setup_graph(llm=llm, tools=tools)
            self.register_runtime_session(session)
        reply = await session.resume_checkpoint(
            event_callback=event_callback or self._make_event_callback(session_id),
        )
        receipt = None
        if checkpoint_kind(session) == "cron" and turn_recipient(session)["kind"] == "cron":
            from src.cron.checkpoint_history import redeliver_cron_result
            receipt = await redeliver_cron_result(self, session)
        return {"success": True, "session_id": session_id, "reply": reply,
                "checkpoint_recovery": session._checkpoint_recovery_info,
                **({"cron_result": receipt} if receipt else {})}
