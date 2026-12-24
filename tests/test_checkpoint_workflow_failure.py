"""Workflow failure policies cannot discard an unfinished native Session."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

import src.agent.session_lifecycle as lifecycle_module
import src.config as config
from src.agent.session import AgentSession
from src.workflow.checkpoint_recovery import RESUME_REQUIRED, pending_checkpoint_failure
from src.workflow.definition import WorkflowNode
from src.workflow.failure_policy import begin_node_attempt, can_auto_retry, should_auto_skip
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.base import NodeContext
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_checkpoint_failed_tasks import ExhaustedModel
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


@pytest.mark.parametrize("backend", ["sqlite"])
def test_workflow_failure_with_auto_retry_budget_keeps_original_session(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))
            async def no_compression(self):
                return None
            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compression)
            runtime = prepare_manager(monkeypatch, ExhaustedModel(responses=[]), [])
            manager = _manager(tmp_path, monkeypatch)
            node = WorkflowNode(id="writer", label="writer", agent_type="test", auto_flow=True,
                                auto_retry_count=3, fail_auto_skip=True, enable_complete_node_task=False)
            task = _save_task(manager, node=node)
            state = begin_node_attempt(task.node_states["writer"], started_at="2026-10-17T00:00:00Z")
            try:
                result = await AgentNode().execute(NodeContext(
                    definition=manager._task_definition(task), node_def=node, node_state=state,
                    parameter_values=task.parameter_values, session_manager=runtime,
                    workflow_id=task.workflow_id, task_id=task.task_id,
                ))
                assert result.status == "failed" and result.error == RESUME_REQUIRED
                failed = replace(state, status="failed", session_id=result.session_id, error=result.error)
                assert not can_auto_retry(node, failed)
                assert not should_auto_skip(node, failed)
                original = runtime.get_session(result.session_id)
                assert original.session_checkpoint["thread_id"] == f"{result.session_id}:{original.session_checkpoint['turn_id']}"
                snapshot = await original._checkpoint_snapshot()
                assert snapshot.next == ("llm",) and any(item.error for item in snapshot.tasks)
                # The old policy is intact when the matching type gate is off.
                monkeypatch.setattr(config, "SESSION_CHECKPOINT_WORKFLOW_ENABLED", False)
                assert await pending_checkpoint_failure(original) is None
                legacy = replace(failed, error="ordinary workflow failure")
                assert can_auto_retry(node, legacy)
            finally:
                for session in runtime.sessions.values():
                    await session.stop_consumer()
    asyncio.run(scenario())
