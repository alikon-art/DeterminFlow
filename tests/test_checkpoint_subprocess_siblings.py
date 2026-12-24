"""Explicit child recovery must not recreate checkpointed failed siblings."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.workflow.definition import WorkflowDef, WorkflowEdge, WorkflowNode, WorkflowTask
from src.workflow.failure_policy import RECOVERY_REISSUE_TRIGGER, begin_node_attempt
from src.workflow.nodes import BaseNodePlugin, NodeContext, NodeResult, registry
from src.workflow.nodes.subprocess import SubprocessNode, _SUBPROCESS_SNAPSHOT_KEY
from src.workflow.runtime_models import NodeExecutionState
from tests.test_checkpoint_recovery_entrypoints import interrupted_session
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_workflow_task_recovery import _manager


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("sibling_first", [False, True])
def test_subprocess_resume_preserves_checkpointed_failed_sibling(
    monkeypatch, tmp_path, backend, sibling_first,
):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            sessions = {}
            for node_id in ("target", "sibling"):
                session, _tool = await interrupted_session(monkeypatch, tmp_path, saver)
                session.runtime_scope = "workflow"
                session.workflow_id, session.task_id, session.node_id = "wf-parent", "task-parent", node_id
                await session.send_message("original input", max_rounds=4, checkpoint_recipient={"kind": "workflow"})
                await session.async_save(force=True, strict=True)
                sessions[node_id] = session

            calls = []

            class ProbeNode(BaseNodePlugin):
                node_type = "checkpoint_recovery_probe"

                async def execute(self, ctx):
                    calls.append((ctx.node_def.id, ctx.node_state.session_id))
                    return NodeResult(status="completed", session_id=ctx.node_state.session_id or "new-session")

            monkeypatch.setitem(registry._plugins, ProbeNode.node_type, ProbeNode)
            monkeypatch.setattr(SubprocessNode, "_push_child_node_status", staticmethod(lambda *_args: None))
            order = ["sibling", "target"] if sibling_first else ["target", "sibling"]
            child = WorkflowDef(
                workflow_id="wf-child",
                nodes=[WorkflowNode(id=node_id, node_type=ProbeNode.node_type) for node_id in order],
                edges=[WorkflowEdge(source=order[0], target=order[1])],
            )
            parent_node = WorkflowNode(id="subflow", node_type="subprocess", sub_workflow_id=child.workflow_id)
            parent = WorkflowDef(workflow_id="wf-parent", nodes=[parent_node])
            parent_state = NodeExecutionState(
                node_id=parent_node.id, status="failed", attempt_count=1,
                input_snapshot={_SUBPROCESS_SNAPSHOT_KEY: {
                    "sub_workflow_id": child.workflow_id, "child_definition": child.to_dict(),
                    "resolved_child_params": {}, "disabled_node_ids": [], "condition_choices": {},
                }},
                child_states={node_id: NodeExecutionState(
                    node_id=node_id, status="failed", session_id=session.session_id,
                    attempt_count=1, error="checkpoint_resume_required: interrupted",
                ) for node_id, session in sessions.items()},
            )
            manager = _manager(tmp_path, monkeypatch)
            task = WorkflowTask(
                task_id="task-parent", workflow_id=parent.workflow_id, status="failed",
                snapshot_definition=parent.to_dict(), node_states={parent_node.id: parent_state},
            )
            manager._save_task(task)

            async def run_task(*_args):
                return {"success": True}

            monkeypatch.setattr(manager, "run_task", run_task)
            resumed = await manager.resume_checkpoint_session(
                task.workflow_id, task.task_id, "target", sessions["target"].session_id,
            )
            assert resumed["success"] is True
            task = manager._load_task(task.workflow_id, task.task_id)
            active = begin_node_attempt(task.node_states[parent_node.id], started_at="2026-10-17T00:00:00Z")
            sibling_before = deepcopy(active.child_states["sibling"])
            assert active.child_states["target"].next_attempt_trigger == RECOVERY_REISSUE_TRIGGER
            ctx = NodeContext(
                definition=parent, node_def=parent_node, node_state=active,
                workflow_id=task.workflow_id, task_id=task.task_id,
                session_manager=SimpleNamespace(sessions={}), parameter_values={},
            )
            result = await SubprocessNode().execute(ctx)
            assert calls == ([] if sibling_first else [("target", sessions["target"].session_id)])
            assert result.status == "failed"
            assert result.error.startswith("checkpoint_resume_required:")
            assert result.outputs == {}
            assert active.child_states["sibling"] == sibling_before
            assert active.child_states["target"].status == ("pending" if sibling_first else "completed")
            if sibling_first:
                # The earlier failure remains a dependency. Once its owner
                # explicitly resumes it, both previously authorized children
                # retain their original identities through the normal plan.
                active.status, active.error, task.status = "failed", result.error, "failed"
                task.node_states[parent_node.id] = active
                manager._save_task(task)
                resumed = await manager.resume_checkpoint_session(
                    task.workflow_id, task.task_id, "sibling", sessions["sibling"].session_id,
                )
                assert resumed["success"] is True
                task = manager._load_task(task.workflow_id, task.task_id)
                ctx.node_state = begin_node_attempt(
                    task.node_states[parent_node.id], started_at="2026-10-17T00:01:00Z",
                )
                result = await SubprocessNode().execute(ctx)
                assert result.status == "success"
                assert calls == [(node_id, sessions[node_id].session_id) for node_id in order]
            for session in sessions.values():
                await session.stop_consumer()

    asyncio.run(scenario())
