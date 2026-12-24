"""An in-flight recovery must remain terminal when the process restarts."""
from __future__ import annotations

import asyncio
import json

import pytest

from src.core.moderation_recovery import mark_recovery_submitted
from src.workflow.definition import WorkflowDef, WorkflowNode
from src.workflow.failure_policy import can_auto_retry
from src.workflow.runtime_models import NodeExecutionState, WorkflowTask
from src.workflow.task_recovery import WorkflowTaskRecoveryMixin


@pytest.mark.parametrize("nested", [False, True])
def test_restart_does_not_reissue_submitted_moderation_recovery(nested):
    submitted = mark_recovery_submitted({
        "version": 1, "reason": "upstream_moderation",
        "source_request_id": "gateway-original", "eligible": True,
        "fallback_used": False, "terminal": False, "phase": "pending",
    })
    state = NodeExecutionState(
        node_id="writer", status="running", attempt_count=2,
        automatic_retry_count=1, next_attempt_trigger="auto_retry",
        moderation_recovery=submitted,
    )
    if nested:
        state = NodeExecutionState(
            node_id="writer", status="running", attempt_count=1,
            child_states={"child": state},
        )
    task = WorkflowTask.from_dict(json.loads(json.dumps(WorkflowTask(
        workflow_id="wf-recovery", task_id="task-recovery", status="running",
        node_states={"writer": state},
    ).to_dict())))
    node = WorkflowNode(id="writer", node_type="agent", auto_retry_count=3)
    definition = WorkflowDef(workflow_id="wf-recovery", nodes=[node])
    recovery = WorkflowTaskRecoveryMixin()
    asyncio.run(recovery._recover_interrupted_nodes(task, definition))
    stopped = task.node_states["writer"]
    assert stopped.status == "failed"
    assert not can_auto_retry(node, stopped)
    assert stopped.next_retry_at is None
    source = stopped.child_states["child"] if nested else stopped
    assert source.moderation_recovery["phase"] == "submitted"
    assert source.moderation_recovery["source_request_id"] == "gateway-original"
    assert source.attempt_history[-1]["moderation_recovery"]["phase"] == "submitted"
