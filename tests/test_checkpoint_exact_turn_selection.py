"""Exact Task bindings never fall through to a different native result."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
from langchain_core.messages import AIMessage

from src.agent.checkpoint_native_turns import find_workflow_turn
from src.agent.session_checkpoint import CheckpointNotResumable
from src.workflow.definition import WorkflowNode, NodeExecutionState
from src.workflow.failure_policy import RECOVERY_REISSUE_TRIGGER
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_session_checkpoint import build_session, native_saver, install_saver
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


@pytest.mark.parametrize("backend", ["sqlite"])
def test_missing_exact_task_turn_cannot_receive_other_same_round_output_or_usage(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            model = ScriptedModel(responses=[AIMessage(content="first result"), AIMessage(content="unrelated second result")])
            source = build_session(monkeypatch, tmp_path, responses=[])
            source.setup_graph(model, [])
            source.runtime_scope = "workflow"
            source.workflow_id, source.task_id, source.node_id = "wf-retry", "task-retry", "writer"
            recipient = {"kind": "workflow", "attempt_count": 1, "rejection_count": 0}
            await source.send_message("first input", checkpoint_recipient=recipient)
            old_turn, old_config = source.session_checkpoint["turn_id"], deepcopy(source._checkpoint_config())
            usage = deepcopy((await source._checkpoint_snapshot()).values["session_usage"])
            await source.send_message("second internal input", checkpoint_recipient=recipient)
            current_config = deepcopy(source._checkpoint_config())
            await saver.adelete_thread(old_config["configurable"]["thread_id"])
            runtime = prepare_manager(monkeypatch, ScriptedModel(responses=[]), [])
            runtime.register_runtime_session(source)
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = manager._engine._session_manager = runtime
            runtime._workflow_manager = manager
            node = WorkflowNode(id="writer", agent_type="test", auto_flow=True, enable_complete_node_task=False, output_variable="draft")
            task = _save_task(manager, task_status="running", node_status="running", node=node)
            state = task.node_states["writer"]
            state.session_id, state.checkpoint_turn_id = source.session_id, old_turn
            state.next_attempt_trigger, state.attempt_count = RECOVERY_REISSUE_TRIGGER, 1
            state.token_usage, state.token_usage_calls = usage["token_usage_cumulative"], usage["token_usage_calls"]
            before_json = (tmp_path / f"{source.session_id}.json").read_bytes()
            with pytest.raises(CheckpointNotResumable, match="不能替换"):
                await find_workflow_turn(source, state, workflow_id=task.workflow_id, task_id=task.task_id, node_id="writer")
            result = await manager._engine._execute_node(manager._task_definition(task), node, state, tmp_path,
                workflow_id=task.workflow_id, task_id=task.task_id, parameter_values={}, node_states=task.node_states)
            assert result.status == "failed" and result.error.startswith("checkpoint_resume_required:")
            assert result.checkpoint_turn_id == old_turn and not result.outputs and not result.summary
            assert result.token_usage_calls == usage["token_usage_calls"] and model.position == 2
            task.node_states["writer"] = result
            await manager._engine._save_task_state(task.workflow_id, task)
            assert manager._load_task(task.workflow_id, task.task_id).node_states["writer"].checkpoint_turn_id == old_turn
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before_json
            assert await saver.aget_tuple(current_config) is not None
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_current_reference_cannot_override_native_recipient_identity(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            source = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="native output")])
            source.runtime_scope = "workflow"
            source.workflow_id, source.task_id, source.node_id = "wf", "task", "writer"
            await source.send_message("input", checkpoint_recipient={"kind": "workflow", "attempt_count": 1, "rejection_count": 0})
            snapshot = await source._checkpoint_snapshot()
            base_metadata = deepcopy(snapshot.values["metadata"])
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            for bound in (False, True):
                for field, value in (
                    ("task_id", "wrong-task"),
                    ("node_id", "wrong-node"),
                    ("attempt_count", -1),
                    ("attempt_count", True),
                    ("attempt_count", 9),
                    ("rejection_count", 1),
                ):
                    metadata = deepcopy(base_metadata)
                    metadata["turn_recipient"][field] = value
                    await source.compiled_graph.aupdate_state(source._checkpoint_config(), {"metadata": metadata})
                    state = NodeExecutionState(node_id="writer", status="running", session_id=source.session_id, attempt_count=1)
                    state.checkpoint_turn_id = source.session_checkpoint["turn_id"] if bound else None
                    with pytest.raises(CheckpointNotResumable, match="不匹配"):
                        await find_workflow_turn(source, state, workflow_id="wf", task_id="task", node_id="writer")
                    assert (tmp_path / f"{source.session_id}.json").read_bytes() == before
                    assert await saver.aget_tuple(source._checkpoint_config()) is not None
    asyncio.run(scenario())


# Kills a real process at distinct feedback boundaries and checks durable
# recovery.
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("window", ["before-enqueue", "tool-pending"])
def test_feedback_binding_transition_sigkill_never_reuses_old_result_and_keeps_successful_sibling(tmp_path, backend, window):
    helper = Path(__file__).with_name("checkpoint_feedback_process.py")
    path = tmp_path / "feedback-crash"
    command = [sys.executable, str(helper), backend, str(path)]
    process = subprocess.Popen([*command, window], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 30
        while not (path / "ready").exists():
            if process.poll() is not None:
                output, error = process.communicate()
                pytest.fail(f"fixture exited: {output.decode()} {error.decode()}")
            assert time.monotonic() < deadline
            time.sleep(.02)
        expected = 2 if window == "before-enqueue" else 3
        assert len((path / "model-calls").read_text().splitlines()) == expected
        process.send_signal(signal.SIGKILL)
        process.communicate(timeout=5)
        assert process.returncode == -signal.SIGKILL
        resumed = subprocess.run([*command, "resume-" + window], capture_output=True, timeout=30)
        assert resumed.returncode == 0, f"{resumed.stdout.decode()} {resumed.stderr.decode()}"
        result = json.loads((path / "resumed.json").read_text())
        if window == "before-enqueue":
            assert not result["success"] and not (path / "success-calls").exists()
            assert len((path / "model-calls").read_text().splitlines()) == 2
        else:
            assert result["success"]
            assert len((path / "success-calls").read_text().splitlines()) == 1
            assert len((path / "pending-calls").read_text().splitlines()) == 2
            assert len((path / "model-calls").read_text().splitlines()) == 5
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
