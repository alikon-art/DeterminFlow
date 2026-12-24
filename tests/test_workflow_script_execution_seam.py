"""Characterization and seam tests for ScriptNode and WorkflowTask execution_target."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

import src.config as config
import src.core.execution.resolver as resolver
from src.workflow.definition import (
    NodeExecutionState,
    WorkflowDef,
    WorkflowNode,
    WorkflowTask,
)
from src.workflow.engine import WorkflowEngine
from src.workflow.nodes import registry as node_registry
from src.workflow.nodes import script as script_module
from src.workflow.nodes.base import BaseNodePlugin, NodeContext, NodeResult
from src.workflow.nodes.script import ScriptNode
from src.workflow.nodes.subprocess import SubprocessNode


def test_script_timeout_preserves_partial_output(tmp_path, monkeypatch):
    workflow_id = "wf-script-timeout-char"
    script_dir = tmp_path / "workflows" / workflow_id / "script"
    script_dir.mkdir(parents=True)
    (script_dir / "slow.py").write_text(
        "import sys, time\n"
        "sys.stdout.write('partial-stdout-before-timeout\\n')\n"
        "sys.stdout.flush()\n"
        "sys.stderr.write('partial-stderr-before-timeout\\n')\n"
        "sys.stderr.flush()\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(config, "WORKFLOWS_DIR", tmp_path / "workflows")

    node = WorkflowNode(
        id="script_slow",
        node_type="script",
        node_params={
            "script_type": "python",
            "script_name": "slow",
            "timeout": "1",
        },
    )
    ctx = NodeContext(
        definition=WorkflowDef(workflow_id=workflow_id),
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        shared_ws=workspace,
        workflow_id=workflow_id,
        task_id="task-timeout-char",
    )

    result = asyncio.run(ScriptNode().execute(ctx))

    assert result.status == "failed"
    assert result.error == "脚本执行超时（超过 1s）"
    assert result.stdout == "partial-stdout-before-timeout\n"
    assert result.stderr == "partial-stderr-before-timeout\n"


def test_missing_interpreter_engine_error_message(tmp_path, monkeypatch):
    workflow_id = "wf-script-missing-interp-char"
    script_dir = tmp_path / "workflows" / workflow_id / "script"
    script_dir.mkdir(parents=True)
    (script_dir / "noop.sh").write_text("echo hello\n", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    missing_interpreter = str(tmp_path / "no-such-interpreter")
    monkeypatch.setattr(config, "WORKFLOWS_DIR", tmp_path / "workflows")
    monkeypatch.setattr(
        script_module,
        "_INTERPRETER_MAP",
        {"shell": missing_interpreter, "python": sys.executable},
    )

    node = WorkflowNode(
        id="script_missing_interp",
        node_type="script",
        node_params={
            "script_type": "shell",
            "script_name": "noop",
        },
    )
    definition = WorkflowDef(workflow_id=workflow_id, nodes=[node])
    engine = WorkflowEngine(session_manager=None)

    state = asyncio.run(
        engine._execute_node(
            definition,
            node,
            NodeExecutionState(node_id=node.id),
            workspace,
            workflow_id=workflow_id,
            task_id="task-missing-interp-char",
        )
    )

    assert state.status == "failed"
    assert state.error == f"[Errno 2] No such file or directory: {missing_interpreter!r}"


def test_workflow_task_default_execution_target_keeps_byte_identical_json():
    task = WorkflowTask(
        task_id="task-fixed-1",
        workflow_id="wf-fixed-1",
        name="Fixed Task",
        status="running",
        created_at="2026-12-13T00:00:00+00:00",
        updated_at="2026-12-13T00:00:00+00:00",
    )
    serialized = task.to_dict()
    expected = {
        "task_id": "task-fixed-1",
        "storage_revision": 0,
        "workflow_id": "wf-fixed-1",
        "name": "Fixed Task",
        "status": "running",
        "current_node_id": None,
        "created_at": "2026-12-13T00:00:00+00:00",
        "updated_at": "2026-12-13T00:00:00+00:00",
        "started_at": None,
        "completed_at": None,
        "node_states": {},
        "snapshot_definition": None,
        "parameter_values": {},
        "snapshot_variables": None,
        "main_session_id": None,
        "main_takeover": False,
        "disabled_node_ids": [],
        "scheme_id": None,
        "workspace_override": None,
        "workspace_mode": "legacy_shared",
        "workspace_ref": None,
        "control_flow_state": {},
        "executor_id": None,
        "executor_epoch": None,
    }
    assert "execution_target" not in serialized
    assert json.dumps(serialized, ensure_ascii=False).encode("utf-8") == json.dumps(
        expected, ensure_ascii=False,
    ).encode("utf-8")
    loaded = WorkflowTask.from_dict(expected)
    assert loaded.execution_target == "local"


def test_workflow_task_non_default_execution_target_round_trips():
    task = WorkflowTask(
        task_id="task-remote-1",
        workflow_id="wf-remote-1",
        name="Remote Task",
        execution_target="remote-runner",
    )
    serialized = task.to_dict()
    assert serialized["execution_target"] == "remote-runner"
    loaded = WorkflowTask.from_dict(serialized)
    assert loaded.execution_target == "remote-runner"


def test_execution_flow_propagates_task_execution_target_to_node_context(tmp_path, monkeypatch):
    seen_targets: list[str] = []

    class _ProbeNode(BaseNodePlugin):
        node_type = "probe_target"
        label = "Probe"

        async def execute(self, ctx: NodeContext) -> NodeResult:
            seen_targets.append(ctx.execution_target)
            return NodeResult(status="success", summary="ok")

    original_get = node_registry.get
    monkeypatch.setattr(
        node_registry,
        "get",
        lambda node_type: _ProbeNode if node_type == "probe_target" else original_get(node_type),
    )

    node = WorkflowNode(id="n1", node_type="probe_target")
    definition = WorkflowDef(workflow_id="wf-propagate", nodes=[node])
    task = WorkflowTask(
        task_id="task-propagate",
        workflow_id="wf-propagate",
        execution_target="custom-target",
        node_states={"n1": NodeExecutionState(node_id="n1")},
    )
    engine = WorkflowEngine(session_manager=None)

    async def _noop_save(*_args, **_kwargs):
        return None

    monkeypatch.setattr(engine, "_save_task_state", _noop_save)
    monkeypatch.setattr(engine, "_push_wf_task_update", lambda *_args, **_kwargs: None)

    outcome = asyncio.run(
        engine._execute_node_sequence(
            definition,
            task,
            ["n1"],
            set(),
            tmp_path,
            "",
            None,
            False,
        )
    )
    assert outcome == "completed"
    assert seen_targets == ["custom-target"]


def test_subprocess_node_inherits_parent_execution_target(tmp_path, monkeypatch):
    seen_targets: list[str] = []

    class _ChildProbeNode(BaseNodePlugin):
        node_type = "child_probe_target"
        label = "Child Probe"

        async def execute(self, ctx: NodeContext) -> NodeResult:
            seen_targets.append(ctx.execution_target)
            return NodeResult(status="success", summary="child-ok")

    original_get = node_registry.get
    monkeypatch.setattr(
        node_registry,
        "get",
        lambda node_type: _ChildProbeNode if node_type == "child_probe_target" else original_get(node_type),
    )

    child_node = WorkflowNode(id="c1", node_type="child_probe_target")
    child_def = WorkflowDef(workflow_id="wf-child", nodes=[child_node])
    parent_node = WorkflowNode(id="sub1", node_type="subprocess")
    parent_def = WorkflowDef(workflow_id="wf-parent", nodes=[parent_node])
    parent_state = NodeExecutionState(node_id="sub1")
    parent_ctx = NodeContext(
        definition=parent_def,
        node_def=parent_node,
        node_state=parent_state,
        shared_ws=tmp_path,
        session_ws_path=str(tmp_path),
        workflow_id="wf-parent",
        task_id="task-parent",
        execution_target="inherited-target",
    )

    sub = SubprocessNode()
    error = asyncio.run(
        sub._execute_child_plan(
            child_def=child_def,
            execution_plan=[{"type": "node", "node_id": "c1"}],
            sub_params={},
            sub_variables=[],
            child_disabled_ids=set(),
            condition_choices={},
            parent_ctx=parent_ctx,
            child_states=parent_state.child_states,
            workflow_id="wf-parent",
            task_id="task-parent",
        )
    )
    assert error == ""
    assert seen_targets == ["inherited-target"]


def test_script_node_passes_target_and_empty_workspace_when_shared_ws_is_none(tmp_path, monkeypatch):
    workflow_id = "wf-script-none-ws"
    script_dir = tmp_path / "workflows" / workflow_id / "script"
    script_dir.mkdir(parents=True)
    (script_dir / "echo.py").write_text("print('ok')\n", encoding="utf-8")
    monkeypatch.setattr(config, "WORKFLOWS_DIR", tmp_path / "workflows")

    captured: list[tuple[str, str]] = []
    real_resolver = resolver.execution_environment_for_target

    def _spy_resolver(target: str, *, workspace_path: str, run_io=None):
        captured.append((target, workspace_path))
        return real_resolver(target, workspace_path=workspace_path, run_io=run_io)

    monkeypatch.setattr(script_module, "execution_environment_for_target", _spy_resolver)

    node = WorkflowNode(
        id="script_none_ws",
        node_type="script",
        node_params={"script_type": "python", "script_name": "echo"},
    )
    ctx = NodeContext(
        definition=WorkflowDef(workflow_id=workflow_id),
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        shared_ws=None,
        workflow_id=workflow_id,
        task_id="task-none-ws",
        execution_target="remote-unsupported",
    )

    with pytest.raises(ValueError, match="Unsupported execution target: 'remote-unsupported'"):
        asyncio.run(ScriptNode().execute(ctx))
    assert captured == [("remote-unsupported", "")]
