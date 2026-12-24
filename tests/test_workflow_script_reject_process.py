from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
import shlex
import sys
from types import SimpleNamespace

import pytest

import src.config as config
from src.workflow.definition import (
    NodeExecutionState,
    WorkflowDef,
    WorkflowEdge,
    WorkflowNode,
    WorkflowTask,
)
from src.workflow.engine import WorkflowEngine
from src.workflow.execution_flow import _retract_rejected_node_outputs
from src.workflow.failure_policy import activate_scheduled_retry
from src.workflow.nodes.base import NodeContext
from src.workflow.nodes.script import (
    ScriptNode,
    _parse_reject_upstream,
    _terminate_process_tree,
)
from src.workflow.token_usage import aggregate_token_usage


def test_retract_rejected_agent_outputs_restores_inputs_and_removes_file(
    tmp_path,
):
    artifact = tmp_path / "rejected.json"
    artifact.write_text('{"body":"rejected"}', encoding="utf-8")
    state = NodeExecutionState(
        node_id="agent_l1",
        input_snapshot={"draft": "original"},
        outputs={
            "draft": "rejected",
            "generated_only": "rejected value",
            "_output_file": str(artifact),
        },
    )
    parameter_values = {
        "draft": "rejected",
        "generated_only": "rejected value",
        "_output_file": str(artifact),
        "unrelated": "keep",
    }

    _retract_rejected_node_outputs(parameter_values, state, tmp_path)

    assert parameter_values == {
        "draft": "original",
        "unrelated": "keep",
    }
    assert not artifact.exists()


def test_parse_reject_upstream_with_target():
    parsed = _parse_reject_upstream(
        '<WF_REJECT_UPSTREAM target="agent_l1">字段缺失</WF_REJECT_UPSTREAM>'
    )

    assert parsed == ("字段缺失", "agent_l1")


# 100 attempts at 0.01s is the original one-second read budget. An empty
# file is not a pid; existence alone must not end the wait.
_CHILD_PID_ATTEMPTS = 100
_CHILD_PID_INTERVAL_SECONDS = 0.01


async def _read_child_pid(path) -> int:
    """Wait until the shell has written a pid, not merely created the file.

    ``echo $! > file`` truncates the file before the write becomes visible.
    Treating existence as a complete pid parses an empty string.
    """
    last = ""
    for _ in range(_CHILD_PID_ATTEMPTS):
        if path.exists():
            last = path.read_text(encoding="utf-8")
            text = last.strip()
            if text.isdigit():
                return int(text)
        await asyncio.sleep(_CHILD_PID_INTERVAL_SECONDS)
    raise AssertionError(f"child pid file was not ready: {last!r}")


def test_read_child_pid_waits_until_empty_file_contains_digits(tmp_path):
    """An empty pid file is the truncated shell write, not a finished pid."""
    assert _CHILD_PID_ATTEMPTS * _CHILD_PID_INTERVAL_SECONDS == 1.0

    async def scenario():
        path = tmp_path / "child.pid"
        path.write_text("", encoding="utf-8")
        observed_empty = False

        async def publish_pid():
            nonlocal observed_empty
            for _ in range(50):
                if path.exists() and path.read_text(encoding="utf-8") == "":
                    observed_empty = True
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            path.write_text("4242\n", encoding="utf-8")

        publisher = asyncio.create_task(publish_pid())
        try:
            pid = await _read_child_pid(path)
        finally:
            await publisher
        assert observed_empty is True
        assert pid == 4242

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform == "win32", reason="Unix process-group assertion")
def test_script_process_tree_is_terminated_on_task_cancel(tmp_path):
    async def scenario():
        child_pid_file = tmp_path / "child.pid"
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            f"sleep 60 & echo $! > {shlex.quote(str(child_pid_file))}; wait",
            start_new_session=True,
        )
        child_pid = await _read_child_pid(child_pid_file)

        await _terminate_process_tree(process, grace_seconds=0.1)

        assert process.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

    asyncio.run(scenario())


@pytest.mark.skipif(sys.platform == "win32", reason="Unix process-tree assertion")
def test_executor_script_tree_is_terminated_without_killing_executor_group(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("DETERMINFLOW_RUNTIME_ROLE", "workflow-executor")

    async def scenario():
        child_pid_file = tmp_path / "executor-child.pid"
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            f"sleep 60 & echo $! > {shlex.quote(str(child_pid_file))}; wait",
            process_group=0,
        )
        child_pid = await _read_child_pid(child_pid_file)

        await _terminate_process_tree(process, grace_seconds=0.1)

        assert process.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)

    asyncio.run(scenario())


def test_script_node_reject_protocol_calls_callback(tmp_path, monkeypatch):
    workflow_id = "wf-test-script-reject"
    script_dir = tmp_path / "workflows" / workflow_id / "script"
    script_dir.mkdir(parents=True)
    script_file = script_dir / "validator.py"
    script_file.write_text(
        "print('<WF_REJECT_UPSTREAM target=\"agent_l1\">plot_point 不能为空</WF_REJECT_UPSTREAM>')\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(config, "WORKFLOWS_DIR", tmp_path / "workflows")

    calls: list[tuple[str, str, str]] = []

    def on_reject(session_id: str, reason: str, target_node_id: str):
        calls.append((session_id, reason, target_node_id))
        return {"success": True, "message": "已打回"}

    node = WorkflowNode(
        id="script_validate",
        node_type="script",
        node_params={
            "script_type": "python",
            "script_name": "validator",
            "enable_reject_upstream": True,
            "max_reject_count": 2,
        },
    )
    ctx = NodeContext(
        definition=WorkflowDef(workflow_id=workflow_id),
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        shared_ws=workspace,
        workflow_id=workflow_id,
        task_id="task-test",
        on_reject_upstream=on_reject,
    )

    result = asyncio.run(ScriptNode().execute(ctx))

    assert result.status == "failed"
    assert "已打回" in result.error
    assert calls == [("script:script_validate", "plot_point 不能为空", "agent_l1")]


def test_script_node_reject_protocol_requires_opt_in(tmp_path, monkeypatch):
    workflow_id = "wf-test-script-reject-disabled"
    script_dir = tmp_path / "workflows" / workflow_id / "script"
    script_dir.mkdir(parents=True)
    (script_dir / "validator.py").write_text(
        "print('<WF_REJECT_UPSTREAM>字段缺失</WF_REJECT_UPSTREAM>')\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(config, "WORKFLOWS_DIR", tmp_path / "workflows")

    node = WorkflowNode(
        id="script_validate",
        node_type="script",
        node_params={
            "script_type": "python",
            "script_name": "validator",
            "enable_reject_upstream": False,
        },
    )
    ctx = NodeContext(
        definition=WorkflowDef(workflow_id=workflow_id),
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        shared_ws=workspace,
        workflow_id=workflow_id,
        task_id="task-test",
        on_reject_upstream=lambda *_args: {"success": True},
    )

    result = asyncio.run(ScriptNode().execute(ctx))

    assert result.status == "failed"
    assert "未开启 enable_reject_upstream" in result.error


def test_inline_script_receives_workflow_owner_environment(tmp_path, monkeypatch):
    workflow_id = "wf-plugin-environment"
    script_dir = tmp_path / "workflows" / workflow_id / "script"
    script_dir.mkdir(parents=True)
    (script_dir / "capture.py").write_text(
        "import os\n"
        "print('<script_out>' + os.environ['PLUGIN_DB_HOST'] + '</script_out>')\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setattr(config, "WORKFLOWS_DIR", tmp_path / "workflows")
    node = WorkflowNode(
        id="capture",
        node_type="script",
        node_params={
            "script_type": "python",
            "script_name": "capture",
        },
    )

    result = asyncio.run(ScriptNode().execute(NodeContext(
        definition=WorkflowDef(workflow_id=workflow_id),
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        shared_ws=workspace,
        workflow_id=workflow_id,
        task_id="task-plugin-environment",
        owner_environment={"PLUGIN_DB_HOST": "database.internal"},
    )))

    assert result.status == "success"
    assert result.summary == "database.internal"


def test_script_node_argv_preserves_dynamic_values_exactly(tmp_path, monkeypatch):
    workflow_id = "wf-test-script-argv"
    script_dir = tmp_path / "workflows" / workflow_id / "script"
    script_dir.mkdir(parents=True)
    (script_dir / "capture.py").write_text(
        "import json\n"
        "import sys\n"
        "print('<script_out>' + json.dumps(sys.argv[1:], ensure_ascii=False) + '</script_out>')\n",
        encoding="utf-8",
    )
    workspace = tmp_path / "workspace with spaces"
    workspace.mkdir()
    monkeypatch.setattr(config, "WORKFLOWS_DIR", tmp_path / "workflows")
    values = {
        "title": "Hero's Return",
        "author": "Jane Q. Author",
        "metadata": '{"quote":"\\"Hello\\"","owner":"O\'Brien"}',
        "path": "inputs/chapter one's draft.md",
    }
    node = WorkflowNode(
        id="script_capture",
        node_type="script",
        node_params={
            "script_type": "python",
            "script_name": "capture",
            "script_argv": [
                "--title", "{{title}}",
                "--author", "{{author}}",
                "--metadata", "{{metadata}}",
                "--path", "{{path}}",
            ],
        },
    )
    definition = WorkflowDef(workflow_id=workflow_id, nodes=[node])
    ctx = NodeContext(
        definition=definition,
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        shared_ws=workspace,
        parameter_values=values,
        workflow_id=workflow_id,
        task_id="task-test",
    )

    result = asyncio.run(ScriptNode().execute(ctx))

    assert result.status == "success"
    assert json.loads(result.summary) == [
        "--title", values["title"],
        "--author", values["author"],
        "--metadata", values["metadata"],
        "--path", values["path"],
    ]


def test_script_node_rejects_non_string_argv(tmp_path):
    node = WorkflowNode(
        id="script_invalid_argv",
        node_type="script",
        node_params={
            "script_type": "python",
            "script_name": "capture",
            "script_argv": ["--count", 3],
        },
    )
    ctx = NodeContext(
        definition=WorkflowDef(workflow_id="wf-invalid-argv", nodes=[node]),
        node_def=node,
        node_state=NodeExecutionState(node_id=node.id),
        shared_ws=tmp_path,
        workflow_id="wf-invalid-argv",
        task_id="task-test",
    )

    result = asyncio.run(ScriptNode().execute(ctx))

    assert result.status == "failed"
    assert result.error == "script_argv 必须是字符串数组"


def test_variable_references_include_nested_script_argv():
    node = WorkflowNode(
        id="script_capture",
        node_type="script",
        node_params={
            "script_argv": ["--title", "{{title}}", {"nested": "{{metadata}}"}],
        },
    )
    definition = WorkflowDef(workflow_id="wf-variable-references", nodes=[node])

    assert definition.get_variable_references() == {
        "metadata": ["script_capture"],
        "title": ["script_capture"],
    }
