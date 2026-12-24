import asyncio
from types import SimpleNamespace

import pytest

from src.workflow.output_artifacts import clear_output_before_attempt


def node(path="cache/{{_system.task_id}}/output.json", *, enabled=True, save=True):
    return SimpleNamespace(
        node_params={"clear_output_before_attempt": enabled},
        save_output_to_file=save,
        output_file_path=path,
    )


def run(definition, workspace):
    asyncio.run(clear_output_before_attempt(definition, {"_system.task_id": "task"}, str(workspace)))


def test_each_opted_in_attempt_starts_without_previous_output(tmp_path):
    target = tmp_path / "cache/task/output.json"
    target.parent.mkdir(parents=True)
    for content in ("old success", "failed partial"):
        target.write_text(content)
        run(node(), tmp_path)
        assert not target.exists()
    run(node(), tmp_path)


@pytest.mark.parametrize("enabled", [False, "true", None])
def test_existing_agents_keep_their_output_by_default(tmp_path, enabled):
    target = tmp_path / "output.json"
    target.write_text("previous")
    run(node("output.json", enabled=enabled), tmp_path)
    assert target.read_text() == "previous"


@pytest.mark.parametrize("path", ["../outside.json", "{{unresolved}}/output.json", ""])
def test_cleanup_rejects_unsafe_or_unresolved_paths(tmp_path, path):
    with pytest.raises(ValueError):
        run(node(path), tmp_path)


def test_cleanup_rejects_symlink_and_preserves_target(tmp_path):
    target = tmp_path / "target.json"
    target.write_text("kept")
    (tmp_path / "output.json").symlink_to(target)
    with pytest.raises(ValueError, match="symbolic"):
        run(node("output.json"), tmp_path)
    assert target.read_text() == "kept"


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("linked_part", ["cache", "cache/task"])
def test_cleanup_rejects_ancestor_symlink_and_preserves_target(tmp_path, absolute, linked_part):
    other = tmp_path / "other"
    target = other / ("task/output.json" if linked_part == "cache" else "output.json")
    target.parent.mkdir(parents=True)
    target.write_text("kept")
    link = tmp_path / linked_part
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(other, target_is_directory=True)
    path = "cache/task/output.json"
    with pytest.raises(ValueError, match="symbolic"):
        run(node(str(tmp_path / path) if absolute else path), tmp_path)
    assert target.read_text() == "kept"


def test_cleanup_rejects_symlink_before_parent_traversal(tmp_path):
    target = tmp_path / "other/output.json"
    (tmp_path / "other/nested").mkdir(parents=True)
    target.write_text("kept")
    (tmp_path / "link").symlink_to(tmp_path / "other/nested", target_is_directory=True)
    with pytest.raises(ValueError):
        run(node("link/../output.json"), tmp_path)
    assert target.read_text() == "kept"


def test_cleanup_supports_absolute_path_and_workspace_alias(tmp_path):
    workspace = tmp_path / "real"
    workspace.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(workspace, target_is_directory=True)
    for root, output in ((workspace, workspace), (alias, alias), (alias, workspace)):
        target = workspace / "output.json"
        target.write_text("previous")
        run(node(str(output / "output.json")), root)
        assert not target.exists()


def test_cleanup_rejects_directory_and_non_file_node(tmp_path):
    (tmp_path / "output.json").mkdir()
    with pytest.raises(OSError):
        run(node("output.json"), tmp_path)
    with pytest.raises(ValueError):
        run(node("output.json", save=False), tmp_path)


def test_agent_clears_before_prompt_read_failure(tmp_path):
    from src.workflow.definition import NodeExecutionState, WorkflowDef, WorkflowNode, WorkflowVariable
    from src.workflow.nodes.agent import AgentNode
    from src.workflow.nodes.base import NodeContext

    target = tmp_path / "output.json"
    target.write_text("previous success")
    agent = WorkflowNode(id="agent", label="agent", node_type="agent", node_params={"clear_output_before_attempt": True}, save_output_to_file=True, output_file_path="output.json", first_message="{{required_file}}")
    definition = WorkflowDef(workflow_id="test", name="test", nodes=[agent], variables=[WorkflowVariable(key="required_file", type="file", required=True)])
    ctx = NodeContext(definition=definition, node_def=agent, node_state=NodeExecutionState(node_id="agent"), parameter_values={"required_file": "missing.md"}, shared_ws=tmp_path)
    with pytest.raises(FileNotFoundError):
        asyncio.run(AgentNode().execute(ctx))
    assert not target.exists()


def test_cleanup_cannot_delete_a_file_variable_source(tmp_path):
    source = tmp_path / "input.md"
    source.write_text("output.json")
    with pytest.raises(ValueError, match="unresolved"):
        asyncio.run(clear_output_before_attempt(
            node("{{alias}}"), {"source_file": "input.md", "alias": "{{source_file}}"},
            str(tmp_path), [{"key": "source_file", "type": "file"}],
        ))
    assert source.read_text() == "output.json"


def test_failed_cleanup_can_retry_but_can_never_auto_skip():
    from src.workflow.definition import NodeExecutionState, WorkflowNode
    from src.workflow.failure_policy import can_auto_retry, should_auto_skip
    from src.workflow.output_artifacts import OUTPUT_CLEANUP_ERROR_PREFIX

    definition = WorkflowNode(id="agent", auto_retry_count=1, fail_auto_skip=True)
    state = NodeExecutionState(node_id="agent", status="failed", error=OUTPUT_CLEANUP_ERROR_PREFIX + " denied")
    assert can_auto_retry(definition, state)
    assert not should_auto_skip(definition, state)
    state.automatic_retry_count = 1
    assert not can_auto_retry(definition, state)
    assert not should_auto_skip(definition, state)
