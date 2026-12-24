from pathlib import Path

import pytest

from src import config
from src.core.workspace_manager import (
    WorkspaceManager,
    resolve_workspace_base_path,
    resolve_workflow_workspace_path,
)


@pytest.fixture
def workspace_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project_root = tmp_path / "project"
    data_root = tmp_path / "runtime-data"
    default_root = tmp_path / "default-workspaces"
    project_root.mkdir()
    data_root.mkdir()
    monkeypatch.setattr(config, "BASE_DIR", project_root)
    monkeypatch.setattr(config, "DATA_DIR", data_root)
    return (
        WorkspaceManager(base_dir=str(default_root)),
        project_root,
        data_root,
        default_root,
    )


def test_absolute_override_allows_external_data_dir(
    workspace_roots,
) -> None:
    manager, _, data_root, _ = workspace_roots
    override = data_root / "plugins" / "data" / "example-plugin" / "batches"

    resolved = manager.resolve_workflow_workspace(
        "teardown-l1",
        override=str(override),
    )

    assert resolved == override.resolve()
    assert resolved.is_dir()


def test_desktop_relative_workspace_root_uses_user_runtime_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_root = tmp_path / "desktop-user"
    monkeypatch.setattr(config, "DATA_DIR", user_root / "data")
    monkeypatch.setenv("DETERMINFLOW_DESKTOP", "1")

    resolved = resolve_workspace_base_path("projects/agent-workspaces")

    assert resolved == user_root / "projects" / "agent-workspaces"


def test_updating_workspace_root_only_affects_new_workspaces(tmp_path: Path) -> None:
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    manager = WorkspaceManager(base_dir=str(first_root))
    existing = manager.create_workspace("existing-session")

    manager.set_base_dir(second_root)
    created = manager.create_workspace("new-session")

    assert existing == first_root / "existing-session"
    assert manager.get_workspace("existing-session") == existing
    assert created == second_root / "new-session"


def test_pure_workspace_resolver_matches_runtime_without_creating_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path / "project"
    data_root = tmp_path / "runtime-data"
    default_root = tmp_path / "default-workspaces"
    project_root.mkdir()
    data_root.mkdir()
    monkeypatch.setattr(config, "BASE_DIR", project_root)
    monkeypatch.setattr(config, "DATA_DIR", data_root)

    override = "data/book/00000000-0000-0000-0000-000000000001"
    resolved = resolve_workflow_workspace_path(
        "rewrite",
        override=override,
        base_dir=default_root,
    )

    assert resolved == (project_root / override).resolve()
    assert not resolved.exists()

    runtime_resolved = WorkspaceManager(
        base_dir=str(default_root)
    ).resolve_workflow_workspace("rewrite", override=override)
    assert runtime_resolved == resolved
    assert runtime_resolved.is_dir()


def test_absolute_override_still_allows_project_root(
    workspace_roots,
) -> None:
    manager, project_root, _, _ = workspace_roots
    override = project_root / "data" / "legacy-workspace"

    resolved = manager.resolve_workflow_workspace(
        "legacy-workflow",
        override=str(override),
    )

    assert resolved == override.resolve()
    assert resolved.is_dir()


def test_absolute_override_rejects_arbitrary_external_path(
    workspace_roots,
) -> None:
    manager, _, _, default_root = workspace_roots
    outside = default_root.parent / "arbitrary-external" / "workspace"

    resolved = manager.resolve_workflow_workspace(
        "unsafe-workflow",
        override=str(outside),
    )

    assert resolved == default_root / "unsafe-workflow"
    assert not outside.exists()


def test_relative_override_cannot_escape_to_external_data_dir(
    workspace_roots,
) -> None:
    manager, project_root, data_root, default_root = workspace_roots
    relative_escape = Path("..") / data_root.name / "plugin-workspace"
    assert (project_root / relative_escape).resolve().is_relative_to(data_root)

    resolved = manager.resolve_workflow_workspace(
        "relative-escape",
        override=str(relative_escape),
    )

    assert resolved == default_root / "relative-escape"
    assert not (data_root / "plugin-workspace").exists()


def test_absolute_override_rejects_symlink_escape_from_data_dir(
    workspace_roots,
) -> None:
    manager, _, data_root, default_root = workspace_roots
    outside = default_root.parent / "outside"
    outside.mkdir()
    link = data_root / "plugin-data-link"
    link.symlink_to(outside, target_is_directory=True)

    resolved = manager.resolve_workflow_workspace(
        "symlink-escape",
        override=str(link / "batches"),
    )

    assert resolved == default_root / "symlink-escape"
    assert not (outside / "batches").exists()


from langchain_core.messages import ToolMessage

from src.core.tool_outcome import tool_result_status


# Structured errors, ToolMessage errors and legacy rejection signals fail.
# Explicit cancellation and declined tasks stay distinct from completed
# actions, gateway observation wrappers and queries returning failed tasks.
@pytest.mark.parametrize("output,expected", [
    (ToolMessage(content="unstructured failure", status="error", tool_call_id="t"), "failed"),
    # Pre-envelope user decisions and the gateway observation wrapper are no longer recognized.
    ({"ok": False, "error": {"code": "rejected_by_user"}}, "failed"),
    ({"kind": "observation", "output": {"ok": False, "error": {"code": "revision_requested"}}}, "completed"),
    ({"ok": False, "error": {"code": "workspace_forbidden"}}, "failed"),
    ({"ok": True, "status": "declined"}, "cancelled"),
    ({"ok": True, "status": "done", "data": {}}, "completed"),
    ({"ok": False, "error": {"code": "cancelled", "reason": "interrupted"}}, "cancelled"),
    ({"ok": False, "error": {"code": "not_found", "reason": "chapter_not_found"}}, "failed"),
    (ToolMessage(content='{"error":{"code":"workspace_forbidden"}}', tool_call_id="t"), "failed"),
    ({"ok": True, "kind": "observation", "output": {"ok": False}}, "completed"),
    ({"ok": True, "output": {"status": "failed", "error": "task failed"}}, "completed"),
    ({"tasks": [{"status": "failed"}]}, "completed"),
])
def test_tool_outcome_does_not_confuse_query_with_task_state(output, expected):
    assert tool_result_status(output) == expected
