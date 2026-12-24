"""Frozen local history sources for linear Session fork contracts."""
from __future__ import annotations

from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.agent.session_lifecycle as lifecycle_module
from src.agent.checkpoint_turns import acknowledge_turn_result
from src.core.workspace_manager import WorkspaceManager
from tests.test_session_checkpoint import build_session
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager, _save_task


async def history_source(monkeypatch, tmp_path, kind, *, tools=None):
    async def forbidden():
        raise AssertionError("original Task control must not run")
    control = StructuredTool.from_function(coroutine=forbidden, name="complete_node_task", description="Task control")
    tools = [control] if tools is None else tools
    source = build_session(monkeypatch, tmp_path, tools=tools, responses=[AIMessage(content="old answer"), AIMessage(content="original final")])
    source.model_id = "frozen-model"
    if kind == "workflow":
        source.runtime_scope = "workflow"
        source.workflow_id, source.task_id, source.node_id = "wf-retry", "task-retry", "writer"
    elif kind == "cron":
        source._checkpoint_kind = "cron"
    source.workspace_path = str(tmp_path / "workspaces" / source.session_id)
    Path(source.workspace_path).mkdir(parents=True)
    attachment = Path(source.workspace_path) / "attachment.txt"
    attachment.write_text("source bytes")
    recipient = {"kind": kind if kind in {"workflow", "cron"} else "session"}
    await source.send_message("old question", attachments=[{"name": "attachment.txt", "absolute_path": str(attachment)}], checkpoint_recipient=recipient)
    # Fixtures model a recipient that has saved each finished round already.
    await acknowledge_turn_result(source)
    await source.send_message("replace this", checkpoint_recipient=recipient)
    await acknowledge_turn_result(source)
    if kind == "cron":
        source.session_checkpoint["cron_source"] = {"job_id": "real-job-id", "session_id": source.session_id, "published": True, "settled": True}
    await source.async_save(force=True, strict=True)
    manager = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content="independent reply")]), tools)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
    manager._workspace_manager = WorkspaceManager(base_dir=str(tmp_path / "workspaces"))
    manager.register_runtime_session(source)
    workflow = None
    if kind == "workflow":
        workflow = _manager(tmp_path, monkeypatch)
        task = _save_task(workflow, task_status="completed", node_status="completed")
        task.node_states["writer"].session_id = source.session_id
        workflow._save_task(task)
        workflow._session_manager = manager
        manager._workflow_manager = workflow
        monkeypatch.setattr(workflow, "get_workflow_execution_policy", lambda _: "public")
    return manager, source, workflow
