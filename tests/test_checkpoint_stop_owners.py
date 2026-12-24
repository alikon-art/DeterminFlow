"""Stop/status keep the existing detached and Workflow ownership boundaries."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool

from src.agent.session_checkpoint import CheckpointNotResumable
from src.agent.session_manager import SessionManager
from src.extension_host.tool_registry import ExtensionToolRegistry
from src.tools.registry import ToolRegistry
from src.workflow.definition import WorkflowNode
from src.workflow.executor_protocol import ExecutorIdentity
from tests.test_session_checkpoint import build_session, install_saver, native_saver
from tests.test_workflow_task_recovery import _manager, _save_task


@pytest.mark.parametrize("backend", ["sqlite"])
def test_inline_workflow_control_requires_exact_owner_without_invoke_lock(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session = build_session(monkeypatch, tmp_path)
            session.runtime_scope = "workflow"
            session.workflow_id, session.task_id, session.node_id = "wf-retry", "task-retry", "writer"
            runtime = SessionManager()
            runtime.register_runtime_session(session)
            manager = _manager(tmp_path, monkeypatch)
            manager._session_manager = runtime
            runtime._workflow_manager = manager
            task = _save_task(manager, task_status="running", node_status="running", node=WorkflowNode(id="writer"))
            task.node_states["writer"].session_id = session.session_id
            manager._save_task(task)
            called = []

            async def stop():
                called.append("stop")
                return {"success": True, "control_state": "stopping"}

            monkeypatch.setattr(session, "stop_checkpoint", stop)
            async with session._invoke_lock:
                result = await asyncio.wait_for(manager.stop_checkpoint_session("wf-retry", "task-retry", "writer", session.session_id), .2)
            assert result["control_state"] == "stopping" and called == ["stop"]
            assert (await manager.stop_checkpoint_session("wf-retry", "task-retry", "other", session.session_id))["error"] == "checkpoint_owner_mismatch"
            assert (await manager.stop_checkpoint_session("wf-retry", "task-retry", "writer", "other-session"))["error"] == "checkpoint_owner_mismatch"
            monkeypatch.setattr(manager, "get_workflow_execution_policy", lambda _id: "service")
            with pytest.raises(CheckpointNotResumable, match="业务 API"):
                await runtime.stop_checkpoint_session(session.session_id)
            # The trusted business owner uses the same Workflow method after
            # its existing authorization rather than a generic Session bypass.
            assert (await manager.stop_checkpoint_session("wf-retry", "task-retry", "writer", session.session_id))["success"]
            manager._local_executor_identity = ExecutorIdentity("other-executor", "other-epoch")
            assert (await manager.checkpoint_session_status("wf-retry", "task-retry", "writer", session.session_id))["error"] == "executor_epoch_stale"
    asyncio.run(scenario())


def test_plugin_registry_rejects_non_structured_basetool_without_changing_contract(tmp_path, caplog):
    class SyncBaseTool(BaseTool):
        name: str = "bare_base"
        description: str = "Unsupported plugin contract"

        def _run(self):
            pytest.fail("rejected plugin must not run")

    registry = ToolRegistry(tmp_path / "groups.json")
    owner = ExtensionToolRegistry(registry, "fake-plugin")
    owner.register_factory("bare_base", lambda **deps: SyncBaseTool(), "bare", {})
    assert registry.instantiate("bare_base") is None
    assert "非 StructuredTool" in caplog.text


@pytest.mark.parametrize("backend", ["sqlite"])
def test_managed_plugin_sync_keeps_declared_native_callbacks(monkeypatch, tmp_path, backend):
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import ToolMessage

    class Callback(BaseCallbackHandler):
        def on_tool_start(self, serialized, input_str, **kwargs):
            observed.append(("start", serialized["name"], kwargs["tool_call_id"]))

        def on_tool_end(self, output, **kwargs):
            assert isinstance(output, ToolMessage)
            observed.append(("end", output.name, output.tool_call_id))

    observed = []

    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            raw = StructuredTool.from_function(func=lambda: "same result", name="plugin_sync", description="Fake plugin sync", callbacks=[Callback()])
            registry = ToolRegistry(tmp_path / "groups.json")
            registry.register_from_structured_tool(raw, factory=lambda **kwargs: raw, owner="fake-plugin")
            tool = registry.instantiate(raw.name)
            session = build_session(monkeypatch, tmp_path, tools=[tool], responses=[AIMessage(content="", tool_calls=[
                {"id": "callback-id", "name": raw.name, "args": {}},
            ]), AIMessage(content="done")])
            assert await session.send_message("original") == "done"
            assert observed == [("start", "plugin_sync", "callback-id"), ("end", "plugin_sync", "callback-id")]
    asyncio.run(scenario())


def test_workflow_control_delegates_to_existing_executor_and_epoch(monkeypatch, tmp_path):
    manager = _manager(tmp_path, monkeypatch)
    task = _save_task(manager, task_status="running", node_status="running")
    task.executor_id, task.executor_epoch = "workflow-executor-1", "original-epoch"
    manager._save_task(task)
    calls = []

    async def call(operation, **arguments):
        calls.append((operation, arguments))
        return {"success": True, "control_state": "stopping"}

    client = SimpleNamespace(identity=ExecutorIdentity(task.executor_id, task.executor_epoch), call=call)
    delegate = SimpleNamespace(client_for=lambda key: client)
    manager.attach_execution_delegate(delegate)

    async def scenario():
        assert (await manager.stop_checkpoint_session(task.workflow_id, task.task_id, "writer", "session-old"))["success"]
        assert (await manager.checkpoint_session_status(task.workflow_id, task.task_id, "writer", "session-old"))["success"]
        assert [item[0] for item in calls] == ["stop_checkpoint_session", "checkpoint_session_status"]
        assert calls[0][1] == dict(workflow_id=task.workflow_id, task_id=task.task_id, node_id="writer", session_id="session-old")
        current = manager._load_task(task.workflow_id, task.task_id)
        assert (current.executor_id, current.executor_epoch) == (task.executor_id, task.executor_epoch)
        client.identity = ExecutorIdentity(task.executor_id, "new-epoch")
        assert (await manager.stop_checkpoint_session(task.workflow_id, task.task_id, "writer", "session-old"))["error"] == "executor_epoch_stale"
    asyncio.run(scenario())
