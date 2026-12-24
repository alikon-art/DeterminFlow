"""Real fake-model Workflow stopped by SIGKILL at either input boundary."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from langchain_core.messages import AIMessage

from src.agent.session import AgentSession
from src.workflow.definition import WorkflowDef, WorkflowNode, WorkflowTask
from src.workflow.nodes import BaseNodePlugin, NodeResult, registry
from src.workflow.runtime_models import NodeExecutionState
from tests.test_checkpoint_stop_workflow_cron import prepare_subsessions
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel
from tests.test_workflow_task_recovery import _manager


class Model(ScriptedModel):
    directory: str

    def _next(self, kwargs):
        (Path(self.directory) / "model-called").touch()
        return super()._next(kwargs)


class CompletedSibling(BaseNodePlugin):
    node_type = "receipt_completed_sibling"

    async def execute(self, ctx):
        return NodeResult(status="success", session_id="completed-sibling", summary="kept sibling",
                          outputs={"kept": "value"})


def publish_ready(path, session_id):
    # Parent kills on visibility: never expose the marker before its ID is complete.
    temporary = path / "workflow-paused.tmp"
    temporary.write_text(session_id)
    temporary.replace(path / "workflow-paused")


async def main(backend, directory, nested, boundary):
    path = Path(directory)
    with pytest.MonkeyPatch.context() as patch:
        async with native_saver(backend, path) as saver:
            install_saver(patch, saver)
            runtime, _events = prepare_subsessions(patch, path, Model(directory=directory, responses=[AIMessage(content="done")]), [])
            manager = _manager(path, patch)
            manager._session_manager = manager._engine._session_manager = runtime
            registry.register(CompletedSibling, owner="receipt-fixture")
            writer = WorkflowNode(id="writer", agent_type="test", first_message="crashed workflow input",
                                  auto_flow=True, enable_complete_node_task=False, auto_retry_count=3, fail_auto_skip=True)
            if nested == "true":
                child = WorkflowDef(workflow_id="receipt-child", nodes=[
                    WorkflowNode(id="done", node_type=CompletedSibling.node_type), writer,
                ])
                child_path = path / "workflows" / child.workflow_id
                child_path.mkdir(parents=True)
                (child_path / "definition.json").write_text(json.dumps(child.to_dict()))
                top = WorkflowNode(id="subflow", node_type="subprocess", sub_workflow_id=child.workflow_id,
                                   auto_retry_count=3, fail_auto_skip=True)
            else:
                top = writer
            definition = WorkflowDef(workflow_id="receipt-workflow", nodes=[top])
            task = WorkflowTask(workflow_id=definition.workflow_id, task_id="receipt-task", status="pending",
                                snapshot_definition=definition.to_dict(),
                                node_states={top.id: NodeExecutionState(node_id=top.id)})
            manager._save_task(task)

            async def ready(session_id):
                deadline = asyncio.get_running_loop().time() + 20
                while True:
                    current = manager._load_task(task.workflow_id, task.task_id)
                    state = current.node_states[top.id]
                    if top.id != "writer":
                        state = state.child_states.get("writer")
                    if state is not None and state.session_id == session_id:
                        break
                    assert asyncio.get_running_loop().time() < deadline
                    await asyncio.sleep(.01)
                publish_ready(path, session_id)
                await asyncio.Event().wait()

            if boundary == "preparing":
                async def compression(self):
                    await ready(self.session_id)

                patch.setattr(AgentSession, "_check_and_compress_messages", compression)
            else:
                put = saver.aput

                async def input_boundary(cfg, checkpoint, metadata, versions):
                    result = await put(cfg, checkpoint, metadata, versions)
                    if metadata.get("source") == "input":
                        session_id = checkpoint["channel_values"]["__start__"]["session_id"]
                        await ready(session_id)
                    return result

                patch.setattr(saver, "aput", input_boundary)
            assert (await manager.run_task(task.workflow_id, task.task_id))["success"]
            await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
