"""Actual Main approval feedback, cold native recovery, and SIGKILL gates."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

from src.agent.session import AgentSession
from src.agent.checkpoint_native_turns import find_workflow_turn
from src.agent.session_checkpoint import CheckpointNotResumable
from src.tools.communication_tools import create_complete_node_task_tool
from src.workflow.definition import WorkflowNode
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_checkpoint_workflow_result_turn import until
from tests.test_session_checkpoint import native_saver, install_saver, no_op
from tests.test_workflow_task_recovery import _manager, _save_task


def note(path, name):
    with (path / name).open("a") as stream:
        stream.write("call\n")


class FeedbackModel(BaseChatModel):
    directory: str
    @property
    def _llm_type(self):
        return "fake-feedback"
    def bind_tools(self, tools, **kwargs):
        return self
    def _generate(self, *args, **kwargs):
        raise AssertionError("fake async model only")
    async def _agenerate(self, messages, **kwargs):
        note(Path(self.directory), "model-calls")
        offset = max(index for index, item in enumerate(messages) if isinstance(item, HumanMessage))
        feedback = "审批拒绝" in str(messages[offset].content)
        tools = {item.tool_call_id for item in messages[offset:] if isinstance(item, ToolMessage)}
        if feedback and "feedback-success" not in tools:
            calls = [{"id": "feedback-success", "name": "success_once", "args": {}},
                     {"id": "feedback-pending", "name": "pending_tool", "args": {}}]
            output = AIMessage(content="", tool_calls=calls)
        elif ("feedback-complete" if feedback else "initial-complete") not in tools:
            output = AIMessage(content="", tool_calls=[{"id": "feedback-complete" if feedback else "initial-complete",
                "name": "complete_node_task", "args": {"summary": "corrected summary" if feedback else "old summary"}}])
        else:
            output = AIMessage(content="feedback final" if feedback else "initial final")
        return ChatResult(generations=[ChatGeneration(message=output)])


async def main(backend, directory, mode):
    path = Path(directory)
    path.mkdir(exist_ok=True)
    mp = pytest.MonkeyPatch()
    mp.setattr("src.agent.session.SESSIONS_DIR", path)
    mp.setattr("src.agent.session_lifecycle.SESSIONS_DIR", path)
    mp.setattr("src.agent.session._build_injection_content", lambda: ("", []))
    mp.setattr(AgentSession, "_check_and_compress_messages", lambda self: no_op())
    async with native_saver(backend, path) as saver:
        install_saver(mp, saver)
        if mode == "before-enqueue":
            async def retain_consumed_turn(_thread):
                raise RuntimeError("fake cleanup failure retains the consumed native turn")
            mp.setattr(saver, "adelete_thread", retain_consumed_turn)
        async def success_once():
            note(path, "success-calls")
            return "durable success"
        async def pending_tool():
            note(path, "pending-calls")
            if mode == "tool-pending":
                await asyncio.Event().wait()
            return "continued pending tool"
        tools = [StructuredTool.from_function(coroutine=success_once, name="success_once", description="Fake durable sibling"),
                 StructuredTool.from_function(coroutine=pending_tool, name="pending_tool", description="Fake pending sibling")]
        runtime = prepare_manager(mp, FeedbackModel(directory=directory), tools)
        runtime._tool_assembler.build = lambda *args, **kwargs: [*tools, create_complete_node_task_tool(runtime)]
        runtime._make_event_callback = lambda _sid: None
        manager = _manager(path, mp)
        manager._session_manager = manager._engine._session_manager = runtime
        runtime._workflow_manager = manager
        mp.setattr(manager, "get_workflow_execution_policy", lambda _wid: "public")
        node = WorkflowNode(id="writer", agent_type="test", first_message="initial task input")
        key = ("wf-retry", "task-retry", "writer")
        saved_task = manager._load_task(*key[:2]) if mode.startswith("resume") else None
        parent = AgentSession(session_id=saved_task.main_session_id if saved_task else None,
                              session_type="main", system_prompt="approval receiver")
        parent.setup_graph(FeedbackModel(directory=directory), [])
        parent.model_id = "frozen-parent-model"
        runtime.register_runtime_session(parent)
        if mode.startswith("resume"):
            identity = json.loads((path / "identity.json").read_text())
            source = AgentSession.load(identity["session_id"])
            runtime.register_runtime_session(source)
            task = manager._load_task(*key[:2])
            assert task.node_states["writer"].checkpoint_turn_id is None
            before_task = manager._get_task_path(*key[:2]).read_bytes()
            if mode == "resume-before-enqueue":
                assert await saver.aget_tuple(source._checkpoint_config()) is not None
                with pytest.raises(CheckpointNotResumable, match="不匹配"):
                    await find_workflow_turn(source, task.node_states["writer"],
                        workflow_id=key[0], task_id=key[1], node_id=key[2])
                result = await manager.resume_checkpoint_session(*key, source.session_id)
                assert not result["success"]
                assert manager._get_task_path(*key[:2]).read_bytes() == before_task
            else:
                async def run_actual(wid, tid):
                    current = manager._load_task(wid, tid)
                    async def checkpoint(state):
                        current.node_states["writer"] = state
                        await manager._engine._save_task_state(wid, current)
                    running = asyncio.create_task(manager._engine._execute_node(manager._task_definition(current), node,
                        current.node_states["writer"], path, workflow_id=wid, task_id=tid, parent_id=parent.session_id,
                        needs_approval=True, node_states=current.node_states, on_node_checkpoint=checkpoint))
                    await until(lambda: key in manager._engine._pending_approvals
                        and not runtime.get_session(source.session_id).invocation_active)
                    assert manager.approve_node(*key, True, "accepted")["success"]
                    state = await running
                    assert state.status == "completed" and state.summary == "corrected summary"
                    assert state.checkpoint_turn_id == identity["turn_id"]
                    current.node_states["writer"], current.status = state, "completed"
                    await manager._engine._save_task_state(wid, current)
                    return {"success": True, "checkpoint_turn_id": state.checkpoint_turn_id}
                mp.setattr(manager, "run_task", run_actual)
                result = await manager.resume_checkpoint_session(*key, source.session_id)
                assert result["success"]
                assert await saver.aget_tuple({"configurable": {"thread_id": f"{source.session_id}:{identity['turn_id']}"}}) is None
            (path / "resumed.json").write_text(json.dumps(result))
            for session in runtime.sessions.values():
                await session.stop_consumer()
            return
        task = _save_task(manager, task_status="running", node_status="pending", node=node)
        task.node_states["writer"].session_id = ""
        task.main_session_id = parent.session_id
        manager._save_task(task)
        async def checkpoint(state):
            task.node_states["writer"] = state
            await manager._engine._save_task_state(task.workflow_id, task)
        async def ready(source):
            state = manager._load_task(*key[:2]).node_states["writer"]
            assert state.checkpoint_turn_id is None and state.summary == "" and state.rejection_count == 1
            (path / "identity.json").write_text(json.dumps({"session_id": source.session_id, "turn_id": source.session_checkpoint["turn_id"]}))
            (path / "ready").write_text(mode)
            await asyncio.Event().wait()
        enqueue = AgentSession.enqueue
        async def at_enqueue(self, *args, **kwargs):
            if mode == "before-enqueue" and "审批拒绝" in kwargs.get("content", ""):
                await ready(self)
            return await enqueue(self, *args, **kwargs)
        mp.setattr(AgentSession, "enqueue", at_enqueue)
        put = saver.aput_writes
        async def at_writes(config, writes, *args, **kwargs):
            result = await put(config, writes, *args, **kwargs)
            if mode == "tool-pending" and any(channel == "messages" and any(
                    isinstance(message, ToolMessage) and message.tool_call_id == "feedback-success"
                    for message in (value if isinstance(value, list) else [value])) for channel, value in writes):
                await until(lambda: (path / "pending-calls").exists())
                await ready(runtime.get_session(task.node_states["writer"].session_id))
            return result
        mp.setattr(saver, "aput_writes", at_writes)
        running = asyncio.create_task(manager._engine._execute_node(manager._task_definition(task), node,
            task.node_states["writer"], path, workflow_id=key[0], task_id=key[1], parent_id=parent.session_id,
            needs_approval=True, node_states=task.node_states, on_node_checkpoint=checkpoint))
        await until(lambda: key in manager._engine._pending_approvals and task.node_states["writer"].session_id
            and not runtime.get_session(task.node_states["writer"].session_id).invocation_active)
        assert manager.approve_node(*key, False, "correct it")["success"]
        await running


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
