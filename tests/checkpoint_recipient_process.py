"""Real SIGKILL windows using only local native stores and counting fake calls."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
from src.agent.session import AgentSession
from src.cron.types import CronJob, CronSchedule
from src.cron.jobs import CronJobManager
from src.cron.scheduler import CronScheduler
from src.workflow.definition import WorkflowNode
from tests.test_session_checkpoint import native_saver, install_saver, no_op
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_workflow_task_recovery import _manager, _save_task


class CountingModel(BaseChatModel):
    directory: str

    @property
    def _llm_type(self):
        return "recipient-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, *args, **kwargs):
        raise AssertionError("only fake async calls")

    async def _agenerate(self, messages, **kwargs):
        path = Path(self.directory)
        with (path / "model-calls").open("a") as stream:
            stream.write("call\n")
        from langchain_core.messages import HumanMessage
        last_input = next(message.content for message in reversed(messages) if isinstance(message, HumanMessage))
        if str(last_input).startswith("manual"):
            message = AIMessage(content="manual response")
        elif any(isinstance(message, ToolMessage) for message in messages):
            message = AIMessage(content="durable recipient result")
        else:
            message = AIMessage(content="", tool_calls=[{"id": "effect", "name": "write_once", "args": {}}])
        return ChatResult(generations=[ChatGeneration(message=message)])


async def main(backend, directory, kind, mode):
    path = Path(directory)
    path.mkdir(exist_ok=True)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(session_module, "SESSIONS_DIR", path)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", path)
    monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
    monkeypatch.setattr(AgentSession, "_check_and_compress_messages", lambda self: no_op())
    async with native_saver(backend, path) as saver:
        install_saver(monkeypatch, saver)
        async def write_once():
            with (path / "tool-calls").open("a") as stream:
                stream.write("call\n")
            return "persisted effect"
        tool = StructuredTool.from_function(coroutine=write_once, name="write_once", description="Fake effect")
        runtime = prepare_manager(monkeypatch, CountingModel(directory=str(path)), [tool])
        runtime._make_event_callback = lambda _: None

        def ready(session):
            data = {"session_id": session.session_id, "turn_id": session.session_checkpoint["turn_id"]}
            temporary = path / "identity.tmp"
            temporary.write_text(json.dumps(data))
            temporary.replace(path / "identity.json")
            (path / "ready").write_text(mode)
            Event().wait(30)
            raise TimeoutError("parent did not kill the recipient fixture after readiness")

        if kind == "cron":
            import src.cron.jobs as jobs_module
            monkeypatch.setattr(jobs_module, "CRON_DIR", path / "cron")
            monkeypatch.setattr(jobs_module, "CRON_OUTPUT_DIR", path / "cron/output")
            monkeypatch.setattr(jobs_module, "JOBS_FILE", path / "cron/jobs.json")
            jobs = CronJobManager()
            scheduler = CronScheduler(runtime, jobs)
            runtime._cron_job_manager, runtime._cron_scheduler = jobs, scheduler
            if mode in {"resume", "resume-manual"}:
                identity = json.loads((path / "identity.json").read_text())
                session = AgentSession.load(identity["session_id"])
                runtime.register_runtime_session(session)
                if mode == "resume-manual":
                    session.setup_graph(CountingModel(directory=str(path)), [tool])
                    await session.send_message("manual later input")
                    before = (path / "model-calls").read_bytes()
                result = await runtime.resume_checkpoint_session(session.session_id)
                if mode == "resume-manual":
                    assert (path / "model-calls").read_bytes() == before
                    assert session.get_last_assistant_message() == "manual response"
                (path / "resumed.json").write_text(json.dumps(result))
            else:
                job = CronJob(id="recipient-cron", name="fixture", prompt="write once", agent_type="test",
                              schedule=CronSchedule(kind="interval", every_minutes=10), next_run_at="2020-01-01T00:00:00+00:00")
                jobs.save_jobs([job])
                monkeypatch.setattr(jobs, "get_due_jobs", lambda entries: (entries, []))
                if mode == "before-receiver":
                    import src.cron.checkpoint_history as history
                    original = history.prepare_cron_result
                    async def before(session, current_job, status):
                        ready(session)
                        return await original(session, current_job, status)
                    monkeypatch.setattr(history, "prepare_cron_result", before)
                else:
                    save = jobs.save_jobs
                    def at_save(entries):
                        session = next(iter(runtime.sessions.values()))
                        if mode == "after-jobs":
                            save(entries)
                        ready(session)
                    monkeypatch.setattr(jobs, "save_jobs", at_save)
                await scheduler._tick()
        else:
            manager = _manager(path, monkeypatch)
            manager._session_manager = runtime
            manager._engine._session_manager = runtime
            runtime._workflow_manager = manager
            from src.workflow.nodes.agent import AgentNode
            from src.workflow.nodes.base import NodeContext
            from src.workflow.failure_policy import begin_node_attempt
            async def run_actual(workflow_id, task_id):
                task = manager._load_task(workflow_id, task_id)
                definition = manager._task_definition(task)
                node = definition.nodes[0]
                state = begin_node_attempt(task.node_states["writer"], started_at="2026-10-17T00:00:00+00:00")
                task.node_states["writer"] = state
                async def checkpoint():
                    await manager._engine._save_task_state(workflow_id, task)
                result = await AgentNode().execute(NodeContext(
                    definition=definition, node_def=node, node_state=state,
                    parameter_values=task.parameter_values, session_manager=runtime,
                    workflow_id=workflow_id, task_id=task_id, checkpoint=checkpoint))
                assert result.status == "completed", result
                state.status, state.summary, state.session_id = result.status, result.summary, result.session_id
                state.checkpoint_turn_id = result.checkpoint_turn_id
                state.completed_at = "2026-10-17T00:01:00+00:00"
                task.status = "completed"
                await manager._engine._save_task_state(workflow_id, task)
                return {"success": True}
            monkeypatch.setattr(manager, "run_task", run_actual)
            if mode == "resume-tail":
                identity = json.loads((path / "identity.json").read_text())
                session = AgentSession.load(identity["session_id"])
                runtime.register_runtime_session(session)
                monkeypatch.setattr(manager, "get_workflow_execution_policy", lambda _wid: "public")
                result = await runtime.send_message_to_session(session.session_id, "manual new SID after kill")
                assert result["success"] and result["target_session_id"] != session.session_id
                target_path = path / f"{result['target_session_id']}.json"
                target_before = target_path.read_bytes()
                counts_before = [(path / name).read_bytes() for name in ("model-calls", "tool-calls")]
                task = manager._load_task("wf-retry", "task-retry")
                task_before = task.to_dict()
                task_bytes = manager._get_task_path(task.workflow_id, task.task_id).read_bytes()
                from src.agent.checkpoint_turns import acknowledge_workflow_results
                await acknowledge_workflow_results(runtime, task_before)
                assert task.to_dict() == task_before and target_path.read_bytes() == target_before
                assert manager._get_task_path(task.workflow_id, task.task_id).read_bytes() == task_bytes
                assert [(path / name).read_bytes() for name in ("model-calls", "tool-calls")] == counts_before
                assert await saver.aget_tuple({"configurable": {"thread_id": f"{identity['session_id']}:{identity['turn_id']}"}}) is None
                (path / "resumed.json").write_text(json.dumps(result))
            elif mode == "resume":
                identity = json.loads((path / "identity.json").read_text())
                session = AgentSession.load(identity["session_id"])
                runtime.register_runtime_session(session)
                await manager.recover_workflow_tasks()
                result = await manager.resume_checkpoint_session("wf-retry", "task-retry", "writer", session.session_id)
                assert result["success"], result
                task = manager._load_task("wf-retry", "task-retry")
                (path / "resumed.json").write_text(json.dumps(task.to_dict()))
            else:
                node = WorkflowNode(id="writer", label="writer", agent_type="test", auto_flow=True,
                                    first_message="write once", enable_complete_node_task=False)
                task = _save_task(manager, task_status="running", node_status="pending", node=node)
                task.node_states["writer"].session_id = ""
                task.node_states["writer"].error = ""
                manager._save_task(task)
                save = manager._engine._do_save_task_state
                def before_save(workflow_id, task_id, data):
                    state = data["node_states"]["writer"]
                    if state["status"] == "completed":
                        if mode == "after-task":
                            save(workflow_id, task_id, data)
                        ready(runtime.get_session(state["session_id"]))
                    return save(workflow_id, task_id, data)
                monkeypatch.setattr(manager._engine, "_do_save_task_state", before_save)
                await run_actual(task.workflow_id, task.task_id)
        for session in list(runtime.sessions.values()):
            await session.stop_consumer()


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
