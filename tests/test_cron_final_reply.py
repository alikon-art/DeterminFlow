"""D04: Cron must read after its existing sub-task has saved the final reply."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

import src.config as config
from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.cron import runner
from src.cron.types import CronJob, CronSchedule
from src.workflow.engine import WorkflowEngine
from test_tool_input_recovery import ScriptedModel


def test_cron_runs_in_a_fresh_parentless_session_each_time(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
    definition = AgentDefinition(agent_type="fixture", description="fixture", model="cron:scheduled")
    monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _: definition)
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: SimpleNamespace(
        get_provider=lambda _: {"provider_type": "openai"},
    ))
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_: object())
    monkeypatch.setattr(AgentSession, "setup_graph", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)

    async def exercise():
        manager = SessionManager()
        manager.set_builders(
            SimpleNamespace(build=lambda *_args, **_kwargs: "scheduled prompt"),
            SimpleNamespace(build=lambda *_args, **_kwargs: []),
        )
        manager._workspace_manager = SimpleNamespace(
            base_dir=tmp_path / "managed", create_workspace=lambda session_id: tmp_path / "managed" / session_id,
        )
        interactive = AgentSession(session_id="interactive", session_type="main")
        interactive.model_id = "chat:interactive"
        interactive.workspace_path = str(tmp_path)
        manager.register_main(interactive)

        async def finish(session, content, **kwargs):
            session.record.append({"type": "assistant", "content": "scheduled result"})
            session.status = "completed"

        async def poll(_):
            await asyncio.sleep(0)

        monkeypatch.setattr(AgentSession, "send_message", finish)
        monkeypatch.setattr(runner, "asyncio", SimpleNamespace(sleep=poll))
        job = CronJob(id="fixture", name="fixture", prompt="run", agent_type="fixture",
                      schedule=CronSchedule(kind="once"))
        results = []
        jobs = SimpleNamespace(mark_job_run=lambda job, status, output: results.append((job.id, status, output)))
        try:
            first_id = await runner.run_job(manager, jobs, job)
            second_id = await runner.run_job(manager, jobs, job)
            assert first_id and second_id and first_id != second_id
            for session_id in (first_id, second_id):
                session = manager.get_session(session_id)
                assert session.parent_id is None and session.model_id == "cron:scheduled"
                assert session.workspace_path == str(tmp_path / "managed" / session_id)
                assert json.loads((tmp_path / f"{session_id}.json").read_text())["parent_id"] is None
            assert results == [("fixture", "success", "scheduled result")] * 2
            assert interactive.record == []
        finally:
            await manager.shutdown()

    asyncio.run(exercise())


def test_bound_workflow_completion_does_not_finish_cron_before_reply_save(tmp_path, monkeypatch):
    # The old mark-only recipient is the disabled-mode contract. The real
    # native recipient counterpart is test_checkpoint_cron_final_reply.py.
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    async def scenario():
        timeline = []
        def trace(name):
            timeline.append({"event": name, "at": asyncio.get_running_loop().time()})
        monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
        definition = AgentDefinition(agent_type="fixture", description="fixture", tools=[], max_turns=4,
                                     include_skills=False, include_rules=False)
        monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _: definition)
        model = ScriptedModel(responses=[
            AIMessage(content="", tool_calls=[{"name": "finish_workflow", "args": {}, "id": "tool"}]),
            AIMessage(content="Workflow finished; final reply."),
        ])
        monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_: model)
        manager = SessionManager()
        ready, release = asyncio.Event(), asyncio.Event()
        original_save = AgentSession.async_save
        async def traced_save(session, *args, **kwargs):
            await original_save(session, *args, **kwargs)
            if session.get_last_assistant_message():
                trace("reply_marked_dirty")
                path = tmp_path / f"{session.session_id}.json"
                if path.exists() and any(m.get("content") == "Workflow finished; final reply."
                                         for m in json.loads(path.read_text())["record"]):
                    trace("reply_saved")
        monkeypatch.setattr(AgentSession, "async_save", traced_save)
        async def finish_workflow():
            session = next(iter(manager.sessions.values()))
            engine = object.__new__(WorkflowEngine)
            engine._session_manager = manager
            await engine._finalize_workflow_main("fixture", session.session_id)
            assert session.status == "completed" and not session.get_last_assistant_message()
            trace("workflow_marked_session_completed")
            ready.set()
            await release.wait()
            return "workflow completed"
        tool = StructuredTool.from_function(coroutine=finish_workflow, name="finish_workflow",
                                            description="Complete the bound synthetic workflow")
        manager.set_builders(SimpleNamespace(build=lambda *a, **k: "synthetic cron"),
                             SimpleNamespace(build=lambda *a, **k: [tool]))
        records = []
        def mark(job, status, text):
            trace("cron_read_result")
            records.append((status, text))
        async def short_sleep(_):
            await asyncio.sleep(.001)
        monkeypatch.setattr(runner, "asyncio", SimpleNamespace(
            sleep=short_sleep, wait_for=asyncio.wait_for, shield=asyncio.shield))
        job = CronJob(id="fixture", name="fixture", prompt="run", agent_type="fixture",
                      schedule=CronSchedule(kind="once"))
        work = asyncio.create_task(runner.run_job(manager, SimpleNamespace(mark_job_run=mark), job))
        try:
            await asyncio.wait_for(ready.wait(), 5)
            subtask = next(iter(manager._sub_tasks.values()))
            await asyncio.sleep(.05)
            trace("release_final_model_reply")
            release.set()
            await asyncio.wait_for(work, 5)
            await asyncio.wait_for(subtask, 5)
            session = next(iter(manager.sessions.values()))
            (tmp_path / "timeline.json").write_text(json.dumps({"timeline": timeline, "cron_results": records,
                "session_dirty": session._save_dirty, "file_exists": (tmp_path / f"{session.session_id}.json").exists()}, indent=2))
            assert records == [("success", "Workflow finished; final reply.")]
            persisted = json.loads((tmp_path / f"{session.session_id}.json").read_text())
            assert any(m.get("content") == "Workflow finished; final reply." for m in persisted['record'])
            names = [row['event'] for row in timeline]
            assert names.index('reply_saved') < names.index('cron_read_result')
        finally:
            release.set()
            if not work.done():
                work.cancel()
            await asyncio.gather(work, *manager._sub_tasks.values(), return_exceptions=True)
            for session in manager.sessions.values():
                await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("output,expected", [("", "silent"), (" [SILENT] ", "silent"), ("reply", "success")])
def test_cron_flushes_finished_session_before_classifying_output(output, expected, monkeypatch):
    # Keep the legacy save/classification contract; native Session/JobManager
    # classification is covered for both savers in the counterpart module.
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    async def scenario():
        calls = []
        async def save(*, force, strict):
            assert force and strict
            calls.append("saved")
        session = SimpleNamespace(status="completed", async_save=save,
                                  get_last_assistant_message=lambda: output)
        async def create(**_):
            return {"success": True, "session_id": "session"}
        manager = SimpleNamespace(create_sub_session=create, get_session=lambda _: session, _sub_tasks={})
        def mark(job, status, text):
            assert calls == ["saved"]
            calls.append((status, text))
        job = CronJob(id="fixture", name="fixture", prompt="run", schedule=CronSchedule(kind="once"))
        await runner.run_job(manager, SimpleNamespace(mark_job_run=mark), job)
        assert calls == ["saved", (expected, output)]
    asyncio.run(scenario())


def test_cron_disk_failure_is_error_not_silent(monkeypatch):
    # Disabled mode still reports this final-save failure as error. Enabled
    # recipient-save failure retains native for redelivery (counterpart module).
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
    async def scenario():
        async def save(**_):
            raise OSError("synthetic disk failure")
        session = SimpleNamespace(status="completed", async_save=save,
                                  get_last_assistant_message=lambda: "reply")
        async def create(**_):
            return {"success": True, "session_id": "session"}
        manager = SimpleNamespace(create_sub_session=create, get_session=lambda _: session, _sub_tasks={})
        records = []
        job = CronJob(id="fixture", name="fixture", prompt="run", schedule=CronSchedule(kind="once"))
        await runner.run_job(manager, SimpleNamespace(mark_job_run=lambda j, s, t: records.append(s)), job)
        assert records == ["error"]
    asyncio.run(scenario())


def test_cron_timeout_still_aborts_active_invocation_even_if_workflow_marked_completed(monkeypatch):
    # This stub only has abort. Enabled Cron timeout calls stop_checkpoint and is
    # covered by test_cron_owner_keeps_job_open_until_true_thread_exit.
    monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)

    async def scenario():
        subtask = asyncio.create_task(asyncio.Event().wait())
        await asyncio.sleep(0)
        calls = []
        async def abort():
            calls.append("abort")
            subtask.cancel()
            await asyncio.gather(subtask, return_exceptions=True)
        session = SimpleNamespace(status="completed", abort=abort)
        async def create(**_):
            return {"success": True, "session_id": "session"}
        async def no_wait(_):
            await asyncio.sleep(0)
        monkeypatch.setattr(runner, "asyncio", SimpleNamespace(sleep=no_wait))
        manager = SimpleNamespace(create_sub_session=create, get_session=lambda _: session,
                                  _sub_tasks={"session": subtask})
        job = CronJob(id="fixture", name="fixture", prompt="run", schedule=CronSchedule(kind="once"), max_turns=1)
        await runner.run_job(manager, SimpleNamespace(mark_job_run=lambda j, s, t: calls.append(s)), job)
        assert calls == ["abort", "timeout"]
        assert subtask.cancelled()
    asyncio.run(scenario())
