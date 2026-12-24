"""Native D04 counterparts use real Sessions and the real Cron recipient.

The old mark-only tests in test_cron_final_reply retain the disabled contract.
Here final-save failures follow the approved native recipient retry contract:
preserve the result without recording a second model-error attempt.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool

from src.agent.checkpoint_turns import result_saved
from src.agent.session import AgentSession
from src.cron import runner
from src.cron.checkpoint_history import settle_cron_history
from src.workflow.engine import WorkflowEngine
from tests.test_checkpoint_cron_and_standalone import prepare_manager, real_cron_fixture
from tests.test_session_checkpoint import install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel


def cron_fixture(monkeypatch, tmp_path, saver, responses):
    install_saver(monkeypatch, saver)
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
    monkeypatch.setattr("src.agent.session_lifecycle.SESSIONS_DIR", tmp_path)
    monkeypatch.setattr("src.agent.session._build_injection_content", lambda: ("", []))
    monkeypatch.setattr(AgentSession, "_check_and_compress_messages", lambda self: no_op())
    model = ScriptedModel(responses=responses)
    manager = prepare_manager(monkeypatch, model, [])
    manager._make_event_callback = lambda _: None
    jobs, job = real_cron_fixture(monkeypatch, tmp_path, "native-final-reply")
    job.max_turns = 30
    manager._cron_job_manager = jobs
    async def short_sleep(_):
        await asyncio.sleep(.001)
    monkeypatch.setattr(runner, "asyncio", SimpleNamespace(sleep=short_sleep))
    return manager, jobs, job, model


def trace_cron_reads(monkeypatch, tmp_path):
    """Check actual runner reads, including JSON content at that exact instant."""
    reads = []
    original = AgentSession.get_last_assistant_message
    def read(session):
        output = original(session)
        if sys._getframe(1).f_code is runner.run_job.__code__:
            persisted = json.loads((tmp_path / f"{session.session_id}.json").read_text())
            assert persisted["record"] == session.record
            assert persisted["session_checkpoint"]["turn_id"] == session.session_checkpoint["turn_id"]
            if output:
                assert any(message.get("content") == output for message in persisted["record"])
            reads.append(output)
        return output
    monkeypatch.setattr(AgentSession, "get_last_assistant_message", read)
    return reads


async def assert_received(manager, jobs, job, saver, tmp_path, output):
    session = next(iter(manager.sessions.values()))
    native = await saver.aget_tuple(session._checkpoint_config())
    assert native.checkpoint["channel_values"]["messages"][-1].content == output
    assert not result_saved(session)
    jobs.save_jobs([job])
    await settle_cron_history(manager, session.session_id)
    persisted = jobs.load_jobs()[0]
    assert persisted.last_status == job.last_status and persisted.completed == 1
    assert persisted.last_result_receipt == {"session_id": session.session_id,
                                            "turn_id": session.session_checkpoint["turn_id"]}
    assert result_saved(session) and result_saved(AgentSession.load(session.session_id))
    assert await saver.aget_tuple(session._checkpoint_config()) is None
    files = list((tmp_path / "cron/output/native-final-reply").glob("*.md"))
    assert len(files) == (1 if output else 0)
    if files:
        assert files[0].read_text() == output


@pytest.mark.parametrize("backend", ["sqlite"])
def test_bound_workflow_waits_for_saved_reply_before_native_receipt(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            output = "Workflow finished; final reply."
            manager, jobs, job, model = cron_fixture(monkeypatch, tmp_path, saver, [
                AIMessage(content="", tool_calls=[{"name": "finish_workflow", "args": {}, "id": "tool"}]),
                AIMessage(content=output),
            ])
            reads = trace_cron_reads(monkeypatch, tmp_path)
            ready, release = asyncio.Event(), asyncio.Event()
            async def finish_workflow():
                session = next(iter(manager.sessions.values()))
                engine = object.__new__(WorkflowEngine)
                engine._session_manager = manager
                await engine._finalize_workflow_main("fixture", session.session_id)
                assert session.status == "completed" and not session.get_last_assistant_message()
                ready.set()
                await release.wait()
                return "workflow completed"
            tool = StructuredTool.from_function(coroutine=finish_workflow, name="finish_workflow",
                                                description="Complete the bound synthetic workflow")
            manager._tool_assembler.build = lambda *args, **kwargs: [tool]
            work = asyncio.create_task(runner.run_job(manager, jobs, job))
            try:
                await asyncio.wait_for(ready.wait(), 5)
                await asyncio.sleep(.05)
                assert reads == [] and job.completed == 0
                release.set()
                await asyncio.wait_for(work, 5)
                assert reads == [output] and model.position == 2
                assert job.last_status == "success" and job.completed == 1
                await assert_received(manager, jobs, job, saver, tmp_path, output)
            finally:
                release.set()
                if not work.done():
                    work.cancel()
                await asyncio.gather(work, *manager._sub_tasks.values(), return_exceptions=True)
                for session in list(manager.sessions.values()):
                    await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("output,expected", [(" [SILENT] ", "silent"), ("reply", "success")])
def test_native_cron_reads_saved_reply_before_classifying_output(monkeypatch, tmp_path, backend, output, expected):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            manager, jobs, job, model = cron_fixture(monkeypatch, tmp_path, saver, [AIMessage(content=output)])
            reads = trace_cron_reads(monkeypatch, tmp_path)
            try:
                await runner.run_job(manager, jobs, job)
                assert reads == [output] and model.position == 1
                assert job.last_status == expected and job.completed == 1
                await assert_received(manager, jobs, job, saver, tmp_path, output)
            finally:
                for session in list(manager.sessions.values()):
                    await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_blank_model_output_is_error_and_keeps_unfinished_checkpoint(monkeypatch, tmp_path, backend, caplog):
    # Unlike the legacy completed-session stub, a real blank model reply is
    # rejected before END by model_output_integrity. Keep that existing guard.
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            manager, jobs, job, model = cron_fixture(monkeypatch, tmp_path, saver, [AIMessage(content="")])
            try:
                session_id = await runner.run_job(manager, jobs, job)
                session = manager.get_session(session_id)
                assert model.position == 1 and session.status == "error"
                assert session.last_error["code"] == "session_failed"
                assert any(record.name == "src.core.graph_builder" and "code=model_output_empty" in record.message
                           for record in caplog.records)
                assert job.last_status == "error" and job.completed == 1
                native = deepcopy(await saver.aget_tuple(session._checkpoint_config()))
                assert native is not None and not result_saved(session)
                jobs.save_jobs([job])
                await settle_cron_history(manager, session_id)
                assert jobs.load_jobs()[0].last_status == "error"
                assert not result_saved(AgentSession.load(session_id))
                assert await saver.aget_tuple(session._checkpoint_config()) == native
            finally:
                for session in list(manager.sessions.values()):
                    await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_native_recipient_disk_failure_retains_result_without_error_or_silent_attempt(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            manager, jobs, job, model = cron_fixture(monkeypatch, tmp_path, saver, [AIMessage(content="reply")])
            reads = trace_cron_reads(monkeypatch, tmp_path)
            before_job, before_file = deepcopy(job.to_dict()), (tmp_path / "cron/jobs.json").read_bytes()
            original_save = AgentSession.async_save
            failed_native = []
            async def failing_save(session, *args, **kwargs):
                if (session.session_checkpoint or {}).get("cron_source", {}).get("result_completed_at"):
                    assert kwargs == {"force": True, "strict": True}
                    failed_native.append(deepcopy(await saver.aget_tuple(session._checkpoint_config())))
                    raise OSError("synthetic recipient disk failure")
                await original_save(session, *args, **kwargs)
            monkeypatch.setattr(AgentSession, "async_save", failing_save)
            try:
                session_id = await runner.run_job(manager, jobs, job)
                session = manager.get_session(session_id)
                assert reads == ["reply"] and model.position == 1
                assert job.to_dict() == before_job and (tmp_path / "cron/jobs.json").read_bytes() == before_file
                assert len(failed_native) == 1 and failed_native[0] is not None
                assert await saver.aget_tuple(session._checkpoint_config()) == failed_native[0]
                assert not result_saved(session) and not result_saved(AgentSession.load(session_id))
                assert not list((tmp_path / "cron/output").glob("*/*.md"))
                monkeypatch.setattr(AgentSession, "async_save", original_save)
                cold = AgentSession.load(session_id)
                manager.register_runtime_session(cold)
                result = await manager.resume_checkpoint_session(session_id)
                assert result["cron_result"]["message"] == "已接收" and model.position == 1
                received = jobs.load_jobs()[0]
                assert received.last_status == "success" and received.completed == 1
                assert result_saved(cold) and await saver.aget_tuple(cold._checkpoint_config()) is None
                files = list((tmp_path / "cron/output/native-final-reply").glob("*.md"))
                assert len(files) == 1 and files[0].read_text() == "reply"
            finally:
                for session in list(manager.sessions.values()):
                    await session.stop_consumer()
    asyncio.run(scenario())
