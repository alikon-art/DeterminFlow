"""The existing Cron and standalone entrypoints use the same native Session."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from src.agent.definition import AgentDefinition
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.cron.runner import run_job
from tests.test_checkpoint_recovery_entrypoints import interrupted_session
from tests.test_session_checkpoint import checkpoint_execution_reference
from tests.test_session_checkpoint import native_saver, install_saver
from tests.test_tool_input_recovery import ScriptedModel


def prepare_manager(monkeypatch, model, tools):
    manager = SessionManager()
    manager._prompt_builder = SimpleNamespace(build=lambda *a, **kw: 'local fake prompt')
    manager._tool_assembler = SimpleNamespace(build=lambda *a, **kw: tools)
    monkeypatch.setattr(
        'src.agent.definition.get_agent_definition',
        lambda agent_type: AgentDefinition(agent_type=agent_type, description="Test Agent", max_turns=4),
    )
    monkeypatch.setattr(manager, '_refresh_agent_definitions_for_new_session', lambda: None)
    monkeypatch.setattr('src.core.llm_client.create_llm', lambda **kw: model)
    return manager


def real_cron_fixture(monkeypatch, tmp_path, job_id):
    import src.cron.jobs as jobs_module
    from src.cron.jobs import CronJobManager
    from src.cron.types import CronJob, CronSchedule
    monkeypatch.setattr(jobs_module, "CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr(jobs_module, "CRON_OUTPUT_DIR", tmp_path / "cron/output")
    monkeypatch.setattr(jobs_module, "JOBS_FILE", tmp_path / "cron/jobs.json")
    manager = CronJobManager()
    job = CronJob(id=job_id, name=job_id, prompt="reply", agent_type="test", max_turns=1,
                  schedule=CronSchedule(kind="interval", every_minutes=10))
    manager.save_jobs([job])
    return manager, job


@pytest.mark.parametrize('backend', ['sqlite'])
def test_standalone_manager_cold_resume_reuses_native_tool_result(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            session, tool = await interrupted_session(monkeypatch, tmp_path, saver)
            await session.send_message('original', max_rounds=4)
            await session.async_save(force=True, strict=True)
            loaded = AgentSession.load(session.session_id)
            manager = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content='continued')]), [tool])
            manager.register_runtime_session(loaded)
            events = []
            async def callback(event):
                events.append(event)
            result = await manager.resume_checkpoint_session(session.session_id, callback)
            assert result['success'] and result['reply'] == 'continued'
            assert sum(item['type'] == 'user' for item in loaded.record) == 1
            assert sum(item['type'] == 'tool' for item in loaded.record) == 1
            assert sum(item['type'] == 'stream_end' for item in events) == 1
            await loaded.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize('backend', ['sqlite'])
def test_cron_result_is_backed_by_native_checkpoint(monkeypatch, tmp_path, backend):
    import src.agent.session as session_module
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, 'SESSIONS_DIR', tmp_path)
            monkeypatch.setattr(session_module, '_build_injection_content', lambda: ('', []))
            async def no_compression(self):
                return None
            monkeypatch.setattr(AgentSession, '_check_and_compress_messages', no_compression)
            manager = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content='cron durable result')]), [])
            job_manager, job = real_cron_fixture(monkeypatch, tmp_path, "local-cron-fixture")
            try:
                await run_job(manager, job_manager, job)
                assert job.last_status == "success" and job.completed == 1
                sessions = list(manager.sessions.values())
                assert len(sessions) == 1
                session = sessions[0]
                checkpoint = await saver.aget_tuple(session._checkpoint_config())
                assert checkpoint.checkpoint['channel_values']['messages'][-1].content == 'cron durable result'
                assert AgentSession.load(session.session_id).get_last_assistant_message() == 'cron durable result'
            finally:
                for session in list(manager.sessions.values()):
                    await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize('backend', ['sqlite'])
def test_cron_failed_task_cold_resume_uses_cron_gate_and_original_identity(monkeypatch, tmp_path, backend):
    import src.config as config
    import src.agent.session as session_module
    from tests.test_checkpoint_failed_tasks import ExhaustedModel
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(config, 'SESSION_CHECKPOINT_STANDALONE_ENABLED', False)
            monkeypatch.setattr(config, 'SESSION_CHECKPOINT_CRON_ENABLED', True)
            monkeypatch.setattr(session_module, 'SESSIONS_DIR', tmp_path)
            monkeypatch.setattr(session_module, '_build_injection_content', lambda: ('', []))
            async def no_compression(self):
                return None
            monkeypatch.setattr(AgentSession, '_check_and_compress_messages', no_compression)
            manager = prepare_manager(monkeypatch, ExhaustedModel(responses=[]), [])
            jobs, job = real_cron_fixture(monkeypatch, tmp_path, "failed-cron-fixture")
            job.prompt = "original cron input"
            try:
                await run_job(manager, jobs, job)
                assert job.last_status == 'error'
                original = next(iter(manager.sessions.values()))
                reference = dict(original.session_checkpoint)
                assert reference['kind'] == 'cron'
                await original.async_save(force=True, strict=True)
                cold = AgentSession.load(original.session_id)
                resumed = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content='cron continued')]), [])
                resumed.register_runtime_session(cold)
                resumed._cron_job_manager = jobs
                result = await resumed.resume_checkpoint_session(cold.session_id)
                assert result['success'] and result['reply'] == 'cron continued'
                assert result['checkpoint_recovery']['unknown_tool_calls'] == []
                assert checkpoint_execution_reference(cold.session_checkpoint) == checkpoint_execution_reference(reference)
                assert cold.session_checkpoint["cron_source"]["settled"] is True
                assert sum(item['type'] == 'user' for item in cold.record) == 1
            finally:
                for session in manager.sessions.values():
                    await session.stop_consumer()
    asyncio.run(scenario())
