"""Cron recipient deduplication uses the Session and turn together."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime
import json
import logging

import pytest
from langchain_core.messages import AIMessage

import src.cron.jobs as jobs_module
from src.agent.checkpoint_turns import result_saved
from src.cron.jobs import CronJobManager
from src.cron.types import CronJob, CronSchedule
from src.cron.checkpoint_history import (
    CronResultReceiptConflict, prepare_cron_result, receive_cron_result, redeliver_cron_result,
)
from tests.test_session_checkpoint import build_session, install_saver, native_saver


@pytest.mark.parametrize("backend", ["sqlite"])
def test_duplicate_and_concurrent_cron_receipts_are_info_and_later_run_conflicts(monkeypatch, tmp_path, backend, caplog):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(jobs_module, "CRON_DIR", tmp_path / "cron")
            monkeypatch.setattr(jobs_module, "CRON_OUTPUT_DIR", tmp_path / "cron/output")
            monkeypatch.setattr(jobs_module, "JOBS_FILE", tmp_path / "cron/jobs.json")
            jobs = CronJobManager()
            job = CronJob(id="receipt-test", name="fixture", prompt="test", schedule=CronSchedule(kind="interval", every_minutes=10))
            jobs.save_jobs([job])
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="received output")])
            session._checkpoint_kind = "cron"
            session._checkpoint_cron_source = {"job_id": job.id, "session_id": session.session_id, "settled": False,
                "before_completed": 0, "before_last_run_at": None, "before_result_receipt": None}
            await session.send_message("test", checkpoint_recipient={"kind": "cron"})
            from src.agent.session_manager import SessionManager
            manager = SessionManager()
            manager.register_runtime_session(session)
            manager._cron_job_manager = jobs
            results = await asyncio.gather(redeliver_cron_result(manager, session), redeliver_cron_result(manager, session))
            assert {result["status"] for result in results} == {"received", "already_received"}
            assert all(result["message"] == "已接收" for result in results)
            assert result_saved(session)
            persisted = jobs.load_jobs()[0]
            assert persisted.completed == 1
            assert len(list((tmp_path / "cron/output/receipt-test").glob("*.md"))) == 1
            output_file = next((tmp_path / "cron/output/receipt-test").glob("*.md"))
            before_mtime = output_file.stat().st_mtime_ns
            assert (await redeliver_cron_result(manager, session))["status"] == "already_received"
            assert output_file.stat().st_mtime_ns == before_mtime
            receipt = deepcopy(persisted.last_result_receipt)
            assert receipt == {"session_id": session.session_id, "turn_id": session.session_checkpoint["turn_id"]}
            assert any(record.levelno == logging.INFO and "已接收" in record.message for record in caplog.records)
            # A later run from the same SID but another turn is a different key.
            persisted.last_result_receipt = {"session_id": session.session_id, "turn_id": "later-turn"}
            persisted.completed += 1
            persisted.last_run_at = "2026-10-17T10:00:00+00:00"
            jobs.save_jobs([persisted])
            before = (tmp_path / "cron/jobs.json").read_bytes()
            outputs = {path.name: path.read_bytes() for path in (tmp_path / "cron/output/receipt-test").glob("*.md")}
            with pytest.raises(CronResultReceiptConflict):
                await redeliver_cron_result(manager, session)
            assert (tmp_path / "cron/jobs.json").read_bytes() == before
            assert {path.name: path.read_bytes() for path in (tmp_path / "cron/output/receipt-test").glob("*.md")} == outputs
            warnings = [record.message for record in caplog.records if record.levelno == logging.WARNING and "接收冲突" in record.message]
            assert len(warnings) == 1 and job.id in warnings[0] and session.session_id in warnings[0]
    caplog.set_level(logging.INFO)
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_output_failure_advances_original_schedule_once_and_retains_native(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            job = CronJob(id="failed-output", name="fixture", prompt="test", schedule=CronSchedule(kind="once"))
            session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="keep native")])
            session._checkpoint_kind = "cron"
            session._checkpoint_cron_source = {"job_id": job.id, "session_id": session.session_id, "settled": False,
                "before_completed": 0, "before_last_run_at": None, "before_result_receipt": None}
            await session.send_message("test", checkpoint_recipient={"kind": "cron"})
            await prepare_cron_result(session, job, "success")
            before = job.to_dict()
            jobs = CronJobManager()
            monkeypatch.setattr(jobs, "_save_output", lambda *args: False)
            assert receive_cron_result(jobs, job, session, "keep native") == "output_failed"
            assert job.completed == before["completed"] + 1
            assert job.last_result_receipt == {"session_id": session.session_id, "turn_id": session.session_checkpoint["turn_id"]}
            assert not result_saved(session)
            assert await saver.aget_tuple(session._checkpoint_config()) is not None
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("failure", ["prepare", "output"])
def test_real_runner_recipient_failure_can_cold_redeliver_without_error_attempt(monkeypatch, tmp_path, backend, failure):
    from types import SimpleNamespace
    from src.agent.session import AgentSession
    from src.cron.scheduler import CronScheduler
    from tests.test_checkpoint_cron_and_standalone import prepare_manager
    from tests.test_tool_input_recovery import ScriptedModel
    import src.cron.runner as runner
    import src.agent.session as session_module
    import src.agent.session_lifecycle as lifecycle_module
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
            async def no_compress(self):
                return None
            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compress)
            monkeypatch.setattr(jobs_module, "CRON_DIR", tmp_path / "cron")
            monkeypatch.setattr(jobs_module, "CRON_OUTPUT_DIR", tmp_path / "cron/output")
            monkeypatch.setattr(jobs_module, "JOBS_FILE", tmp_path / "cron/jobs.json")
            jobs = CronJobManager()
            job = CronJob(id="runner-receipt", name="test", prompt="test", agent_type="test",
                          schedule=CronSchedule(kind="interval", every_minutes=10))
            jobs.save_jobs([job])
            model = ScriptedModel(responses=[AIMessage(content="durable runner output")])
            manager = prepare_manager(monkeypatch, model, [])
            scheduler = CronScheduler(manager, jobs)
            manager._cron_job_manager = jobs
            monkeypatch.setattr(jobs, "get_due_jobs", lambda entries: (entries, []))
            async def short_sleep(_):
                await asyncio.sleep(.001)
            monkeypatch.setattr(runner, "asyncio", SimpleNamespace(sleep=short_sleep))
            save = AgentSession.async_save
            output = jobs._save_output
            if failure == "prepare":
                async def failed(self, *args, **kwargs):
                    if (self.session_checkpoint or {}).get("cron_source", {}).get("result_completed_at"):
                        raise OSError("fake prepare JSON failure")
                    return await save(self, *args, **kwargs)
                monkeypatch.setattr(AgentSession, "async_save", failed)
            else:
                monkeypatch.setattr(jobs, "_save_output", lambda *args: False)
            await scheduler._tick()
            original = next(iter(manager.sessions.values()))
            persisted = jobs.load_jobs()[0]
            assert persisted.completed == (0 if failure == "prepare" else 1)
            assert persisted.last_status != "error"
            assert not result_saved(original)
            assert await saver.aget_tuple(original._checkpoint_config()) is not None
            previous_next = persisted.next_run_at
            monkeypatch.setattr(AgentSession, "async_save", save)
            monkeypatch.setattr(jobs, "_save_output", output)
            cold = AgentSession.load(original.session_id)
            manager.register_runtime_session(cold)
            assert (await manager.resume_checkpoint_session(cold.session_id))["cron_result"]["message"] == "已接收"
            final = jobs.load_jobs()[0]
            assert final.completed == 1 and final.last_status == "success" and model.position == 1
            if failure == "output":
                assert final.next_run_at == previous_next
            assert len(list((tmp_path / "cron/output/runner-receipt").glob("*.md"))) == 1
            for session in list(manager.sessions.values()):
                await session.stop_consumer()
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_stale_tick_batch_never_overwrites_later_run_or_confirms_other_job(monkeypatch, tmp_path, backend, caplog):
    from src.agent.session_manager import SessionManager
    from src.cron.scheduler import CronScheduler
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(jobs_module, "CRON_DIR", tmp_path / "cron")
            monkeypatch.setattr(jobs_module, "CRON_OUTPUT_DIR", tmp_path / "cron/output")
            monkeypatch.setattr(jobs_module, "JOBS_FILE", tmp_path / "cron/jobs.json")
            jobs = CronJobManager()
            originals = [CronJob(id=name, name=name, prompt="test", schedule=CronSchedule(kind="interval", every_minutes=10)) for name in ("job-a", "job-b")]
            jobs.save_jobs(originals)
            manager = SessionManager()
            manager._cron_job_manager = jobs
            sources = {}
            for job in originals:
                session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content=f"result {job.id}")])
                session._checkpoint_kind = "cron"
                session._checkpoint_cron_source = {"job_id": job.id, "session_id": session.session_id, "settled": False,
                    "before_completed": 0, "before_last_run_at": None, "before_result_receipt": None}
                await session.send_message("test", checkpoint_recipient={"kind": "cron"})
                manager.register_runtime_session(session)
                sources[job.id] = session
            scheduler = CronScheduler(manager, jobs)
            monkeypatch.setattr(jobs, "get_due_jobs", lambda entries: (entries, []))
            later_id = "later-session-id"
            async def staged(job):
                session = sources[job.id]
                await prepare_cron_result(session, job, "success")
                receive_cron_result(jobs, job, session, session.get_last_assistant_message())
                if job.id == "job-b":
                    # Another existing owner handoff wins the file while this
                    # tick still holds its original two-Job list.
                    fresh = jobs.load_jobs()
                    jobs.mark_job_run(fresh[0], "success", "later result",
                        result_receipt={"session_id": later_id, "turn_id": "later-turn"})
                    jobs.save_jobs(fresh)
                    (tmp_path / "won-jobs").write_bytes((tmp_path / "cron/jobs.json").read_bytes())
                return session.session_id
            monkeypatch.setattr(scheduler, "_run_job", staged)
            await scheduler._tick()
            assert (tmp_path / "cron/jobs.json").read_bytes() == (tmp_path / "won-jobs").read_bytes()
            persisted = jobs.load_jobs()
            assert [job.completed for job in persisted] == [1, 0]
            assert persisted[0].last_result_receipt["session_id"] == later_id
            for session in sources.values():
                assert not result_saved(session)
                assert await saver.aget_tuple(session._checkpoint_config()) is not None
            assert any("本 tick 的结果尚未确认" in record.message for record in caplog.records)
            before = (tmp_path / "cron/jobs.json").read_bytes()
            with pytest.raises(CronResultReceiptConflict):
                await redeliver_cron_result(manager, sources["job-a"])
            assert (tmp_path / "cron/jobs.json").read_bytes() == before
            assert any(later_id in record.message and sources["job-a"].session_id in record.message for record in caplog.records)
    caplog.set_level(logging.INFO)
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_identifiable_active_later_sid_rejects_old_result_without_writes(monkeypatch, tmp_path, backend):
    from src.agent.session_manager import SessionManager
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(jobs_module, "CRON_DIR", tmp_path / "cron")
            monkeypatch.setattr(jobs_module, "CRON_OUTPUT_DIR", tmp_path / "cron/output")
            monkeypatch.setattr(jobs_module, "JOBS_FILE", tmp_path / "cron/jobs.json")
            jobs = CronJobManager()
            job = CronJob(id="active-later", name="test", prompt="test", schedule=CronSchedule(kind="once"))
            jobs.save_jobs([job])
            manager = SessionManager()
            manager._cron_job_manager = jobs
            sessions = []
            for _ in range(2):
                session = build_session(monkeypatch, tmp_path, responses=[AIMessage(content="persisted")])
                session._checkpoint_kind = "cron"
                session._checkpoint_cron_source = {"job_id": job.id, "session_id": session.session_id, "settled": False,
                    "before_completed": 0, "before_last_run_at": None, "before_result_receipt": None}
                await session.send_message("test", checkpoint_recipient={"kind": "cron"})
                manager.register_runtime_session(session)
                sessions.append(session)
            sessions[0].created_at, sessions[1].created_at = "2026-10-17T00:00:00+00:00", "2026-10-17T00:01:00+00:00"
            before = (tmp_path / "cron/jobs.json").read_bytes()
            with pytest.raises(CronResultReceiptConflict):
                await redeliver_cron_result(manager, sessions[0])
            assert (tmp_path / "cron/jobs.json").read_bytes() == before
            assert not list((tmp_path / "cron/output").glob("*/*.md"))
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_tick_rejects_overwriting_received_result_on_job_not_due_here(monkeypatch, tmp_path, backend, caplog):
    from src.agent.session_manager import SessionManager
    from src.cron.scheduler import CronScheduler
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(jobs_module, "CRON_DIR", tmp_path / "cron")
            monkeypatch.setattr(jobs_module, "CRON_OUTPUT_DIR", tmp_path / "cron/output")
            monkeypatch.setattr(jobs_module, "JOBS_FILE", tmp_path / "cron/jobs.json")
            jobs = CronJobManager()
            originals = [CronJob(id=name, name=name, prompt="test", schedule=CronSchedule(kind="interval", every_minutes=10))
                         for name in ("due-a", "not-due-b")]
            jobs.save_jobs(originals)
            runtime = SessionManager()
            runtime._cron_job_manager = jobs
            sources = {}
            for job in originals:
                source = build_session(monkeypatch, tmp_path, responses=[AIMessage(content=f"result {job.id}")])
                source._checkpoint_kind = "cron"
                source._checkpoint_cron_source = {"job_id": job.id, "session_id": source.session_id, "settled": False,
                    "before_completed": 0, "before_last_run_at": None, "before_result_receipt": None}
                await source.send_message("test", checkpoint_recipient={"kind": "cron"})
                runtime.register_runtime_session(source)
                sources[job.id] = source
            scheduler = CronScheduler(runtime, jobs)
            monkeypatch.setattr(jobs, "get_due_jobs", lambda entries: ([entries[0]], []))
            evidence = {}
            async def staged(job):
                source = sources[job.id]
                await prepare_cron_result(source, job, "success")
                receive_cron_result(jobs, job, source, source.get_last_assistant_message())
                await redeliver_cron_result(runtime, sources["not-due-b"])
                evidence["jobs"] = (tmp_path / "cron/jobs.json").read_bytes()
                evidence["outputs"] = {path.name: (path.read_bytes(), path.stat().st_mtime_ns)
                    for path in (tmp_path / "cron/output/not-due-b").glob("*.md")}
                evidence["next"] = jobs.load_jobs()[1].next_run_at
                return source.session_id
            monkeypatch.setattr(scheduler, "_run_job", staged)
            await scheduler._tick()
            assert (tmp_path / "cron/jobs.json").read_bytes() == evidence["jobs"]
            assert {path.name: (path.read_bytes(), path.stat().st_mtime_ns)
                    for path in (tmp_path / "cron/output/not-due-b").glob("*.md")} == evidence["outputs"]
            persisted = jobs.load_jobs()
            assert [job.completed for job in persisted] == [0, 1]
            assert persisted[1].next_run_at == evidence["next"]
            assert not result_saved(sources["due-a"])
            assert await saver.aget_tuple(sources["due-a"]._checkpoint_config()) is not None
            assert result_saved(sources["not-due-b"])
            assert any("本 tick 的结果尚未确认" in record.message for record in caplog.records)
    caplog.set_level(logging.INFO)
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_persisted_model_error_resumes_same_sid_but_cannot_replace_cron_result(monkeypatch, tmp_path, backend):
    from types import SimpleNamespace
    import httpx
    from fastapi import FastAPI
    from src.agent.session import AgentSession
    from src.cron.scheduler import CronScheduler
    from src.web.api_routes import router
    from tests.test_checkpoint_cron_and_standalone import prepare_manager, real_cron_fixture
    from tests.test_checkpoint_failed_tasks import ExhaustedModel
    from tests.test_tool_input_recovery import ScriptedModel
    import src.cron.runner as runner
    import src.agent.session as session_module
    import src.agent.session_lifecycle as lifecycle_module
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
            async def no_compress(self):
                return None
            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compress)
            jobs, job = real_cron_fixture(monkeypatch, tmp_path, "published-error")
            manager = prepare_manager(monkeypatch, ExhaustedModel(responses=[]), [])
            manager._cron_job_manager = jobs
            scheduler = CronScheduler(manager, jobs)
            monkeypatch.setattr(jobs, "get_due_jobs", lambda entries: (entries, []))
            async def short_sleep(_):
                # The job allows 30 polls. Let one poll last until the child settles
                # (at most 1s), so a slow disk cannot spend the whole budget in 30ms.
                running = [task for task in manager._sub_tasks.values() if not task.done()]
                if running:
                    await asyncio.wait(running, timeout=1)
                await asyncio.sleep(.001)
            monkeypatch.setattr(runner, "asyncio", SimpleNamespace(sleep=short_sleep))
            await scheduler._tick()
            source = next(iter(manager.sessions.values()))
            assert jobs.load_jobs()[0].last_status == "error" and jobs.load_jobs()[0].completed == 1
            before = (tmp_path / "cron/jobs.json").read_bytes()
            output_before = {p.name: p.read_bytes() for p in (tmp_path / "cron/output/published-error").glob("*.md")}
            continued = ScriptedModel(responses=[AIMessage(content="recovered native result remains readable")])
            monkeypatch.setattr("src.core.llm_client.create_llm", lambda **kwargs: continued)
            source.compiled_graph = None
            app = FastAPI()
            app.include_router(router)
            app.state.session_manager = manager
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post(f"/api/sessions/{source.session_id}/resume-checkpoint")
                assert response.status_code == 409, response.text
                assert response.json()["detail"]["code"] == "cron_result_receipt_conflict"
                readable = await client.get(f"/api/sessions/{source.session_id}")
                assert readable.status_code == 200
                assert "recovered native result remains readable" in readable.text
            assert continued.position == 1
            assert (tmp_path / "cron/jobs.json").read_bytes() == before
            assert {p.name: p.read_bytes() for p in (tmp_path / "cron/output/published-error").glob("*.md")} == output_before
            assert not result_saved(source) and await saver.aget_tuple(source._checkpoint_config()) is not None
            for session in list(manager.sessions.values()):
                await session.stop_consumer()
    asyncio.run(scenario())
