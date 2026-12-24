"""Every edit forks a new SID from complete ordinary record history."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.agent.session import AgentSession
from src.agent.checkpoint_branches import CheckpointBranchError
from src.agent.checkpoint_turns import result_saved
from tests.checkpoint_fork_fixtures import history_source
from tests.test_session_checkpoint import install_saver, native_saver, no_op
from tests.test_tool_input_recovery import ScriptedModel


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("kind", ["standalone", "workflow", "cron"])
def test_fork_uses_new_sid_full_prefix_and_independent_usage(monkeypatch, tmp_path, backend, kind):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, kind)
            before = deepcopy(source.to_dict())
            task_before = workflow._get_task_path(source.workflow_id, source.task_id).read_bytes() if workflow else None
            target_message = next(entry for entry in source.record if entry.get("content") == "replace this")
            result = await manager.fork_session_checkpoint(source.session_id, target_message["id"])
            target = manager.get_session(result["session_id"])
            assert target.session_id != source.session_id
            assert result["source_session_id"] == source.session_id and result["source_message_id"] == target_message["id"]
            assert result["root_session_id"] == source.session_id
            assert not {"branch_id", "source_checkpoint_id"} & result.keys()
            assert [entry["content"] for entry in target.record] == ["old question", "old answer"]
            assert target.record[0]["attachments"] == source.record[0]["attachments"]
            assert all(entry["inherited_from_session_id"] == source.session_id for entry in target.record)
            assert all(not entry.get("checkpoint_ref") for entry in target.record)
            assert target.get_token_usage_calls() == [] and target.get_cumulative_token_usage() == {} and target.token_usage is None
            assert not target.workflow_id and not target.task_id and not target.node_id and not target.parent_id
            assert target.workspace_path != source.workspace_path
            assert "thread_id" not in target.session_checkpoint  # No seed thread or copied summary.
            assert source.to_dict() == before
            if workflow:
                assert workflow._get_task_path(source.workflow_id, source.task_id).read_bytes() == task_before
            target._check_and_compress_messages = no_op
            manager._configure_branch_session(target)
            assert await target.send_message("own input") == "independent reply"
            assert result_saved(target) and await saver.aget_tuple(target._checkpoint_config()) is None
            inherited_fork = await manager.fork_session_checkpoint(target.session_id, user_index=1)
            assert inherited_fork["session_id"] not in {source.session_id, target.session_id}
            assert inherited_fork["source_session_id"] == target.session_id
            assert manager.get_session(inherited_fork["session_id"]).record == []
            related = await manager.related_sessions(target.session_id)
            assert {entry["session_id"] for entry in related["sessions"]} == {source.session_id, target.session_id, inherited_fork["session_id"]}
            assert (await manager.open_related_session(source.session_id, target.session_id))["session_id"] == target.session_id
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_precompression_and_disabled_round_records_fork_without_native_history(monkeypatch, tmp_path, backend):
    import src.config as config
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, _ = await history_source(monkeypatch, tmp_path, "standalone")
            source.lc_messages = [AIMessage(content="old summary must not be replayed")]
            source.record.insert(2, {"id": "display_compression", "type": "compression_divider", "event": {"summary": "old summary"}})
            await source.async_save(force=True, strict=True)
            old_record = deepcopy(source.record)
            result = await manager.fork_session_checkpoint(source.session_id, user_index=2)
            target = manager.get_session(result["session_id"])
            assert [message.content for message in target.lc_messages] == ["old question", "old answer"]
            assert target.record[:2][0]["attachments"] == old_record[0]["attachments"]
            # Completed rounds remain editable across off/on and cold reload.
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", False)
            source.setup_graph(ScriptedModel(responses=[AIMessage(content="off answer")]), [])
            await source.send_message("off question")
            await source.async_save(force=True, strict=True)
            monkeypatch.setattr(config, "SESSION_CHECKPOINT_ENABLED", True)
            cold = AgentSession.load(source.session_id)
            manager.register_runtime_session(cold)
            fork = await manager.fork_session_checkpoint(cold.session_id, user_index=3)
            assert fork["session_id"] != cold.session_id
            assert "history_gap" not in cold.session_checkpoint
            child = manager.get_session(fork["session_id"])
            assert any(message.content == "replace this" for message in child.lc_messages)
            assert all(message.content != "old summary must not be replayed" for message in child.lc_messages)
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_source_delete_and_nested_lineage_preserve_own_continuation(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, _ = await history_source(monkeypatch, tmp_path, "standalone")
            first = await manager.fork_session_checkpoint(source.session_id, user_index=2, new_content="child input")
            target = manager.get_session(first["session_id"])
            target._check_and_compress_messages = no_op
            second = await manager.fork_session_checkpoint(target.session_id, message_id=target.record[-2]["id"])
            descendant = manager.get_session(second["session_id"])
            assert second["root_session_id"] == source.session_id
            await manager.delete_session(source.session_id)
            refork = await manager.fork_session_checkpoint(target.session_id, user_index=1)
            assert refork["root_session_id"] == source.session_id
            assert manager.get_session(refork["session_id"]).record == []
            related = await manager.related_sessions(descendant.session_id)
            assert {entry["session_id"] for entry in related["sessions"]} == {target.session_id, descendant.session_id, refork["session_id"]}
            descendant._check_and_compress_messages = no_op
            descendant.setup_graph(ScriptedModel(responses=[AIMessage(content="no source needed")]), [])
            assert await descendant.send_message("fresh input") == "no source needed"
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("active", ["task", "downstream"])
def test_original_workflow_activity_rejects_fork_and_open_without_changes(monkeypatch, tmp_path, backend, active):
    from src.workflow.definition import NodeExecutionState
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            child = await manager.fork_session_checkpoint(source.session_id, user_index=2)
            task = workflow._load_task(source.workflow_id, source.task_id)
            if active == "task":
                task.status = "running"
            else:
                task.node_states["writer"].child_states["active-child"] = NodeExecutionState(node_id="active-child", status="running")
            workflow._save_task(task)
            task_path = workflow._get_task_path(task.workflow_id, task.task_id)
            before = task_path.read_bytes(), deepcopy(source.to_dict()), set(manager.sessions)
            for result in (await manager.fork_session_checkpoint(source.session_id, user_index=1),
                           await manager.open_related_session(source.session_id, child["session_id"]),
                           await manager.open_related_session(child["session_id"], source.session_id)):
                assert not result["success"] and result["code"] == "task_running"
            assert (task_path.read_bytes(), source.to_dict(), set(manager.sessions)) == before
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_unrelated_session_cannot_open_public_workflow_as_related(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, "workflow")
            unrelated = AgentSession(session_type="sub", agent_type="test")
            manager.register_runtime_session(unrelated)
            before = workflow._get_task_path(source.workflow_id, source.task_id).read_bytes()
            with pytest.raises(CheckpointBranchError) as rejected:
                await manager.open_related_session(unrelated.session_id, source.session_id)
            assert rejected.value.code == "session_not_related" and rejected.value.status_code == 404
            assert workflow._get_task_path(source.workflow_id, source.task_id).read_bytes() == before
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_complete_record_copy_preserves_unreceived_input_but_excludes_it_from_model(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, _ = await history_source(monkeypatch, tmp_path, "standalone")
            source.record.insert(2, {"id": "msg_00099", "type": "user", "content": "never received",
                                     "input_receipt": {"state": "not_received", "turn_id": "unreceived-turn"}})
            await source.async_save(force=True, strict=True)
            result = await manager.fork_session_checkpoint(source.session_id, user_index=3)
            child = manager.get_session(result["session_id"])
            assert [entry.get("content") for entry in child.record] == ["old question", "old answer", "never received"]
            assert [message.content for message in child.lc_messages] == ["old question", "old answer"]
            child._check_and_compress_messages = no_op
            manager._configure_branch_session(child)
            assert await child.send_message("own accepted input") == "independent reply"
            assert [message.content for message in child.lc_messages] == ["old question", "old answer", "own accepted input", "independent reply"]
    asyncio.run(scenario())


# --- Merged from test_checkpoint_branch_cron_publish.py ---
"""Cron permits history forks only after existing output and jobs persistence."""

import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
from src.agent.checkpoint_branches import CheckpointBranchError
from src.agent.session import AgentSession
from src.cron.checkpoint_history import settle_cron_history
from src.cron.jobs import CronJobManager
from src.cron.runner import run_job
from src.cron.scheduler import CronScheduler
from src.cron.types import CronJob, CronSchedule
from src.web.api_routes import router
from tests.test_checkpoint_cron_and_standalone import prepare_manager
from tests.test_session_checkpoint import install_saver, native_saver
from tests.test_tool_input_recovery import ScriptedModel


# Cover the three entry points, uncommitted output, and publication failure.
# Run the scheduler on both stores.
@pytest.mark.parametrize("backend,lane", [
    ('sqlite', 'tick'),
    ('sqlite', 'http'),
    ('sqlite', 'tool'),
    ('sqlite', 'unsaved'),
    ('sqlite', 'output_error'),
])
def test_existing_cron_publish_boundary_and_independent_result(monkeypatch, tmp_path, backend, lane):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))
            async def no_compression(self, **kwargs):
                return None
            monkeypatch.setattr(AgentSession, "_check_and_compress_messages", no_compression)
            manager = prepare_manager(monkeypatch, ScriptedModel(responses=[AIMessage(content="original Cron output")]), [])
            manager._make_event_callback = lambda _: None
            import src.cron.jobs as jobs_module
            cron_dir = tmp_path / "cron"
            monkeypatch.setattr(jobs_module, "CRON_DIR", cron_dir)
            monkeypatch.setattr(jobs_module, "CRON_OUTPUT_DIR", cron_dir / "output")
            monkeypatch.setattr(jobs_module, "JOBS_FILE", cron_dir / "jobs.json")
            job_manager = CronJobManager()
            scheduler = CronScheduler(manager, job_manager)
            manager._cron_scheduler, manager._cron_job_manager = scheduler, job_manager
            job = CronJob(id="actual-cron-id", name="fixture", prompt="original input", agent_type="test",
                          schedule=CronSchedule(kind="once", at="2020-01-01T00:00:00+00:00"), next_run_at="2020-01-01T00:00:00+00:00")
            job_manager.save_jobs([job])
            import src.cron.runner as runner_module
            async def short_sleep(_):
                await asyncio.sleep(.001)
            monkeypatch.setattr(runner_module, "asyncio", SimpleNamespace(sleep=short_sleep))
            if lane == "output_error":
                monkeypatch.setattr(job_manager, "_save_output", lambda *args: False)
            try:
                if lane == "tick":
                    monkeypatch.setattr(job_manager, "get_due_jobs", lambda jobs: (jobs, []))
                    await scheduler._tick()
                elif lane == "http":
                    app = FastAPI()
                    app.include_router(router)
                    app.state.session_manager = manager
                    app.state.cron_scheduler, app.state.cron_job_manager = scheduler, job_manager
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                        response = await client.post(f"/api/cron/jobs/{job.id}/run")
                        assert response.status_code == 200, response.text
                elif lane == "tool":
                    from src.tools.cron_tools import _action_run
                    assert json.loads(await _action_run(scheduler, job_manager, {"job_id": job.id}))["success"]
                else:
                    session_id = await run_job(manager, job_manager, job)
                    if lane == "output_error":
                        job_manager.save_jobs([job])
                        await settle_cron_history(manager, session_id)
                source = next(session for session in manager.sessions.values() if session._checkpoint_kind == "cron")
                metadata = source.session_checkpoint["cron_source"]
                assert metadata["job_id"] == job.id and metadata["session_id"] == source.session_id
                if lane in {"unsaved", "output_error"}:
                    assert metadata["settled"] is False
                    with pytest.raises(CheckpointBranchError, match="结果发布"):
                        await manager.fork_session_checkpoint(source.session_id, source.record[0]["id"])
                    return
                assert metadata["published"] is True and metadata["settled"] is True
                original_files = {str(path.relative_to(cron_dir)): path.read_bytes() for path in cron_dir.rglob("*") if path.is_file()}
                native = deepcopy(await saver.aget_tuple(source._checkpoint_config()))
                assert native is None
                result = await manager.fork_session_checkpoint(source.session_id, source.record[0]["id"])
                target = manager.get_session(result["session_id"])
                target.setup_graph(ScriptedModel(responses=[AIMessage(content="independent Cron history")]), [])
                await target.send_message("independent new input")
                assert not target.parent_id and target._checkpoint_kind == "standalone"
                assert {str(path.relative_to(cron_dir)): path.read_bytes() for path in cron_dir.rglob("*") if path.is_file()} == original_files
                assert await saver.aget_tuple(source._checkpoint_config()) == native
            finally:
                for session in list(manager.sessions.values()):
                    await session.stop_consumer()
    asyncio.run(scenario())


# --- Merged from test_checkpoint_branch_failures.py ---
"""Fork JSON failures and legacy multi-branch data fail without source writes."""

import asyncio
from copy import deepcopy

import pytest

from src.agent.checkpoint_branches import CheckpointBranchError
from src.agent.session import AgentSession
from tests.checkpoint_fork_fixtures import history_source
from tests.test_session_checkpoint import install_saver, native_saver


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("kind", ["standalone", "workflow", "cron"])
def test_json_create_failure_preserves_source_and_task(monkeypatch, tmp_path, backend, kind):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, kind)
            before = deepcopy(source.to_dict())
            disk = (tmp_path / f"{source.session_id}.json").read_bytes()
            original = AgentSession.async_save
            async def fail(self, *args, **kwargs):
                if self.session_id != source.session_id:
                    raise OSError("fake new Session save failed")
                return await original(self, *args, **kwargs)
            monkeypatch.setattr(AgentSession, "async_save", fail)
            if workflow:
                result = await manager.fork_session_checkpoint(source.session_id, user_index=2, new_content="never run")
                assert result["code"] == "checkpoint_branch_create_failed"
            else:
                with pytest.raises(CheckpointBranchError) as error:
                    await manager.fork_session_checkpoint(source.session_id, user_index=2, new_content="never run")
                assert error.value.code == "checkpoint_branch_create_failed"
            assert source.to_dict() == before
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == disk
            assert len(manager.sessions) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
def test_legacy_multiple_native_branches_are_retained_and_explicitly_rejected(monkeypatch, tmp_path, backend):
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, _ = await history_source(monkeypatch, tmp_path, "standalone")
            source.session_checkpoint.update(branch_id="main", branches={"main": {"parent": None}, "old-fork": {"parent": {"branch_id": "main"}}})
            await source.async_save(force=True, strict=True)
            before = (tmp_path / f"{source.session_id}.json").read_bytes()
            with pytest.raises(CheckpointBranchError) as error:
                await manager.fork_session_checkpoint(source.session_id, user_index=1)
            assert error.value.code == "legacy_checkpoint_branches_unsupported"
            assert (tmp_path / f"{source.session_id}.json").read_bytes() == before
    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["sqlite"])
@pytest.mark.parametrize("kind", ["workflow", "cron"])
def test_target_gate_and_unverified_cron_reject_before_writes(monkeypatch, tmp_path, backend, kind):
    import src.config as config
    async def scenario():
        async with native_saver(backend, tmp_path) as saver:
            install_saver(monkeypatch, saver)
            manager, source, workflow = await history_source(monkeypatch, tmp_path, kind)
            if kind == "workflow":
                monkeypatch.setattr(config, "SESSION_CHECKPOINT_STANDALONE_ENABLED", False)
            else:
                source.session_checkpoint["cron_source"]["settled"] = False
                await source.async_save(force=True, strict=True)
            files = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
            before = deepcopy(source.to_dict())
            def forbidden(*args, **kwargs):
                pytest.fail("rejected fork cannot assemble an independent model")
            monkeypatch.setattr(manager, "_configure_branch_session", forbidden)
            if workflow:
                rejected = await manager.fork_session_checkpoint(source.session_id, user_index=1, new_content="never run")
                assert rejected["code"] == "checkpoint_disabled"
            else:
                with pytest.raises(CheckpointBranchError) as rejected:
                    await manager.fork_session_checkpoint(source.session_id, user_index=1, new_content="never run")
                assert rejected.value.code == "cron_history_not_settled"
            assert source.to_dict() == before and len(manager.sessions) == 1
            assert {path: path.read_bytes() for path in tmp_path.rglob("*.json")} == files
    asyncio.run(scenario())
