"""Existing synchronous/asynchronous source save entry points share one protocol."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace
import threading

import pytest

import src.config as config
import src.agent.session as session_module
import src.cron.jobs as cron_module
import src.workflow.manager as manager_module
from src.agent.session import AgentSession, SessionPersistenceManager
from src.cron.jobs import CronJobManager
from src.cron.types import CronJob, CronSchedule
from src.session_index import journal, sync
from src.workflow.engine import WorkflowEngine
from src.workflow.manager import WorkflowManager
from src.workflow.runtime_models import WorkflowTask
from tests.test_session_index_persistence import FakeStore


@pytest.fixture
def injected_store(tmp_path, monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(sync, "index_enabled", lambda: True)
    monkeypatch.setattr(sync, "_get_default_store", lambda root: store)
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(cron_module, "JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr(cron_module, "CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr(cron_module, "CRON_OUTPUT_DIR", tmp_path / "cron" / "output")
    monkeypatch.setattr(config, "WORKFLOWS_DIR", tmp_path / "workflows")
    monkeypatch.setattr(manager_module, "WORKFLOWS_DIR", tmp_path / "workflows")
    monkeypatch.setattr(manager_module, "DATA_DIR", tmp_path)
    return store


def test_session_direct_repeated_save_and_sql_failure_keep_revision(tmp_path, injected_store):
    session = AgentSession(session_id="direct")
    initial_time = session.updated_at
    injected_store.fail = True
    session.save()
    session.status = "completed"
    session.save()
    assert session.storage_revision == 2
    assert session.updated_at == initial_time
    assert len(journal.PendingJournal(tmp_path).pending_paths(5)) == 1
    loaded = AgentSession.load("direct")
    assert loaded.storage_revision == 2
    injected_store.fail = False
    loaded.save()
    assert loaded.storage_revision == 2
    assert injected_store.sessions["direct"]["status"] == "completed"
    assert not journal.PendingJournal(tmp_path).pending_paths(1)


def test_session_sync_and_async_saves_share_source_revision(tmp_path, injected_store):
    async def scenario():
        session = AgentSession(session_id="parallel")
        await asyncio.gather(*(asyncio.to_thread(session.save) for _ in range(8)))
        assert session.storage_revision == 1
        session.status = "completed"
        await session.async_save(force=True, strict=True)
        assert session.storage_revision == 2
        assert not session._save_dirty
        assert AgentSession.load("parallel").storage_revision == 2

    asyncio.run(scenario())


def test_existing_flush_lifecycle_repairs_clean_source_after_sql_recovers(tmp_path, injected_store):
    async def scenario():
        session = AgentSession(session_id="repair-clean")
        persistence = SessionPersistenceManager()
        persistence.register(session)
        injected_store.fail = True
        await session.async_save(force=True, strict=True)
        assert not session._save_dirty
        assert session.storage_revision == 1
        injected_store.fail = False
        await persistence.flush_all()
        assert injected_store.sessions["repair-clean"]["storage_revision"] == 1
        assert not journal.PendingJournal(tmp_path).pending_paths(1)

    asyncio.run(scenario())


def test_pending_scan_failure_never_prevents_source_flush(tmp_path, injected_store, monkeypatch):
    monkeypatch.setattr(sync, "replay_pending", lambda *args, **kwargs: (_ for _ in ()).throw(PermissionError()))

    async def scenario():
        persistence = SessionPersistenceManager()
        session = AgentSession(session_id="flush-source")
        persistence.register(session)
        await session.async_save()
        await persistence.flush_all()
        assert AgentSession.load("flush-source").storage_revision == 1
        assert not session._save_dirty

    asyncio.run(scenario())


def test_session_visible_revision_survives_strict_directory_fsync_failure(tmp_path, injected_store, monkeypatch):
    path = tmp_path / "sessions" / "fsync.json"
    original = journal.fsync_directory
    failed = False

    def fail_once(directory):
        nonlocal failed
        if directory == path.parent and path.exists() and not failed:
            failed = True
            raise OSError("directory fsync failed")
        original(directory)

    monkeypatch.setattr(journal, "fsync_directory", fail_once)

    async def scenario():
        session = AgentSession(session_id="fsync")
        with pytest.raises(OSError, match="directory fsync"):
            await session.async_save(force=True, strict=True)
        assert session._save_dirty
        assert session.storage_revision == 1
        session.status = "completed"
        await session.async_save(force=True, strict=True)
        assert session.storage_revision == 2
        assert not session._save_dirty
        assert AgentSession.load("fsync").status == "completed"

    asyncio.run(scenario())


def test_task_manager_roundtrip_and_stale_object_protection(tmp_path, injected_store):
    manager = WorkflowManager(SimpleNamespace(sessions={}))
    task = WorkflowTask(task_id="task", workflow_id="wf", main_session_id="main")
    injected_store.fail = True
    manager._save_task(task)
    assert task.storage_revision == 1
    stale = WorkflowTask.from_dict(deepcopy(task.to_dict()))
    task.main_session_id = None
    manager._save_task(task)
    assert task.storage_revision == 2
    with pytest.raises(journal.StaleSourceRevisionError):
        manager._save_task(stale)
    assert manager._load_task("wf", "task").storage_revision == 2
    injected_store.fail = False
    sync.replay_pending(tmp_path, store=injected_store)
    assert injected_store.references[("task", "wf/task")] == (2, [])


def test_task_engine_updates_revision_after_cancellation_drains_source(tmp_path, injected_store, monkeypatch):
    engine = WorkflowEngine(SimpleNamespace(sessions={}, main_session_id=""))
    task = WorkflowTask(task_id="engine", workflow_id="wf")
    original = engine._do_save_task_state
    started, finish = threading.Event(), threading.Event()

    def delayed(*args):
        started.set()
        assert finish.wait(5)
        original(*args)

    monkeypatch.setattr(engine, "_do_save_task_state", delayed)

    async def scenario():
        saving = asyncio.create_task(engine._save_task_state("wf", task))
        assert await asyncio.to_thread(started.wait, 3)
        saving.cancel()
        await asyncio.sleep(0)
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await saving
        assert task.storage_revision == 1
        task.status = "completed"
        await engine._save_task_state("wf", task)
        assert task.storage_revision == 2
        assert json.loads((tmp_path / "workflows/wf/tasks/engine.json").read_text())["storage_revision"] == 2

    asyncio.run(scenario())


def test_cron_current_and_empty_holders_replay_and_stale_save_rejected(tmp_path, injected_store):
    manager = CronJobManager()
    job = CronJob(id="job", name="test", prompt="test", schedule=CronSchedule("once"),
                  last_result_receipt={"session_id": "receipt", "turn_id": "turn"})
    manager.save_jobs([job])
    assert injected_store.references[("cron", "jobs")][1] == [
        {"session_id": "receipt", "node_id": "job", "slot": "last_result_receipt", "turn_id": "turn"}]
    old = manager.load_jobs()
    current = manager.load_jobs()
    current.clear()
    injected_store.fail = True
    manager.save_jobs(current)
    assert current.storage_revision == 2
    with pytest.raises(journal.StaleSourceRevisionError):
        manager.save_jobs(old)
    injected_store.fail = False
    sync.replay_pending(tmp_path, store=injected_store)
    assert injected_store.references[("cron", "jobs")] == (2, [])
    assert manager.load_jobs() == []


def test_malformed_reference_source_is_unknown_and_preserves_old_holders(tmp_path, injected_store):
    path = tmp_path / "workflows/wf/tasks/task.json"
    data = {"task_id": "task", "workflow_id": "wf", "main_session_id": "main",
            "node_states": {"node": {"session_id": "node"}}}
    sync.persist_source("task", path, data, data_dir=tmp_path, store=injected_store)
    malformed = dict(data, node_states={"node": None})
    sync.persist_source("task", path, malformed, data_dir=tmp_path, store=injected_store)
    assert injected_store.references[("node", "wf/task")] == (
        1, [{"session_id": "node", "node_id": "node", "slot": "node_states.node"}])
    assert journal.PendingJournal(tmp_path).pending_paths(1)
    assert injected_store.errors


def test_relocated_source_never_opens_the_configured_real_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "real-data")
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path / "relocated/sessions")
    monkeypatch.setattr(sync, "index_enabled", lambda: True)
    session = AgentSession(session_id="relocated")
    session.save()
    assert not (tmp_path / "real-data").exists()
    assert journal.PendingJournal(tmp_path / "relocated").pending_paths(1)
