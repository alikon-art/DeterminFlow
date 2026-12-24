"""Real shared-database checks; durable writes require disposable stores."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.storage


@pytest.fixture
def shared_database(tmp_path):
    from src.database import DatabaseSettings
    return DatabaseSettings(sqlite_path=tmp_path / "df.sqlite", pool_max_size=4, pool_timeout_seconds=5), tmp_path


@asynccontextmanager
async def native_saver(settings):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    async with AsyncSqliteSaver.from_conn_string(str(settings.sqlite_path)) as saver:
        await saver.setup()
        yield saver


def test_rebuild_preserves_native_checkpoint_other_tables_and_memory(shared_database):
    from langgraph.checkpoint.base import empty_checkpoint
    from src.database import connect_database
    from src.session_index.maintenance import SessionIndexMaintenance
    from src.session_index.store import SessionIndexStore
    settings, root = shared_database
    source = root / "sessions" / "session-one.json"
    source.parent.mkdir()
    source.write_text(json.dumps({
        "session_id": "session-one", "session_type": "sub", "status": "completed",
        "record": [{"type": "assistant", "content": "saved body"}], "storage_revision": 1,
        "created_at": "2026-10-30T00:00:00Z", "updated_at": "2026-10-30T00:00:00Z",
    }))
    memory = root / "memory" / "ledgers.sqlite"
    memory.parent.mkdir()
    memory.write_bytes(b"memory migration is out of scope")
    original = source.read_bytes()
    table = "future_core_data"

    async def scenario():
        async with native_saver(settings) as saver:
            checkpoint = empty_checkpoint()
            checkpoint["channel_values"] = {"sentinel": "must survive index rebuild"}
            checkpoint["channel_versions"] = {"sentinel": "1"}
            runnable = await saver.aput(
                {"configurable": {"thread_id": "native-preserve", "checkpoint_ns": ""}},
                checkpoint, {"source": "input", "step": 0, "parents": {}}, {"sentinel": "1"},
            )
            store = SessionIndexStore(settings, root)
            store.initialize()
            with connect_database(settings) as connection:
                connection.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, marker TEXT NOT NULL)")
                connection.execute(f"INSERT INTO {table} VALUES (1, 'preserve')")
                connection.commit()
            maintenance = SessionIndexMaintenance(store)
            result = maintenance.backfill(limit=10, restart=True)
            assert result["complete"] and not result["errors"]
            before = store.get_session("session-one")
            assert before["source_state"] == "ready"
            result = maintenance.rebuild(limit=10, restart=True)
            assert result["complete"] and not result["errors"]
            assert store.get_session("session-one")["updated_at_us"] == before["updated_at_us"]
            stored = await saver.aget_tuple(runnable)
            assert stored is not None
            assert stored.checkpoint["channel_values"]["sentinel"] == "must survive index rebuild"
            with connect_database(settings) as connection:
                row = connection.execute(f"SELECT marker FROM {table} WHERE id=1").fetchone()
                assert row["marker"] == "preserve"
    asyncio.run(scenario())
    assert source.read_bytes() == original
    assert memory.read_bytes() == b"memory migration is out of scope"


def test_benchmark_is_disposable_and_checks_owner_filter(tmp_path):
    from scripts.session_index_benchmark import benchmark
    result = benchmark(60)
    assert result["sessions"] == 60
    assert result["query_samples"] == 100
    assert result["source_errors"] == 0
    assert result["database_bytes"] > 0


def test_reference_projection_retains_actual_turns_and_ignores_provenance():
    from src.session_index.references import cron_references, task_reference_sets
    task = {"workflow_id": "wf", "task_id": "task", "node_states": {
        "node": {"session_id": "current", "checkpoint_turn_id": "current-turn",
                 "attempt_history": [{"session_id": "prior", "checkpoint_turn_id": "prior-turn"}]},
    }, "source_session_id": "copied-origin"}
    refs = task_reference_sets(task)["node"]
    assert {(ref["session_id"], ref["turn_id"]) for ref in refs} == {
        ("current", "current-turn"), ("prior", "prior-turn"),
    }
    assert cron_references({"jobs": [{"id": "cron", "last_result_receipt": {
        "session_id": "cron-session", "turn_id": "cron-turn",
    }}]}) == [{"session_id": "cron-session", "node_id": "cron", "slot": "last_result_receipt",
               "turn_id": "cron-turn"}]


def test_unified_setup_initializes_native_and_index_in_same_database(shared_database):
    from src.database import connect_database
    settings, root = shared_database
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("DF_DATABASE_", "SESSION_CHECKPOINT_"))}
    env.update({"DETERMINFLOW_DATA_DIR": str(root), "SESSION_INDEX_ENABLED": "true",
                "SESSION_CHECKPOINT_ENABLED": "true", "DETERMINFLOW_WORKFLOW_EXECUTOR_MODE": "inline",
                "DF_DATABASE_SQLITE_PATH": str(settings.sqlite_path)})
    result = subprocess.run([sys.executable, "scripts/database_setup.py"], env=env,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["initialized"] == ["native_checkpoints", "session_index"]
    with connect_database(settings) as connection:
        tables = {row["name"] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"checkpoints", "writes", "df_session_index", "df_session_refs"}.issubset(tables)


def test_real_save_deferred_owner_change_and_replay(shared_database, monkeypatch):
    import src.config as config
    import src.database as database
    import src.agent.session as session_module
    from src.session_index.journal import PendingJournal
    from src.session_index.models import IndexIncomplete
    from src.session_index.store import SessionIndexStore
    from src.session_index.sync import replay_pending
    settings, root = shared_database
    monkeypatch.setattr(config, "DATABASE", settings)
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", True)
    monkeypatch.setattr(session_module, "SESSIONS_DIR", root / "sessions")
    store = SessionIndexStore(settings, root)
    store.initialize()
    session = session_module.AgentSession(session_id="owner-transition")
    session.resource_owner = "owner-a"
    session.scope_hash = "scope-a"
    session.save()
    assert store.get_session(session.session_id)["resource_owner"] == "owner-a"
    session.resource_owner = "owner-b"
    session.scope_hash = "scope-b"

    def database_unavailable(*args, **kwargs):
        raise RuntimeError("injected database outage")

    with monkeypatch.context() as outage:
        outage.setattr(database, "connect_database", database_unavailable)
        session.save()
    source = root / "sessions" / f"{session.session_id}.json"
    committed = source.read_bytes()
    assert json.loads(committed)["resource_owner"] == "owner-b"
    assert PendingJournal(root).pending_paths(1)
    with pytest.raises(IndexIncomplete):
        store.get_session(session.session_id)
    page = store.list_sessions(resource_owner="owner-a")
    assert page["items"] == [] and page["complete"] is False
    result = replay_pending(root, store=store)
    assert result["succeeded"] == 1 and result["failed"] == 0
    assert not PendingJournal(root).pending_paths(1)
    assert store.get_session(session.session_id)["resource_owner"] == "owner-b"
    assert store.list_sessions(resource_owner="owner-a")["items"] == []
    assert len(store.list_sessions(resource_owner="owner-b", scope_hash="scope-b")["items"]) == 1
    assert source.read_bytes() == committed


def test_real_task_and_cron_references_keep_turns_and_release_empty_sets(shared_database, monkeypatch):
    import src.config as config
    import src.cron.jobs as cron_module
    from src.cron.types import CronJob, CronSchedule
    from src.session_index.store import SessionIndexStore
    from src.workflow.task_persistence import write_task_state_file
    settings, root = shared_database
    monkeypatch.setattr(config, "DATABASE", settings)
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", True)
    monkeypatch.setattr(cron_module, "CRON_DIR", root / "cron")
    monkeypatch.setattr(cron_module, "JOBS_FILE", root / "cron/jobs.json")
    store = SessionIndexStore(settings, root)
    store.initialize()
    task_path = root / "workflows/wf/tasks/task.json"
    task = {"task_id": "task", "workflow_id": "wf", "node_states": {
        "node": {"session_id": "held-session", "checkpoint_turn_id": "node-turn"},
    }}
    write_task_state_file(task_path, task)
    assert {(row["ref_kind"], row["turn_id"]) for row in store.get_references("held-session")} == {
        ("node", "node-turn"),
    }
    task["node_states"] = {}
    write_task_state_file(task_path, task)
    assert store.get_references("held-session") == []
    job = CronJob(id="cron", name="test", prompt="no execution", schedule=CronSchedule(kind="interval"),
                  last_result_receipt={"session_id": "held-session", "turn_id": "cron-turn"})
    manager = cron_module.CronJobManager()
    manager.save_jobs([job])
    assert {(row["ref_kind"], row["turn_id"]) for row in store.get_references("held-session")} == {
        ("cron", "cron-turn"),
    }
    manager.save_jobs([])
    assert store.get_references("held-session") == []


def test_disabled_sync_preserves_existing_index_invalidation(shared_database, monkeypatch):
    import src.config as config
    from src.session_index.journal import PendingJournal
    from src.session_index.store import SessionIndexStore
    from src.session_index.sync import persist_source, replay_pending
    settings, root = shared_database
    monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", True)
    store = SessionIndexStore(settings, root)
    store.initialize()
    source = root / "sessions/toggled.json"
    data = {"session_id": "toggled", "resource_owner": "before", "record": []}
    persist_source("session", source, data, data_dir=root, store=store)
    with monkeypatch.context() as disabled:
        disabled.setattr(config, "SESSION_INDEX_ENABLED", False)
        data["resource_owner"] = "after"
        persist_source("session", source, data, data_dir=root, store=store)
        assert replay_pending(root, store=store)["disabled"] is True
    assert PendingJournal(root).pending_paths(1)
    page = store.list_sessions(resource_owner="before")
    assert page["items"] == [] and page["complete"] is False
    assert replay_pending(root, store=store)["succeeded"] == 1
    assert store.get_session("toggled")["resource_owner"] == "after"


def test_first_sqlite_save_initializes_empty_coverage_without_backfill(tmp_path, monkeypatch):
    import src.config as config
    from src.database import DatabaseSettings
    from src.session_index.store import SessionIndexStore
    from src.session_index.sync import persist_source
    settings = DatabaseSettings(sqlite_path=tmp_path / "df.sqlite")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "DATABASE", settings)
    monkeypatch.setattr(config, "SESSION_INDEX_ENABLED", True)
    source = tmp_path / "sessions/first.json"
    persist_source("session", source, {"session_id": "first", "record": []}, data_dir=tmp_path)
    store = SessionIndexStore(settings, tmp_path)
    assert store.get_session("first")["complete"] is True
    assert store.list_sessions()["complete"] is True
