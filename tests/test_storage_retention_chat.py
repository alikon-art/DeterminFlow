"""Inactive chat conversations are archived, restored and deleted with what hangs off them."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

import src.session_index.sync as sync
import src.storage_retention.service as service_module
from src.agent.session import AgentSession
from src.agent.session_catalog import SessionCatalog
from src.agent.session_manager import SessionManager
from src.storage_retention.archive import find_archive, list_archives, read_package, restore_unit
from src.storage_retention.service import StorageRetentionService
from src.storage_retention.settings import StorageSettings, StorageSettingsStore
from src.storage_retention.units import TaskHeaders, discover_chat_units
from src.web.ws_handlers import handle_chat_ws
from tests.test_session_residency import _write_session
from tests.test_storage_retention import (  # noqa: F401  (root is a fixture)
    ANCIENT, CUTOFF, FRESH, NOW, OLD, _age, _archive, _discover, _metadata, _session, _task, root,
)


def _chat(root, session_id: str, *, updated_at: str = OLD, session_type: str = "main",
          parent_id: str | None = None, title: str = "", **extra) -> Path:
    _write_session(root.sessions_dir, session_id, session_type=session_type, parent_id=parent_id,
                   status="running" if session_type == "main" else "completed", task_description=title,
                   runtime_scope="interactive", updated_at=updated_at)
    path = root.sessions_dir / f"{session_id}.json"
    if extra:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(extra)
        path.write_text(json.dumps(data), encoding="utf-8")
    return _age(path, updated_at)


def _conversation(root, name: str = "chat-1", *, stamp: str = OLD, with_task: bool = True) -> dict[Path, bytes]:
    """A conversation with a sub agent and a Task it started, which ran one node session."""
    paths = [
        _chat(root, name, title="重构登录流程", updated_at=stamp),
        _chat(root, f"{name}-helper", session_type="sub", parent_id=name, updated_at=stamp),
    ]
    if with_task:
        paths.extend([
            _session(root, f"{name}-node", task_id=f"{name}-task", updated_at=stamp,
                     session_checkpoint={"thread_id": f"{name}-node:main"}),
            _task(root, f"{name}-task", stamp=stamp, main=name, nodes=(f"{name}-node",)),
        ])
    return {path: path.read_bytes() for path in paths}


def _discover_chat(root, *, cron_ids=frozenset(), entries=None):
    if entries is None:
        catalog = SessionCatalog()
        catalog.scan(root.sessions_dir)
        entries = catalog.values()
    return discover_chat_units(entries, task_headers=TaskHeaders().scan(root.workflows_dir), cutoff=CUTOFF,
                               cron_ids=cron_ids)


def test_an_inactive_conversation_is_packed_with_its_task_and_restores_as_active(root):
    originals = _conversation(root)
    kept = _conversation(root, "chat-fresh", stamp=FRESH)
    images = {name: root.data_dir / "tool-images" / name for name in ("chat-1", "chat-1-node", "chat-fresh")}
    for directory in images.values():
        directory.mkdir(parents=True)
        (directory / ("a" * 64)).write_bytes(b"image")

    units, skipped = _discover_chat(root)

    assert [(unit.unit_id, unit.title) for unit in units] == [("chat.chat-1", "重构登录流程")]
    assert skipped == {"retained": 1}
    # The Task follows its conversation; it is never a Workflow unit of its own.
    assert _discover(root) == ([], {"chat_attached": 1, "retained": 1})
    manifest = _archive(root, units[0])
    assert (manifest["kind"], manifest["session_count"], manifest["task_count"]) == ("chat", 3, 1)
    assert manifest["checkpoint_threads"] == ["chat-1-node:main"]
    assert not any(path.exists() for path in originals)
    # Images returned by tools are dropped, not packed.
    assert [name for name, directory in images.items() if directory.exists()] == ["chat-fresh"]
    assert all(name.startswith(("sessions/", "workflows/")) for name in manifest["members"])
    assert all(path.read_bytes() == raw for path, raw in kept.items())
    assert [(meta["unit_id"], meta["kind"]) for meta in list_archives(root.archive_dir)] == [("chat.chat-1", "chat")]

    restore_unit("chat.chat-1", data_dir=root.data_dir, archive_dir=root.archive_dir, now=NOW)

    conversation = root.sessions_dir / "chat-1.json"
    assert all(path.read_bytes() == raw for path, raw in originals.items() if path != conversation)
    restored = json.loads(conversation.read_text(encoding="utf-8"))
    assert restored["updated_at"] == NOW.isoformat()
    assert {**restored, "updated_at": OLD} == json.loads(originals[conversation])
    # Restoring counts as activity, so the next pass leaves the conversation alone.
    assert _discover_chat(root) == ([], {"retained": 2})


# Active task, recent member/task, missing member time, Cron reference,
# outside fork and foreign task each retain a conversation.
@pytest.mark.parametrize("case, reason", [
    ("task_running", "task_active"),
    ("member_recent", "retained"),
    ("task_recent", "retained"),
    ("member_without_time", "timestamp_unknown"),
    ("cron_receipt", "cron_reference"),
    ("fork_outside", "checkpoint_lineage"),
    ("foreign_task", "foreign_task"),
])
def test_a_conversation_that_is_not_plainly_inactive_stays(root, case, reason):
    cron_ids: frozenset[str] = frozenset()
    entries = None
    _conversation(root)
    if case == "task_running":
        _task(root, "chat-1-task", status="running", main="chat-1", nodes=("chat-1-node",))
    elif case == "member_recent":
        _chat(root, "chat-1-helper", session_type="sub", parent_id="chat-1", updated_at=FRESH)
    elif case == "task_recent":
        _task(root, "chat-1-task", stamp=FRESH, main="chat-1", nodes=("chat-1-node",))
    elif case == "member_without_time":
        _chat(root, "chat-1-helper", session_type="sub", parent_id="chat-1", updated_at="not-a-time")
    elif case == "cron_receipt":
        cron_ids = frozenset({"chat-1-helper"})
    elif case == "fork_outside":
        catalog = SessionCatalog()
        catalog.scan(root.sessions_dir)
        origin = {"root_session_id": "chat-1-helper", "source_session_id": "chat-1-helper"}
        entries = [*catalog.values(), _metadata("fork", workflow_id=None, task_id=None, checkpoint_origin=origin)]
    elif case == "foreign_task":
        # The sub agent's file also names a Task that belongs to someone else.
        _chat(root, "chat-1-helper", session_type="sub", parent_id="chat-1", workflow_id="wf-novel",
              task_id="task-elsewhere")
        _task(root, "task-elsewhere", main="another-main")

    units, skipped = _discover_chat(root, cron_ids=cron_ids, entries=entries)

    assert units == []
    assert skipped == {reason: 1}


def test_plugin_owned_and_detached_sessions_are_never_conversations(root):
    _chat(root, "plugin-main", resource_owner="bishu-novel")
    _chat(root, "assistant", session_type="sub", lifecycle_profile="detached_conversation",
          resource_owner="bishu-novel")
    _chat(root, "loose-sub", session_type="sub")

    assert _discover_chat(root) == ([], {})


def test_an_interrupted_conversation_archive_is_finished_by_the_next_pass(root, monkeypatch):
    originals = _conversation(root)
    unit = _discover_chat(root)[0][0]
    remove = sync.remove_source

    def fail_on_task(kind, path, **options):
        if kind == "task":
            raise OSError("disk went away")
        return remove(kind, path, **options)

    monkeypatch.setattr(sync, "remove_source", fail_on_task)
    with pytest.raises(OSError):
        _archive(root, unit)
    # The conversation itself is removed last, so the unit is still discoverable.
    assert (root.sessions_dir / "chat-1.json").exists()
    assert not (root.sessions_dir / "chat-1-helper.json").exists()
    monkeypatch.setattr(sync, "remove_source", remove)

    unit = _discover_chat(root)[0][0]
    assert unit.session_ids == ("chat-1",)
    manifest = _archive(root, unit)

    assert manifest["session_ids"] == ["chat-1", "chat-1-helper", "chat-1-node"]
    _manifest, contents = read_package(find_archive(root.archive_dir, "chat.chat-1"))
    assert sorted(contents.values()) == sorted(originals.values())
    assert not any(path.exists() for path in originals)


def _controller(root, monkeypatch, **settings):
    manager = SessionManager()
    manager.load_sessions(hot_runtime_scope="interactive")
    activated: list[str] = []

    async def activate(session_id: str) -> bool:
        activated.append(session_id)
        return True

    monkeypatch.setattr(manager, "activate_main_session", activate)
    monkeypatch.setattr(service_module, "ensure_accepting_user_turns", lambda: None)
    store = StorageSettingsStore()
    store.save(StorageSettings(**settings))
    service = StorageRetentionService(settings_store=store, session_manager=manager, data_dir=root.data_dir)
    return service, manager, activated


def test_storage_archives_idle_chats_and_protects_unsaved_viewed_and_task_chats(root, monkeypatch):
    _conversation(root, with_task=False)
    task_files = _conversation(root, "chat-with-task")
    _chat(root, "chat-busy", updated_at=ANCIENT)
    _chat(root, "chat-viewed", updated_at=ANCIENT)
    service, manager, activated = _controller(root, monkeypatch, chat_auto_archive=True)
    # Every conversation is loaded while Core runs; that alone does not keep it.
    assert {"chat-1", "chat-busy", "chat-viewed", "chat-with-task"} <= set(manager.sessions)
    manager.sessions["chat-busy"]._save_dirty = True

    def listed() -> set[str]:
        return {summary["session_id"] for summary in manager.get_session_summaries()}

    everything = listed()
    app = FastAPI()
    app.state.session_manager = manager

    @app.websocket("/chat")
    async def chat_ws(ws: WebSocket):
        await handle_chat_ws(ws, app.state)

    @app.post("/retention")
    async def run_retention():
        return await service.run_once(trigger="schedule")

    with TestClient(app) as client:
        with client.websocket_connect("/chat?session_id=chat-viewed") as ws:
            assert ws.receive_json()["session_id"] == "chat-viewed"
            result = client.post("/retention").json()

    assert (result["archived"], result["errors"]) == (1, 0)
    assert result["skipped"] == {"session_viewed": 1, "session_busy": 1, "task_reference": 1}
    assert all(path.read_bytes() == raw for path, raw in task_files.items())
    assert listed() == {session_id for session_id in everything if not session_id.startswith("chat-1")}
    assert "chat-1" not in manager.sessions and manager.get_session("chat-1") is None
    assert manager.get_session("chat-busy") is manager.sessions["chat-busy"]
    assert activated == []

    asyncio.run(service.restore("chat.chat-1"))

    assert listed() == everything
    assert activated == ["chat-1"]
    assert asyncio.run(service.run_once(trigger="schedule"))["archived"] == 1
    assert "chat-viewed" not in listed()


def test_a_conversation_that_cannot_be_unloaded_stays_and_is_made_ready_again(root, monkeypatch):
    originals = _conversation(root, with_task=False)
    _chat(root, "chat-recent", updated_at=datetime.now(timezone.utc).isoformat())
    service, manager, activated = _controller(root, monkeypatch, chat_auto_delete=True, chat_delete_days=7)
    held: list[bool] = []

    async def refuse(session_ids) -> bool:
        held.append(manager.get_session("chat-1") is None)
        return False

    monkeypatch.setattr(manager, "unload_idle_sessions", refuse)

    result = asyncio.run(service.run_once(trigger="schedule"))

    assert (result["deleted"], result["skipped"]) == (0, {"retained": 1, "session_busy": 1})
    assert all(path.exists() for path in originals)
    # Lookups answered "not found" during the attempt and work again afterwards.
    assert held == [True] and manager.get_session("chat-1") is not None
    assert activated == ["chat-1"]


def test_stopping_ends_the_pass_even_when_unloading_swallows_the_cancellation(root, monkeypatch):
    originals = [_conversation(root, f"chat-{index}", with_task=False) for index in range(3)]
    service, manager, _activated = _controller(root, monkeypatch, chat_auto_archive=True)
    monkeypatch.setattr(service_module, "FIRST_RUN_DELAY_SECONDS", 0)
    unload = manager.unload_idle_sessions

    async def scenario():
        unloading = asyncio.Event()

        async def swallow_cancellation(session_ids) -> bool:
            # Stopping a session's consumer absorbs a cancellation that arrives while it waits.
            if not unloading.is_set():
                unloading.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    pass
            return await unload(session_ids)

        monkeypatch.setattr(manager, "unload_idle_sessions", swallow_cancellation)
        await service.start()
        await asyncio.wait_for(unloading.wait(), 5)
        await asyncio.wait_for(service.stop(), 5)

    asyncio.run(scenario())

    # The conversation under way is finished; the others were not touched.
    assert [any(path.exists() for path in files) for files in originals] == [False, True, True]
    assert service._read_last_run()["status"] == "interrupted"


def test_delete_alone_removes_expired_conversations_for_good(root, monkeypatch):
    expired = _conversation(root, stamp=ANCIENT, with_task=False)
    kept = _conversation(root, "chat-kept", stamp=OLD)
    workflow_task = {path: path.read_bytes() for path in (
        _session(root, "wf-node", task_id="task-wf", updated_at=ANCIENT),
        _task(root, "task-wf", stamp=ANCIENT, nodes=("wf-node",)))}
    service, _manager, _activated = _controller(root, monkeypatch, chat_auto_delete=True, chat_delete_days=30)

    result = asyncio.run(service.run_once(trigger="manual"))

    assert (result["archived"], result["deleted"], result["errors"]) == (0, 1, 0)
    assert not any(path.exists() for path in expired)
    assert all(path.exists() for path in kept)
    # The Workflow switches are off, so a plain Workflow Task is untouched.
    assert all(path.exists() for path in workflow_task)
    assert list_archives(root.archive_dir) == []


def test_a_conversation_put_back_on_disk_is_ready_for_a_turn_without_a_restart(root, monkeypatch):
    _chat(root, "chat-1")
    _chat(root, "chat-1-helper", session_type="sub", parent_id="chat-1")
    manager = SessionManager()
    manager.load_sessions(hot_runtime_scope="catalog")
    models = SimpleNamespace(get_native_models=lambda: ["model-a"], get_default_model=lambda: "model-a")
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: models)
    monkeypatch.setattr("src.core.llm_client.create_startup_llm", lambda **options: object())
    monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda agent_type: SimpleNamespace(
        model=None, model_params={}, prompt_template="main"))
    monkeypatch.setattr(AgentSession, "setup_graph",
                        lambda self, llm, tools: setattr(self, "compiled_graph", object()))
    monkeypatch.setattr(AgentSession, "start_consumer", lambda self: None)
    manager.set_builders(
        SimpleNamespace(build=lambda *_args, **_kwargs: "latest global prompt"),
        SimpleNamespace(build=lambda *_args, **_kwargs: []),
    )
    assert manager.get_session("chat-1").compiled_graph is None

    assert asyncio.run(manager.activate_main_session("chat-1")) is True

    session = manager.sessions["chat-1"]
    assert session.compiled_graph is not None and session.status == "running" and session.model_id == "model-a"
    assert session.system_prompt == "latest global prompt"
    assert "chat-1" not in manager._cold_session_lru
    assert asyncio.run(manager.activate_main_session("chat-1-helper")) is False
    assert asyncio.run(manager.activate_main_session("missing")) is False
