"""Inactive Workflow Tasks are archived, restored and deleted as whole units."""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.agent.session as session_module
import src.agent.session_lifecycle as lifecycle_module
import src.session_index.sync as sync
import src.storage_retention.service as service_module
from src.agent.session_catalog import SessionCatalog, SessionMetadata
from src.agent.turn_activity import RuntimeDraining
from src.session_index import IndexIncomplete
from src.storage_retention.archive import (
    UnitChanged, archive_unit, delete_archived_unit, find_archive, list_archives, read_package, restore_unit,
)
from src.storage_retention.service import StorageRetentionService
from src.storage_retention.settings import StorageSettings, StorageSettingsStore, parse_storage_settings
from src.storage_retention.units import discover_workflow_units
from tests.test_session_catalog_hydration import indexed_sessions  # noqa: F401
from tests.test_session_index_store import database  # noqa: F401  (parametrized backend fixture)
from tests.test_session_residency import _write_session

NOW = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)
CUTOFF = NOW - timedelta(days=7)
OLD = "2026-10-20T00:00:00+00:00"
ANCIENT = "2026-09-01T00:00:00+00:00"
FRESH = "2026-11-09T00:00:00+00:00"


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW if tz is not None else NOW.replace(tzinfo=None)


@pytest.fixture(autouse=True)
def _service_clock_at_now(monkeypatch):
    """The fixtures above are dated relative to NOW; keep the service's clock there too."""
    monkeypatch.setattr(service_module, "datetime", _FrozenDatetime)


def _age(path: Path, stamp: str = OLD) -> Path:
    """Give a file the modification time its content claims; garbage counts as old."""
    try:
        seconds = datetime.fromisoformat(stamp).timestamp()
    except ValueError:
        seconds = datetime.fromisoformat(OLD).timestamp()
    os.utime(path, (seconds, seconds))
    return path


def _session(root, session_id: str, *, task_id: str | None = "task-1", updated_at: str = OLD,
             status: str = "completed", session_type: str = "sub", **extra) -> Path:
    _write_session(root.sessions_dir, session_id, session_type=session_type, status=status,
                   workflow_id="wf-novel", task_id=task_id, runtime_scope="workflow", updated_at=updated_at)
    path = root.sessions_dir / f"{session_id}.json"
    if extra:
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(extra)
        path.write_text(json.dumps(data), encoding="utf-8")
    _age(path, updated_at)
    return path


def _task(root, task_id: str = "task-1", *, status: str = "completed", stamp: str | None = OLD,
          main: str | None = None, nodes: tuple[str, ...] = (), name: str = "第12章正文生成") -> Path:
    directory = root.workflows_dir / "wf-novel" / "tasks"
    directory.mkdir(parents=True, exist_ok=True)
    data = {"workflow_id": "wf-novel", "task_id": task_id, "name": name, "status": status,
            "main_session_id": main,
            "node_states": {f"node-{index}": {"session_id": session_id} for index, session_id in enumerate(nodes)}}
    if stamp is not None:
        data.update(updated_at=stamp, completed_at=stamp)
    path = directory / f"{task_id}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    _age(path, stamp or OLD)
    return path


def _whole_task(root, task_id: str = "task-1", *, stamp: str = OLD) -> dict[Path, bytes]:
    """A terminal Task with a Workflow Main, two node sessions and a sidecar."""
    main, first, second = f"{task_id}-main", f"{task_id}-a", f"{task_id}-b"
    paths = [
        _session(root, main, task_id=task_id, session_type="main", updated_at=stamp),
        _session(root, first, task_id=task_id, updated_at=stamp,
                 session_checkpoint={"thread_id": f"{first}:main"}),
        _session(root, second, task_id=task_id, updated_at=stamp),
        _task(root, task_id, stamp=stamp, main=main, nodes=(first, second)),
    ]
    sidecar = root.workflows_dir / "wf-novel" / "tasks" / f"{task_id}.meter.json"
    sidecar.write_text('{"owner": "u1"}', encoding="utf-8")
    return {path: path.read_bytes() for path in [*paths, sidecar]}


def _discover(root, *, cutoff: datetime = CUTOFF, cron_ids=frozenset()):
    catalog = SessionCatalog()
    catalog.scan(root.sessions_dir)
    return discover_workflow_units(catalog.values(), workflows_dir=root.workflows_dir,
                                   sessions_dir=root.sessions_dir, cutoff=cutoff, cron_ids=cron_ids)


def _archive(root, unit, **overrides):
    options = dict(data_dir=root.data_dir, archive_dir=root.archive_dir, cutoff=CUTOFF, now=NOW)
    options.update(overrides)
    return archive_unit(unit, **options)


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A data root without an index: discovery scans the sessions directory."""
    data_dir = tmp_path / "data"
    sessions_dir = data_dir / "sessions"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setattr(sync, "index_enabled", lambda: False)
    monkeypatch.setattr(session_module, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(lifecycle_module, "SESSIONS_DIR", sessions_dir)
    return SimpleNamespace(data_dir=data_dir, sessions_dir=sessions_dir, workflows_dir=data_dir / "workflows",
                           archive_dir=data_dir / "archive")


def test_inactive_task_is_packed_whole_and_restores_byte_identical(root):
    originals = _whole_task(root)
    kept = _whole_task(root, "task-fresh", stamp=FRESH)

    units, skipped = _discover(root)

    assert [unit.unit_id for unit in units] == ["wf.wf-novel.task-1"]
    assert skipped == {"retained": 1}
    manifest = _archive(root, units[0])
    assert manifest["session_count"] == 3
    assert manifest["checkpoint_threads"] == ["task-1-a:main"]
    assert manifest["sub_session_ids"] == ["task-1-a", "task-1-b"]
    assert not any(path.exists() for path in originals)
    assert all(path.read_bytes() == raw for path, raw in kept.items())
    listed = list_archives(root.archive_dir)
    assert [(meta["unit_id"], meta["title"], meta["session_count"]) for meta in listed] == [
        ("wf.wf-novel.task-1", "第12章正文生成", 3)]
    assert listed[0]["archive_bytes"] > 0

    restore_unit("wf.wf-novel.task-1", data_dir=root.data_dir, archive_dir=root.archive_dir)

    assert all(path.read_bytes() == raw for path, raw in originals.items())
    assert list_archives(root.archive_dir) == []
    # The restored files are new on disk, so the unit is not picked up again.
    assert _discover(root)[0] == []
    with pytest.raises(LookupError):
        restore_unit("wf.wf-novel.task-1", data_dir=root.data_dir, archive_dir=root.archive_dir)


# Active task, recent task/session, unknown task/session timestamps,
# unreadable task, Cron reference and attached chat can each prevent deletion.
@pytest.mark.parametrize("case, reason", [
    ("task_running", "task_active"),
    ("task_recent", "retained"),
    ("session_recent", "retained"),
    ("task_without_time", "timestamp_unknown"),
    ("session_without_time", "timestamp_unknown"),
    ("task_garbage", "task_unreadable"),
    ("cron_receipt", "cron_reference"),
    ("chat_attached", "chat_attached"),
])
def test_units_that_are_not_inactive_stay_in_place(root, case, reason):
    cron_ids = frozenset()
    if case == "task_running":
        _session(root, "kept")
        _task(root, status="retry_waiting", nodes=("kept",))
    elif case == "task_recent":
        _session(root, "kept")
        # An old file whose content says it finished yesterday still counts as recent.
        _age(_task(root, stamp=FRESH, nodes=("kept",)))
    elif case == "session_recent":
        _session(root, "kept", updated_at=FRESH)
        _task(root, nodes=("kept",))
    elif case == "task_without_time":
        _session(root, "kept")
        _task(root, stamp=None, nodes=("kept",))
    elif case == "session_without_time":
        _session(root, "kept", updated_at="not-a-time")
        _task(root, nodes=("kept",))
    elif case == "task_garbage":
        _session(root, "kept")
        task_path = _task(root)
        task_path.write_text("{not json", encoding="utf-8")
        _age(task_path)
    elif case == "cron_receipt":
        _session(root, "kept")
        _task(root, nodes=("kept",))
        cron_ids = frozenset({"kept"})
    elif case == "chat_attached":
        _write_session(root.sessions_dir, "chat-main", session_type="main", status="running", updated_at=OLD)
        _session(root, "kept")
        _task(root, main="chat-main", nodes=("kept",))

    units, skipped = _discover(root, cron_ids=cron_ids)

    assert units == []
    assert skipped == {reason: 1}


def _metadata(session_id: str, **overrides) -> SessionMetadata:
    values = dict(session_id=session_id, session_type="sub", parent_id=None, status="completed", task="",
                  message_count=1, created_at=OLD, updated_at=OLD, last_message="", agent_type="writer",
                  runtime_scope="workflow", persisted_status="completed", workflow_id="wf-novel", task_id="task-1")
    values.update(overrides)
    return SessionMetadata(**values)


def test_checkpoint_lineage_keeps_a_unit_only_when_it_leaves_the_unit(root):
    _task(root, nodes=("source", "fork"))
    _task(root, "task-2", nodes=("other",))
    origin = {"root_session_id": "source", "source_session_id": "source", "origin_kind": "workflow"}
    inside = [_metadata("source"), _metadata("fork", checkpoint_origin=origin), _metadata("other", task_id="task-2")]
    crossing = [_metadata("source"), _metadata("fork"), _metadata("other", task_id="task-2", checkpoint_origin=origin)]

    def discover(entries):
        units, skipped = discover_workflow_units(entries, workflows_dir=root.workflows_dir,
                                                 sessions_dir=root.sessions_dir, cutoff=CUTOFF)
        return [unit.task_id for unit in units], dict(skipped)

    assert discover(inside) == (["task-1", "task-2"], {})
    assert discover(crossing) == ([], {"checkpoint_lineage": 2})


def test_sessions_whose_task_file_is_gone_form_a_unit(root):
    first = _session(root, "orphan-a", task_id="task-gone")
    second = _session(root, "orphan-b", task_id="task-gone")
    _session(root, "stuck", task_id="task-stuck", status="waiting")

    units, skipped = _discover(root)

    assert [(unit.unit_id, unit.task_path, unit.session_ids) for unit in units] == [
        ("wf.wf-novel.task-gone", None, ("orphan-a", "orphan-b"))]
    assert skipped == {"not_terminal": 1}
    _archive(root, units[0])
    assert not first.exists() and not second.exists()
    assert (root.sessions_dir / "stuck.json").exists()
    manifest, contents = read_package(find_archive(root.archive_dir, "wf.wf-novel.task-gone"))
    assert sorted(contents) == ["sessions/orphan-a.json", "sessions/orphan-b.json"]
    assert manifest["task_status"] is None


@pytest.mark.parametrize("change", ["task_resumed", "session_touched", "member_added"])
def test_unit_that_changed_after_discovery_is_left_untouched(root, change):
    originals = _whole_task(root)
    unit = _discover(root)[0][0]
    task_path = root.workflows_dir / "wf-novel" / "tasks" / "task-1.json"
    if change == "task_resumed":
        task = json.loads(task_path.read_text(encoding="utf-8"))
        task["status"] = "resume_pending"
        task_path.write_text(json.dumps(task), encoding="utf-8")
        _age(task_path)
    elif change == "session_touched":
        _session(root, "task-1-b", updated_at=FRESH)
    else:
        task = json.loads(task_path.read_text(encoding="utf-8"))
        task["node_states"]["node-9"] = {"session_id": "late"}
        task_path.write_text(json.dumps(task), encoding="utf-8")
        _age(task_path)
        _session(root, "late")

    with pytest.raises(UnitChanged) as raised:
        _archive(root, unit)

    assert raised.value.reason == {"task_resumed": "task_active", "session_touched": "retained",
                                   "member_added": "members_changed"}[change]
    assert all(path.exists() for path in originals)
    assert list_archives(root.archive_dir) == []


def test_interrupted_archive_keeps_the_members_it_already_removed(root, monkeypatch):
    originals = _whole_task(root)
    unit = _discover(root)[0][0]
    real_remove = sync.remove_source
    calls = []

    def fail_on_second(kind, path, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk went away")
        return real_remove(kind, path, **kwargs)

    monkeypatch.setattr(sync, "remove_source", fail_on_second)
    with pytest.raises(OSError):
        _archive(root, unit)
    monkeypatch.setattr(sync, "remove_source", real_remove)
    assert sum(not path.exists() for path in originals) == 1

    _archive(root, _discover(root)[0][0])

    assert not any(path.exists() for path in originals)
    restore_unit(unit.unit_id, data_dir=root.data_dir, archive_dir=root.archive_dir)
    assert all(path.read_bytes() == raw for path, raw in originals.items())


def test_restore_refuses_to_overwrite_and_delete_is_final(root):
    originals = _whole_task(root)
    unit = _discover(root)[0][0]
    _archive(root, unit)
    _session(root, "task-1-a")

    with pytest.raises(FileExistsError):
        restore_unit(unit.unit_id, data_dir=root.data_dir, archive_dir=root.archive_dir)
    assert sum(path.exists() for path in originals) == 1

    manifest = delete_archived_unit(unit.unit_id, archive_dir=root.archive_dir)
    assert manifest["checkpoint_threads"] == ["task-1-a:main"]
    assert list_archives(root.archive_dir) == []
    assert not (root.archive_dir / "2026-11").exists()
    with pytest.raises(LookupError):
        delete_archived_unit(unit.unit_id, archive_dir=root.archive_dir)


def _holders(store, session_id: str) -> list[str]:
    """Task owners holding a session; an unbuilt Task projection has no rows to report."""
    try:
        return [reference["ref_owner_id"] for reference in store.get_references(session_id)]
    except IndexIncomplete:
        return []


def test_archive_and_restore_keep_the_index_in_step(indexed_sessions):  # noqa: F811
    store = indexed_sessions.store
    root = SimpleNamespace(data_dir=indexed_sessions.data_dir, sessions_dir=indexed_sessions.sessions_dir,
                           workflows_dir=indexed_sessions.data_dir / "workflows",
                           archive_dir=indexed_sessions.data_dir / "archive")
    _whole_task(root)
    task_path = root.workflows_dir / "wf-novel" / "tasks" / "task-1.json"
    indexed_sessions.index_all()
    sync.sync_source("task", task_path, store=store, data_dir=root.data_dir)
    assert store.get_session("task-1-a") is not None
    assert _holders(store, "task-1-a") == ["wf-novel/task-1"]

    catalog = SessionCatalog()
    assert catalog.hydrate_from_index(store)["scanned"] == 3
    units, _skipped = discover_workflow_units(catalog.values(), workflows_dir=root.workflows_dir,
                                              sessions_dir=root.sessions_dir, cutoff=CUTOFF)
    _archive(root, units[0])

    assert store.get_session("task-1-a") is None
    assert _holders(store, "task-1-a") == []
    assert store.projection_status("session")["complete"] is True

    restore_unit(units[0].unit_id, data_dir=root.data_dir, archive_dir=root.archive_dir)

    assert store.get_session("task-1-a") is not None
    assert _holders(store, "task-1-a") == ["wf-novel/task-1"]


def _service(root, monkeypatch, **settings):
    store = StorageSettingsStore()
    store.save(StorageSettings(**settings))
    forgotten: list[str] = []
    manager = SimpleNamespace(sessions={}, _workspace_manager=None, storage_blocker=lambda _ids: None,
                              forget_removed_sessions=forgotten.extend,
                              adopt_restored_sessions=lambda session_ids: None,
                              hold_for_storage=lambda session_ids: None,
                              release_storage_hold=lambda session_ids: None)
    monkeypatch.setattr(service_module, "ensure_accepting_user_turns", lambda: None)
    service = StorageRetentionService(settings_store=store, session_manager=manager, data_dir=root.data_dir)
    return service, manager, forgotten


def test_nothing_runs_while_every_switch_is_off(root, monkeypatch):
    originals = _whole_task(root, stamp=ANCIENT)
    service, _manager, _forgotten = _service(root, monkeypatch)
    monkeypatch.setattr(service, "_snapshot", lambda: pytest.fail("a disabled service must not read sessions"))

    result = asyncio.run(service.run_once(trigger="schedule"))

    assert result["status"] == "disabled"
    assert all(path.exists() for path in originals)
    assert not root.archive_dir.exists()


def test_a_pass_deletes_past_the_delete_window_and_archives_past_the_archive_window(root, monkeypatch):
    recent = _whole_task(root, "task-recent", stamp=FRESH)
    due = _whole_task(root, "task-due", stamp=OLD)
    expired = _whole_task(root, "task-expired", stamp=ANCIENT)
    service, _manager, forgotten = _service(root, monkeypatch, workflow_auto_archive=True,
                                            workflow_archive_days=7, workflow_auto_delete=True,
                                            workflow_delete_days=30)

    result = asyncio.run(service.run_once(trigger="manual"))

    assert (result["status"], result["archived"], result["deleted"], result["errors"]) == ("ok", 1, 1, 0)
    assert all(path.exists() for path in recent)
    assert not any(path.exists() for path in [*due, *expired])
    page = asyncio.run(service.archives_page(offset=0, limit=50))
    assert [meta["unit_id"] for meta in page["items"]] == ["wf.wf-novel.task-due"]
    assert page["total"] == 1 and page["last_run"]["archived"] == 1
    assert sorted(forgotten) == sorted(f"{task}-{part}" for task in ("task-due", "task-expired")
                                       for part in ("main", "a", "b"))


def test_delete_alone_removes_live_units_and_expired_archives(root, monkeypatch):
    _whole_task(root, "task-packed", stamp=ANCIENT)
    packed = _discover(root)[0][0]
    _archive(root, packed)
    live = _whole_task(root, "task-live", stamp=ANCIENT)
    kept = _whole_task(root, "task-kept", stamp=OLD)
    images = [root.data_dir / "tool-images" / name for name in ("task-live-a", "task-kept-a")]
    for directory in images:
        directory.mkdir(parents=True)
    service, _manager, _forgotten = _service(root, monkeypatch, workflow_auto_delete=True, workflow_delete_days=30)

    result = asyncio.run(service.run_once(trigger="schedule"))

    assert (result["archived"], result["deleted"]) == (0, 2)
    assert not any(path.exists() for path in live)
    assert all(path.exists() for path in kept)
    assert [directory.exists() for directory in images] == [False, True]
    assert list_archives(root.archive_dir) == []


def test_a_loaded_session_or_a_draining_runtime_stops_the_pass(root, monkeypatch):
    originals = _whole_task(root, stamp=ANCIENT)
    service, manager, _forgotten = _service(root, monkeypatch, workflow_auto_archive=True)
    manager.sessions["task-1-b"] = object()

    result = asyncio.run(service.run_once(trigger="schedule"))

    assert (result["archived"], result["skipped"]) == (0, {"session_loaded": 1})
    assert all(path.exists() for path in originals)

    manager.sessions.clear()

    def draining():
        raise RuntimeDraining(5)

    monkeypatch.setattr(service_module, "ensure_accepting_user_turns", draining)
    assert asyncio.run(service.run_once(trigger="schedule"))["status"] == "draining"
    assert all(path.exists() for path in originals)


def _after_each_unit(service, monkeypatch, react) -> None:
    """Call ``react`` whenever a live unit or an archive has been handled."""
    for name in ("_remove_live_unit", "_delete_archive"):
        original = getattr(service, name)

        async def handle(*args, _original=original, **kwargs):
            outcome = await _original(*args, **kwargs)
            react()
            return outcome

        monkeypatch.setattr(service, name, handle)


@pytest.mark.parametrize("cause", ["draining", "stopping"])
@pytest.mark.parametrize("action", ["archive", "delete", "delete_archived"])
def test_a_pass_under_way_ends_between_units_when_the_runtime_drains_or_stops(root, monkeypatch, action, cause):
    tasks = [_whole_task(root, f"task-{index}", stamp=ANCIENT) for index in range(3)]
    if action == "delete_archived":
        for unit in _discover(root)[0]:
            _archive(root, unit)
    settings = {"workflow_auto_archive": True} if action == "archive" else {"workflow_auto_delete": True}
    service, _manager, _forgotten = _service(root, monkeypatch, **settings)
    draining = asyncio.Event()
    signal = service._stop_event if cause == "stopping" else draining

    def accepting():
        if draining.is_set():
            raise RuntimeDraining(5)

    monkeypatch.setattr(service_module, "ensure_accepting_user_turns", accepting)
    with monkeypatch.context() as first_pass:
        _after_each_unit(service, first_pass, signal.set)
        result = asyncio.run(service.run_once(trigger="schedule"))

    assert (result["status"], result["errors"]) == ("interrupted", 0)
    assert result["archived"] + result["deleted"] == 1
    if action == "delete_archived":
        assert len(list_archives(root.archive_dir)) == 2
    else:
        assert [all(path.exists() for path in task) for task in tasks] == [False, True, True]
        assert not any(path.exists() for path in tasks[0])
    assert service._read_last_run()["status"] == "interrupted"

    # The units left behind are taken up once the runtime accepts work again.
    signal.clear()
    result = asyncio.run(service.run_once(trigger="schedule"))
    assert (result["status"], result["archived"] + result["deleted"]) == ("ok", 2)


def test_one_pass_handles_up_to_two_thousand_units_and_reads_the_sessions_once(root, monkeypatch):
    service, _manager, _forgotten = _service(root, monkeypatch, workflow_auto_archive=True)
    units = [SimpleNamespace(unit_id=f"wf.wf-novel.task-{index}") for index in range(2001)]
    snapshots: list[bool] = []
    handled: list[str] = []

    async def discover(*_args, **_kwargs):
        return units, Counter()

    async def handle(unit, *_args, **_kwargs):
        handled.append(unit.unit_id)
        return {"unit_id": unit.unit_id}

    monkeypatch.setattr(service, "_snapshot", lambda chat: snapshots.append(chat) or ([], frozenset(), []))
    monkeypatch.setattr(service, "_discover", discover)
    monkeypatch.setattr(service, "_remove_live_unit", handle)

    result = asyncio.run(service.run_once(trigger="schedule"))

    assert (result["status"], result["archived"]) == ("ok", 2000)
    assert handled == [unit.unit_id for unit in units[:2000]]
    assert snapshots == [False]


def test_settings_reject_unsafe_values_and_an_unreadable_file_stays_off(tmp_path):
    with pytest.raises(ValueError, match="删除天数必须大于归档天数"):
        parse_storage_settings({"workflow_auto_archive": True, "workflow_archive_days": 7,
                                "workflow_auto_delete": True, "workflow_delete_days": 7})
    with pytest.raises(ValueError):
        parse_storage_settings({"workflow_archive_days": 0})
    with pytest.raises(ValueError):
        parse_storage_settings({"logs_auto_delete": True})
    with pytest.raises(ValueError, match="删除天数必须大于归档天数"):
        parse_storage_settings({"chat_auto_archive": True, "chat_auto_delete": True, "chat_delete_days": 7})
    # The two groups are independent: a short Workflow window does not constrain chat.
    assert parse_storage_settings({"workflow_auto_archive": True, "workflow_archive_days": 40,
                                   "chat_auto_delete": True, "chat_delete_days": 3}).enabled is True
    assert parse_storage_settings({"workflow_auto_delete": True, "workflow_delete_days": 3}).workflow_delete_days == 3

    path = tmp_path / "storage_settings.json"
    store = StorageSettingsStore(path)
    store.save(StorageSettings(workflow_auto_archive=True, workflow_archive_days=3))
    assert StorageSettingsStore(path).load().workflow_archive_days == 3
    path.write_text("{broken", encoding="utf-8")
    broken = StorageSettingsStore(path)
    assert broken.load() == StorageSettings() and broken.read_error is True


def test_storage_api_validates_settings_and_reports_archive_outcomes(root, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.extension_host.plugin_routes import require_plugin_write_access
    from src.storage_retention.routes import router

    _whole_task(root)
    service, _manager, _forgotten = _service(root, monkeypatch)
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_plugin_write_access] = lambda: None
    client = TestClient(app)

    assert client.get("/api/storage/settings").status_code == 503
    app.state.storage_retention = service
    assert client.get("/api/storage/settings").json()["settings"]["workflow_auto_archive"] is False
    rejected = client.put("/api/storage/settings", json={"settings": {
        "workflow_auto_archive": True, "workflow_auto_delete": True, "workflow_delete_days": 5}})
    assert rejected.status_code == 422
    assert service.settings() == StorageSettings()
    saved = client.put("/api/storage/settings", json={"settings": {"workflow_auto_archive": True}})
    assert saved.json()["settings"]["workflow_auto_archive"] is True

    assert client.post("/api/storage/run").json()["archived"] == 1
    listing = client.get("/api/storage/archives").json()
    assert [item["unit_id"] for item in listing["items"]] == ["wf.wf-novel.task-1"]
    assert listing["total_bytes"] > 0 and listing["next_offset"] is None

    assert client.post("/api/storage/archives/wf.wf-novel.missing/restore").status_code == 404
    blocker = _session(root, "task-1-a")
    assert client.post("/api/storage/archives/wf.wf-novel.task-1/restore").status_code == 409
    blocker.unlink()
    assert client.post("/api/storage/archives/wf.wf-novel.task-1/restore").json()["session_count"] == 3
    assert client.get("/api/storage/archives").json()["total"] == 0
    assert client.delete("/api/storage/archives/wf.wf-novel.task-1").status_code == 404


def test_a_running_controller_stops_listing_archived_sessions_until_they_are_restored(root, monkeypatch):
    from src.agent.session_manager import SessionManager

    _whole_task(root)
    _whole_task(root, "task-fresh", stamp=FRESH)
    manager = SessionManager()
    manager.load_sessions(hot_runtime_scope="catalog")
    monkeypatch.setattr(service_module, "ensure_accepting_user_turns", lambda: None)
    store = StorageSettingsStore()
    store.save(StorageSettings(workflow_auto_archive=True))
    service = StorageRetentionService(settings_store=store, session_manager=manager, data_dir=root.data_dir)

    def listed() -> set[str]:
        return {summary["session_id"] for summary in manager.get_session_summaries()}

    everything = listed()
    assert {"task-1-main", "task-fresh-main"} <= everything

    assert asyncio.run(service.run_once(trigger="schedule"))["archived"] == 1
    assert listed() == {session_id for session_id in everything if session_id.startswith("task-fresh")}
    assert manager.get_session("task-1-a") is None

    asyncio.run(service.restore("wf.wf-novel.task-1"))
    assert listed() == everything
