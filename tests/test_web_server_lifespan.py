from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from src import web_server
from src.workflow.executor_pool import ExecutorLeaseGroup


class _LeaseAcquired(RuntimeError):
    pass


class _InlineLeases:
    def __init__(self) -> None:
        self.released = False

    def acquire(self, timeout_seconds: float) -> None:
        assert timeout_seconds == 60.0
        raise _LeaseAcquired

    def release(self) -> None:
        self.released = True


class _ExtensionManager:
    async def stop(self) -> None:
        pass


def test_inline_lifespan_acquires_executor_leases(monkeypatch: pytest.MonkeyPatch) -> None:
    leases = _InlineLeases()
    app = SimpleNamespace(
        state=SimpleNamespace(extension_manager=_ExtensionManager()),
    )

    monkeypatch.setattr(web_server, "setup_logging", lambda: None)
    monkeypatch.setattr(web_server, "ensure_dirs", lambda: None)
    monkeypatch.setattr(web_server, "WORKFLOW_EXECUTOR_MODE", "inline")
    monkeypatch.setattr(
        ExecutorLeaseGroup,
        "for_inline",
        classmethod(lambda cls, data_dir, configured_count: leases),
    )

    async def enter_lifespan() -> None:
        with pytest.raises(_LeaseAcquired):
            async with web_server.lifespan(app):
                pass

    asyncio.run(enter_lifespan())
    assert leases.released


# --- Merged from test_task_query_snapshots.py ---
import json

import pytest

from src.workflow.runtime_models import WorkflowTask
from src.workflow.task_queries import TaskQueryMixin


class Queries(TaskQueryMixin):
    def __init__(self, root):
        self.root = root

    def _resolve_wf_dir(self, workflow_id):
        return self.root / workflow_id


@pytest.mark.parametrize("all_workflows", [False, True])
def test_task_lists_ignore_sidecars_and_mismatched_snapshots(tmp_path, monkeypatch, all_workflows):
    monkeypatch.setattr("src.workflow.task_queries.WORKFLOWS_DIR", tmp_path)
    folder = tmp_path / "memory-extract" / "tasks"
    folder.mkdir(parents=True)
    running = WorkflowTask(task_id="real-running", workflow_id="memory-extract", status="running")
    completed = WorkflowTask(task_id="real-done", workflow_id="memory-extract", status="completed")
    for task in (running, completed):
        (folder / f"{task.task_id}.json").write_text(json.dumps(task.to_dict()))
    for name, data in {
        "real-done.meter.json": {"model": "provider:model", "cost_rmb": None},
        "real-done.memory-grant.json": {"task_id": "real-done", "workflow_id": "memory-extract"},
        "unrelated.json": {},
        "wrong-workflow.json": {"task_id": "wrong-workflow", "workflow_id": "other"},
        "wrong-name.json": {"task_id": "different", "workflow_id": "memory-extract"},
    }.items():
        (folder / name).write_text(json.dumps(data))
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    queries = Queries(tmp_path)
    list_tasks = queries.list_all_tasks if all_workflows else lambda **kw: queries.list_tasks("memory-extract", **kw)
    first = list_tasks(status="running")
    second = list_tasks(status="running")
    assert [t["task_id"] for t in first["tasks"]] == ["real-running"]
    assert first == second
    assert list_tasks()["total"] == 2
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_task_list_does_not_follow_snapshot_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr("src.workflow.task_queries.WORKFLOWS_DIR", tmp_path)
    folder = tmp_path / "wf" / "tasks"
    folder.mkdir(parents=True)
    outside = tmp_path / "private.json"
    outside.write_text(json.dumps(WorkflowTask(task_id="link", workflow_id="wf").to_dict()))
    (folder / "link.json").symlink_to(outside)
    assert Queries(tmp_path).list_all_tasks()["total"] == 0
