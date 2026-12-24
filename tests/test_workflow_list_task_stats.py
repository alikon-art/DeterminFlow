from __future__ import annotations

from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.web.workflow_routes import router


class _Manager:
    def __init__(self):
        self.task_queries: list[tuple[str, dict]] = []

    def list_workflows(self):
        return [{"workflow_id": "wf-a", "name": "A"}, {"workflow_id": "wf-b", "name": "B"}]

    def list_tasks(self, workflow_id, **query):
        self.task_queries.append((workflow_id, query))
        if workflow_id == "wf-a":
            return {"tasks": [{"task_id": "t2", "status": "running", "created_at": "2026-11-16T10:00:00"}], "total": 2}
        return {"tasks": [], "total": 0}


def _client(manager):
    app = FastAPI()
    app.include_router(router)
    app.state.workflow_manager = manager
    return TestClient(app)


def test_the_list_carries_task_totals_and_the_latest_task_when_asked():
    manager = _Manager()
    workflows = _client(manager).get("/api/workflows", params={"include_task_stats": "true"}).json()

    assert [(item["workflow_id"], item["task_total"]) for item in workflows] == [("wf-a", 2), ("wf-b", 0)]
    assert workflows[0]["latest_task"]["task_id"] == "t2"
    assert workflows[1]["latest_task"] is None
    assert manager.task_queries[0][1] == {"sort_by": "created_at", "sort_order": "desc", "page": 1, "page_size": 1}


def test_the_plain_list_skips_task_queries():
    manager = _Manager()
    workflows = _client(manager).get("/api/workflows").json()

    assert "task_total" not in workflows[0]
    assert manager.task_queries == []
