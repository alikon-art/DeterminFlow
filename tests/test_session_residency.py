from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.agent.session as session_module
import src.agent.session_lifecycle as session_lifecycle_module
import src.workflow.manager as workflow_manager_module
import src.workflow.task_queries as task_queries_module
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.web.event_bus import event_bus
from src.workflow.definition import WorkflowDef
from src.workflow.engine import WorkflowEngine
from src.workflow.manager import WorkflowManager
from src.workflow.runtime_models import WorkflowTask


def _write_session(
    sessions_dir: Path,
    session_id: str,
    *,
    session_type: str,
    status: str = "completed",
    parent_id: str | None = None,
    workflow_id: str | None = None,
    task_id: str | None = None,
    task_description: str = "",
    runtime_scope: str | None = None,
    content: str = "result",
    updated_at: str | None = None,
) -> None:
    data = {
        "session_id": session_id,
        "session_type": session_type,
        "parent_id": parent_id,
        "status": status,
        "task_description": task_description,
        "system_prompt": "system",
        "agent_type": "main" if session_type == "main" else "writer",
        "created_at": "2026-08-04T00:00:00+00:00",
        "updated_at": updated_at or f"2026-08-04T00:00:{len(session_id):02d}+00:00",
        "record": [
            {"id": "msg_00001", "type": "user", "content": "input"},
            {"id": "msg_00002", "type": "assistant", "content": content},
        ],
        "context": {"messages": []},
    }
    for key, value in {
        "workflow_id": workflow_id,
        "task_id": task_id,
        "runtime_scope": runtime_scope,
    }.items():
        if value is not None:
            data[key] = value
    sessions_dir.mkdir(parents=True, exist_ok=True)
    (sessions_dir / f"{session_id}.json").write_text(
        json.dumps(data, ensure_ascii=False),
        encoding="utf-8",
    )


def _write_task(
    workflows_dir: Path,
    workflow_id: str,
    task_id: str,
    *,
    status: str,
) -> None:
    task_file = workflows_dir / workflow_id / "tasks" / f"{task_id}.json"
    task_file.parent.mkdir(parents=True, exist_ok=True)
    task_file.write_text(
        json.dumps({
            "workflow_id": workflow_id,
            "task_id": task_id,
            "status": status,
        }),
        encoding="utf-8",
    )


@pytest.fixture
def isolated_sessions(tmp_path, monkeypatch):
    sessions_dir = tmp_path / "sessions"
    monkeypatch.setattr(session_lifecycle_module, "SESSIONS_DIR", sessions_dir)
    monkeypatch.setattr(session_module, "SESSIONS_DIR", sessions_dir)
    yield sessions_dir
    for file_path in sessions_dir.glob("*.json"):
        session_module._persistence_manager.unregister(file_path.stem)


def test_startup_indexes_history_without_hydrating_terminal_workflow_sessions(
    isolated_sessions,
):
    _write_session(
        isolated_sessions,
        "chat-main",
        session_type="main",
        runtime_scope="interactive",
    )
    _write_session(
        isolated_sessions,
        "wf-finished",
        session_type="main",
        workflow_id="wf-novel",
        task_id="task-old",
        task_description="Workflow: wf-novel",
    )
    _write_session(
        isolated_sessions,
        "wf-running",
        session_type="main",
        status="running",
        workflow_id="wf-novel",
        task_id="task-live",
        task_description="Workflow: wf-novel",
    )
    _write_session(
        isolated_sessions,
        "sub-finished",
        session_type="sub",
        parent_id="wf-finished",
        workflow_id="wf-novel",
        task_id="task-old",
    )
    _write_session(
        isolated_sessions,
        "sub-interrupted",
        session_type="sub",
        status="streaming",
        parent_id="wf-running",
        workflow_id="wf-novel",
        task_id="task-live",
    )

    manager = SessionManager(cold_cache_max_entries=2)
    manager.load_sessions()

    assert set(manager.sessions) == {"chat-main", "wf-running"}
    assert manager.main_session_id is None
    assert manager.get_total_session_count() == 5
    summaries = {
        item["session_id"]: item for item in manager.get_session_summaries()
    }
    assert summaries["wf-finished"]["last_message"] == "result"
    assert summaries["sub-interrupted"]["status"] == "error"
    tree = manager.get_session_tree(main_id="wf-finished")
    assert [child["session_id"] for child in tree["children"]] == ["sub-finished"]


def test_external_workflow_session_refresh_discovers_and_invalidates_cold_copy(
    isolated_sessions,
):
    manager = SessionManager(cold_cache_max_entries=2)
    manager.load_sessions(hot_runtime_scope="interactive")
    _write_session(
        isolated_sessions,
        "wf-external",
        session_type="sub",
        workflow_id="wf-novel",
        task_id="task-live",
        content="first",
    )

    assert manager.refresh_external_session("wf-external") is True
    first = manager.get_session("wf-external")
    assert first is not None
    assert first.get_last_assistant_message() == "first"

    _write_session(
        isolated_sessions,
        "wf-external",
        session_type="sub",
        workflow_id="wf-novel",
        task_id="task-live",
        content="second",
    )
    assert manager.refresh_external_session("wf-external") is True
    refreshed = manager.get_session("wf-external")
    assert refreshed is not None
    assert refreshed is not first
    assert refreshed.get_last_assistant_message() == "second"


def test_external_session_refresh_never_displaces_hot_runtime_owner(
    isolated_sessions,
):
    _write_session(
        isolated_sessions,
        "chat-main",
        session_type="main",
        runtime_scope="interactive",
        content="owned",
    )
    manager = SessionManager()
    manager.load_sessions(hot_runtime_scope="interactive")
    owned = manager.sessions["chat-main"]

    assert manager.refresh_external_session("chat-main") is False
    assert manager.sessions["chat-main"] is owned


def test_split_controller_cold_read_preserves_live_workflow_sub_status(
    isolated_sessions,
):
    _write_session(
        isolated_sessions,
        "workflow-live-sub",
        session_type="sub",
        status="streaming",
        workflow_id="wf-novel",
        task_id="task-live",
        runtime_scope="workflow",
    )
    manager = SessionManager()
    manager.load_sessions(hot_runtime_scope="interactive")

    session = manager.get_session("workflow-live-sub")

    assert session is not None
    assert session.status == "streaming"


def test_deleting_historical_main_cascades_sessions_and_workflow_tasks(
    isolated_sessions,
    tmp_path,
    monkeypatch,
):
    workflows_dir = tmp_path / "workflows"
    monkeypatch.setattr(workflow_manager_module, "WORKFLOWS_DIR", workflows_dir)
    monkeypatch.setattr(task_queries_module, "WORKFLOWS_DIR", workflows_dir)

    _write_session(
        isolated_sessions,
        "main-current",
        session_type="main",
        runtime_scope="interactive",
    )
    _write_session(
        isolated_sessions,
        "main-history",
        session_type="main",
        status="running",
        runtime_scope="interactive",
    )
    _write_session(
        isolated_sessions,
        "workflow-agent",
        session_type="sub",
        parent_id="main-history",
        workflow_id="wf-demo",
        task_id="task-demo",
    )
    _write_session(
        isolated_sessions,
        "workflow-main",
        session_type="main",
        workflow_id="wf-demo",
        task_id="task-demo",
        task_description="Workflow: wf-demo",
        runtime_scope="workflow",
    )
    _write_session(
        isolated_sessions,
        "workflow-agent-child",
        session_type="sub",
        parent_id="workflow-agent",
        workflow_id="wf-demo",
        task_id="task-demo",
    )

    session_manager = SessionManager()
    session_manager.load_sessions()
    workflow_manager = WorkflowManager(session_manager)
    session_manager.inject_dependencies(workflow_manager=workflow_manager)

    task_path = workflows_dir / "wf-demo" / "tasks" / "task-demo.json"
    task_path.parent.mkdir(parents=True, exist_ok=True)
    workflow_manager._save_task(WorkflowTask(
        workflow_id="wf-demo",
        task_id="task-demo",
        main_session_id="main-history",
        status="completed",
    ))

    result = asyncio.run(session_manager.delete_session("main-history"))

    assert result["success"] is True
    assert set(result["deleted_session_ids"]) == {
        "main-history",
        "workflow-agent",
        "workflow-agent-child",
        "workflow-main",
    }
    assert result["deleted_task_ids"] == ["task-demo"]
    assert not task_path.exists()
    assert (isolated_sessions / "main-current.json").exists()
    assert not (isolated_sessions / "main-history.json").exists()
    assert not (isolated_sessions / "workflow-agent.json").exists()
    assert not (isolated_sessions / "workflow-agent-child.json").exists()

    deleted = asyncio.run(session_manager.delete_session("main-current"))
    assert deleted["success"] is True
    assert deleted["deleted_session_ids"] == ["main-current"]
    assert not (isolated_sessions / "main-current.json").exists()


def test_historical_session_load_is_bounded_by_lru(isolated_sessions):
    for session_id in ("cold-a", "cold-b", "cold-c"):
        _write_session(
            isolated_sessions,
            session_id,
            session_type="sub",
            workflow_id="wf-novel",
            task_id=f"task-{session_id}",
        )

    manager = SessionManager(cold_cache_max_entries=2)
    manager.load_sessions()

    assert manager.get_session("cold-a") is not None
    assert manager.get_session("cold-b") is not None
    assert set(manager.sessions) == {"cold-a", "cold-b"}
    assert manager.get_session("cold-c") is not None
    assert set(manager.sessions) == {"cold-b", "cold-c"}
    assert list(manager._cold_session_lru) == ["cold-b", "cold-c"]


def test_independent_history_sid_rehydrates_as_bounded_interactive_history(
    isolated_sessions,
    tmp_path,
    monkeypatch,
):
    workflows_dir = tmp_path / "workflows"
    _write_task(
        workflows_dir,
        "wf-novel",
        "task-finished",
        status="completed",
    )
    task_path = workflows_dir / "wf-novel" / "tasks" / "task-finished.json"
    original_task = task_path.read_bytes()
    _write_session(
        isolated_sessions,
        "cold-node",
        session_type="sub",
        status="completed",
        runtime_scope="interactive",
    )
    persisted_path = isolated_sessions / "cold-node.json"
    persisted = json.loads(persisted_path.read_text(encoding="utf-8"))
    persisted.update({
        "lifecycle_profile": "historical_conversation",
        "model_id": "provider:model",
        "model_params": {"temperature": 0.1},
        "workspace_path": "/tmp/workflow-space",
    })
    persisted_path.write_text(
        json.dumps(persisted, ensure_ascii=False),
        encoding="utf-8",
    )

    manager = SessionManager(cold_cache_max_entries=2)
    manager.load_sessions()
    tool_builds: list[dict] = []
    manager._tool_assembler = SimpleNamespace(
        build=lambda agent_type, **kwargs: (
            tool_builds.append({"agent_type": agent_type, **kwargs}) or ["safe-tool"]
        )
    )
    agent_definition = SimpleNamespace(
        model="provider:fallback",
        model_params={"temperature": 0.5},
    )
    monkeypatch.setattr(
        "src.agent.definition.get_agent_definition",
        lambda _agent_type: agent_definition,
    )

    def fake_create_llm(**kwargs):
        assert kwargs == {
            "model_override": "provider:model",
            "streaming": True,
            "model_params": {"temperature": 0.1},
        }
        return "restored-llm"

    monkeypatch.setattr("src.core.llm_client.create_llm", fake_create_llm)

    def fake_setup_graph(session, *, llm, tools):
        assert llm == "restored-llm"
        session.tools = tools
        session.compiled_graph = object()

    monkeypatch.setattr(AgentSession, "setup_graph", fake_setup_graph)
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _session: None)

    async def fake_stop_consumer(_session):
        return None

    monkeypatch.setattr(AgentSession, "stop_consumer", fake_stop_consumer)

    async def scenario():
        async with manager.session_runtime("cold-node") as session:
            assert session is not None
            assert session.system_prompt == "system"
            assert session.runtime_scope == "interactive"
            assert session.lifecycle_profile == "historical_conversation"
            assert session.compiled_graph is not None
            assert session.tools == ["safe-tool"]
            await session.add_message("assistant", "continued")

    asyncio.run(scenario())

    assert "cold-node" not in manager.sessions
    assert tool_builds == [{
        "agent_type": "writer",
        "session_type": "sub",
        "interactive_sub": True,
        "is_workflow_node": False,
        "agent_definition": agent_definition,
        "workspace_path": "/tmp/workflow-space",
        "enable_complete_node_task": False,
        "enable_reject_upstream": False,
    }]
    updated = json.loads(persisted_path.read_text(encoding="utf-8"))
    assert updated["runtime_scope"] == "interactive"
    assert updated["lifecycle_profile"] == "historical_conversation"
    assert not updated.get("workflow_id") and not updated.get("task_id") and not updated.get("node_id")
    assert updated["record"][-1]["content"] == "continued"
    assert task_path.read_bytes() == original_task

    restored = manager.get_session("cold-node")
    assert restored is not None
    assert restored.compiled_graph is None
    assert manager.can_rehydrate_session(restored) is True


@pytest.mark.parametrize("task_status", ["running", "completed"])
def test_original_workflow_node_never_rehydrates_for_manual_input(
    isolated_sessions,
    tmp_path,
    monkeypatch,
    task_status,
):
    workflows_dir = tmp_path / "workflows"
    _write_task(workflows_dir, "wf-live", "task-running", status=task_status)
    _write_session(
        isolated_sessions,
        "node-finished-first",
        session_type="sub",
        status="completed",
        workflow_id="wf-live",
        task_id="task-running",
        runtime_scope="workflow",
    )

    manager = SessionManager(cold_cache_max_entries=2)
    manager.load_sessions()
    session = manager.get_session("node-finished-first")

    assert session is not None
    session.node_id = "writer"
    assert manager.can_rehydrate_session(session) is False
    before = (isolated_sessions / "node-finished-first.json").read_bytes()
    async def reject_original():
        from src.agent.checkpoint_branches import CheckpointBranchError
        with pytest.raises(CheckpointBranchError, match="历史分叉"):
            async with manager.session_runtime(session.session_id):
                pytest.fail("original Workflow SID cannot acquire manual runtime")
    asyncio.run(reject_original())
    assert (isolated_sessions / "node-finished-first.json").read_bytes() == before


def test_startup_preserves_terminal_workflow_history_and_live_tasks(
    isolated_sessions,
    tmp_path,
    monkeypatch,
):
    workflows_dir = tmp_path / "workflows"
    monkeypatch.setattr(session_lifecycle_module, "WORKFLOWS_DIR", workflows_dir)
    for index in range(3):
        session_id = f"wf-terminal-{index}"
        task_id = f"task-terminal-{index}"
        _write_session(
            isolated_sessions,
            session_id,
            session_type="sub",
            status="completed",
            workflow_id="wf-novel",
            task_id=task_id,
            runtime_scope="workflow",
            updated_at=f"2026-08-04T00:00:0{index}+00:00",
        )
        _write_task(
            workflows_dir,
            "wf-novel",
            task_id,
            status="completed",
        )

    _write_session(
        isolated_sessions,
        "wf-live-task",
        session_type="sub",
        status="completed",
        workflow_id="wf-novel",
        task_id="task-live",
        runtime_scope="workflow",
        updated_at="2026-08-03T00:00:00+00:00",
    )
    _write_task(
        workflows_dir,
        "wf-novel",
        "task-live",
        status="running",
    )
    _write_session(
        isolated_sessions,
        "chat-main",
        session_type="main",
        runtime_scope="interactive",
        updated_at="2026-08-02T00:00:00+00:00",
    )
    _write_session(
        isolated_sessions,
        "wf-recoverable-orphan",
        session_type="main",
        status="running",
        workflow_id="wf-novel",
        task_id="task-missing",
        runtime_scope="workflow",
        updated_at="2026-08-01T00:00:00+00:00",
    )

    manager = SessionManager(history_max_entries=2)
    manager.load_sessions()

    assert (isolated_sessions / "wf-terminal-0.json").exists()
    assert (isolated_sessions / "wf-terminal-1.json").exists()
    assert (isolated_sessions / "wf-terminal-2.json").exists()
    assert (isolated_sessions / "wf-live-task.json").exists()
    assert (isolated_sessions / "chat-main.json").exists()
    assert (isolated_sessions / "wf-recoverable-orphan.json").exists()
    assert manager.get_total_session_count() == 6


def test_main_summaries_do_not_materialize_every_catalog_entry(
    isolated_sessions,
    monkeypatch,
):
    _write_session(
        isolated_sessions,
        "chat-main",
        session_type="main",
        runtime_scope="interactive",
    )
    _write_session(
        isolated_sessions,
        "workflow-sub",
        session_type="sub",
        workflow_id="wf-novel",
        task_id="task-old",
        runtime_scope="workflow",
    )
    manager = SessionManager(history_max_entries=10)
    manager.load_sessions()
    monkeypatch.setattr(
        manager,
        "get_session_summaries",
        lambda: (_ for _ in ()).throw(AssertionError("不得构造全量摘要")),
    )

    summaries = manager.get_main_session_summaries()

    assert [summary["session_id"] for summary in summaries] == ["chat-main"]


def test_dirty_historical_session_is_flushed_before_shutdown(isolated_sessions):
    _write_session(
        isolated_sessions,
        "cold-a",
        session_type="sub",
        workflow_id="wf-novel",
        task_id="task-1",
    )
    manager = SessionManager(cold_cache_max_entries=1)
    manager.load_sessions()
    session = manager.get_session("cold-a")
    assert session is not None
    asyncio.run(session.add_message("assistant", "updated"))

    asyncio.run(manager.shutdown())

    persisted = json.loads(
        (isolated_sessions / "cold-a.json").read_text(encoding="utf-8")
    )
    assert persisted["record"][-1]["content"] == "updated"


def test_terminal_workflow_release_preserves_history_and_interactive_main(
    isolated_sessions,
):
    manager = SessionManager(cold_cache_max_entries=2)
    workflow_session = AgentSession(
        session_id="wf-runtime",
        session_type="sub",
        workflow_id="wf-novel",
        task_id="task-1",
        runtime_scope="workflow",
    )
    workflow_session.status = "completed"
    workflow_session.record = [
        {"id": "msg_00001", "type": "assistant", "content": "chapter"},
    ]
    interactive_main = AgentSession(
        session_id="chat-main",
        session_type="main",
        workflow_id="wf-novel",
        task_id="task-1",
        runtime_scope="interactive",
    )
    manager.register_runtime_session(workflow_session)
    manager.register_main(interactive_main)

    result = asyncio.run(
        manager.release_workflow_task_sessions("wf-novel", "task-1")
    )

    assert result == {"matched": 1, "released": 1, "retained": 0}
    assert set(manager.sessions) == {"chat-main"}
    restored = manager.get_session("wf-runtime")
    assert restored is not None
    assert restored.get_last_assistant_message() == "chapter"
    assert restored.compiled_graph is None
    assert "chat-main" in manager.sessions


def test_terminal_workflow_release_clears_event_bus_state(isolated_sessions):
    _write_session(
        isolated_sessions,
        "wf-runtime-old",
        session_type="sub",
        status="completed",
        workflow_id="wf-novel",
        task_id="task-old",
        runtime_scope="workflow",
        updated_at="2026-08-03T00:00:00+00:00",
    )
    manager = SessionManager(history_max_entries=1)
    manager.load_sessions()
    workflow_session = AgentSession(
        session_id="wf-runtime-event",
        session_type="sub",
        workflow_id="wf-novel",
        task_id="task-1",
        runtime_scope="workflow",
    )
    workflow_session.status = "completed"
    manager.register_runtime_session(workflow_session)
    event_bus._session_revisions[workflow_session.session_id] = 7

    result = asyncio.run(
        manager.release_workflow_task_sessions("wf-novel", "task-1")
    )

    assert result == {"matched": 1, "released": 1, "retained": 0}
    assert event_bus.get_session_revision(workflow_session.session_id) == 0
    assert (isolated_sessions / "wf-runtime-old.json").exists()
    assert (isolated_sessions / "wf-runtime-event.json").exists()


def test_final_save_failure_retains_workflow_session(isolated_sessions, monkeypatch):
    manager = SessionManager()
    session = AgentSession(
        session_id="wf-runtime",
        session_type="sub",
        workflow_id="wf-novel",
        task_id="task-1",
        runtime_scope="workflow",
    )
    session.status = "completed"
    manager.register_runtime_session(session)

    async def fail_save(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(session, "async_save", fail_save)
    result = asyncio.run(
        manager.release_workflow_task_sessions("wf-novel", "task-1")
    )

    assert result == {"matched": 1, "released": 0, "retained": 1}
    assert manager.sessions["wf-runtime"] is session


def test_terminal_task_is_saved_before_session_release(tmp_path, monkeypatch):
    workflows_dir = tmp_path / "workflows"
    monkeypatch.setattr(workflow_manager_module, "WORKFLOWS_DIR", workflows_dir)
    observations: list[str] = []

    class RecordingSessionManager:
        sessions: dict = {}

        async def release_workflow_task_sessions(self, workflow_id: str, task_id: str):
            task_file = workflows_dir / workflow_id / "tasks" / f"{task_id}.json"
            observations.append(json.loads(task_file.read_text(encoding="utf-8"))["status"])
            return {"matched": 1, "released": 1, "retained": 0}

    manager = WorkflowManager(RecordingSessionManager())
    task = WorkflowTask(
        workflow_id="wf-novel",
        task_id="task-1",
        status="running",
    )

    class CompletedEngine:
        async def execute_task(self, _definition, current, _from_node_id):
            current.status = "completed"
            return current

    manager._engine = CompletedEngine()
    asyncio.run(
        manager._run_task_coroutine(
            "wf-novel",
            "task-1",
            WorkflowDef(workflow_id="wf-novel"),
            task,
            None,
        )
    )

    assert observations == ["completed"]


@pytest.mark.parametrize("uses_pre_created_session", [False, True])
def test_successful_task_is_not_relabelled_when_terminal_save_fails(
    tmp_path,
    monkeypatch,
    uses_pre_created_session,
):
    workflows_dir = tmp_path / "workflows"
    monkeypatch.setattr(workflow_manager_module, "WORKFLOWS_DIR", workflows_dir)
    released: list[str] = []

    class RecordingSessionManager:
        sessions: dict = {}

        async def release_workflow_task_sessions(self, _workflow_id: str, task_id: str):
            released.append(task_id)
            return {"matched": 1, "released": 1, "retained": 0}

    manager = WorkflowManager(RecordingSessionManager())
    task = WorkflowTask(
        workflow_id="wf-script",
        task_id="task-script",
        status="running",
    )

    class CompletedEngine:
        async def execute_task(self, _definition, current, *args, **kwargs):
            current.status = "completed"
            return current

    manager._engine = CompletedEngine()

    def fail_save(_task):
        raise OSError("temporary file contention")

    monkeypatch.setattr(manager, "_save_task", fail_save)
    if uses_pre_created_session:
        run = manager._run_task_with_session(
            task.workflow_id,
            task.task_id,
            WorkflowDef(workflow_id=task.workflow_id),
            task,
            "workflow-main",
        )
    else:
        run = manager._run_task_coroutine(
            task.workflow_id,
            task.task_id,
            WorkflowDef(workflow_id=task.workflow_id),
            task,
            None,
        )
    asyncio.run(run)

    assert task.status == "completed"
    assert released == []


def test_workflow_main_save_failure_does_not_relabel_successful_task(tmp_path):
    class FailingWorkflowMain:
        status = "running"

        async def async_save(self):
            raise OSError("session file busy")

    session_manager = type(
        "SessionManagerStub",
        (),
        {"sessions": {"workflow-main": FailingWorkflowMain()}},
    )()
    engine = WorkflowEngine(session_manager)
    engine.set_workspace_manager(
        type(
            "WorkspaceManagerStub",
            (),
            {
                "resolve_workflow_workspace": staticmethod(
                    lambda _workflow_id, override=None: tmp_path
                )
            },
        )()
    )
    task = WorkflowTask(
        workflow_id="wf-script",
        task_id="task-script",
        status="running",
    )

    result = asyncio.run(engine.execute_task(
        WorkflowDef(workflow_id=task.workflow_id),
        task,
        pre_created_session_id="workflow-main",
    ))

    assert result.status == "completed"


def test_retry_waiting_task_keeps_runtime_sessions():
    calls: list[tuple[str, str]] = []

    class RecordingSessionManager:
        sessions: dict = {}

        async def release_workflow_task_sessions(self, workflow_id: str, task_id: str):
            calls.append((workflow_id, task_id))
            return {"matched": 0, "released": 0, "retained": 0}

    manager = WorkflowManager(RecordingSessionManager())
    task = WorkflowTask(
        workflow_id="wf-novel",
        task_id="task-1",
        status="retry_waiting",
    )

    asyncio.run(manager._release_terminal_task_sessions(task))

    assert calls == []
