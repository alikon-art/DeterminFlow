"""U1 alias resolution through sessions, cron, and frozen Workflow execution."""
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agent import definition
from src.agent.config_manager import AgentConfigManager
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.core.workspace_manager import WorkspaceManager
from src.cron import jobs as cron_jobs, runner
from src.cron.runner import run_job
from src.cron.types import CronJob, CronSchedule
from src.mcp.tool_adapter import create_session_tools
from src.prompts.manager import PromptManager
from src.session.context import set_session_context
from src.session.prompt_builder import PromptBuilder
from src.skills.config_manager import SkillConfigManager
from src.skills.manager import SkillManager
from src.skills.tools import create_get_skills_tool
from src.tools.cron_tools import create_cronjob_tool
from src.web.api_routes import router as api_router
from src.web.workflow_routes import router as workflow_router
from src.workflow.definition import NodeExecutionState, WorkflowDef, WorkflowNode
from src.workflow.manager import WorkflowManager
from src.workflow.nodes.agent import AgentNode
from src.workflow.nodes.base import NodeContext
from src.workflow.request_fingerprint import build_workflow_llm_request_fingerprint
from src.workflow.runtime import effective_agent_definition_sha256
from src.workflow.runtime_guards import RUNTIME_GUARD_KEY, freeze_workflow_runtime_guards


@pytest.fixture
def configure_agents(tmp_path, monkeypatch):
    def configure(names):
        path = tmp_path / "agents.json"
        path.write_text(json.dumps({"agents": {
            name: {
                "description": name, "prompt_template": "subagent",
                "system_prompt_template": f"Role instructions for {name}",
                "visible_skill_group_ids": ["default"], "tools": ["read_file"],
            } for name in names
        }}))
        manager = AgentConfigManager(path)
        monkeypatch.setattr(definition, "_agent_config_manager", manager)
        return manager

    return configure


@pytest.mark.parametrize(("names", "default", "subagent"), [
    (("subagent",), "subagent", "subagent"),
    (("default",), "default", "default"),
    (("default", "subagent"), "default", "subagent"),
    ((), None, None),
])
def test_aliases_prefer_exact_match_and_keep_actual_identity(configure_agents, names, default, subagent):
    configure_agents(names)
    for requested, expected in (("default", default), ("subagent", subagent)):
        agent = definition.get_agent_definition(requested)
        assert (agent.agent_type if agent else None) == expected
        if agent:
            assert agent.description == expected
    fallback = definition.get_default_agent_definition()
    assert (fallback.agent_type if fallback else None) == subagent
    assert definition.get_agent_definition("researcher") is None


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.SESSION_CHECKPOINT_ENABLED", False)
    monkeypatch.setattr("src.agent.session.SESSIONS_DIR", tmp_path)
    monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)
    monkeypatch.setattr("src.agent.session_manager._try_emit_event", lambda _event: None)
    monkeypatch.setattr(AgentSession, "setup_graph", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(AgentSession, "start_consumer", lambda _session: None)
    monkeypatch.setattr("src.core.llm_client.create_llm", lambda **_kwargs: object())
    monkeypatch.setattr("src.core.model_manager.get_model_manager", lambda: SimpleNamespace(
        get_default_params=lambda: {}, get_retry_config=lambda: {},
    ))

    async def finish(session, **_kwargs):
        session.record.append({"type": "assistant", "content": "finished"})
        session.status = "completed"

    monkeypatch.setattr(AgentSession, "send_message", finish)
    path = tmp_path / "prompts.json"
    sections = [{"name": "role", "content": "Base prompt\n\n{{custom_append}}", "order": 1}]
    path.write_text(json.dumps({"agents": {
        "main": {"sections": sections}, "subagent": {"sections": sections},
    }}))
    prompts = PromptManager(path, tmp_path / "prompt-cache.json", tmp_path / "history.json")
    assembled = []

    def assemble(agent_type, *, agent_definition, **_kwargs):
        assembled.append((agent_type, agent_definition.tools))
        return []

    manager = SessionManager()
    manager.set_builders(PromptBuilder(prompts), SimpleNamespace(build=assemble))
    return manager, assembled


def test_sub_session_tool_defaults_to_the_resolved_agent_and_skill_scope(configure_agents, runtime, tmp_path):
    configure_agents(("default",))
    manager, assembled = runtime
    skill_dir = tmp_path / "skills" / "legacy-guide"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: legacy-guide\ndescription: Legacy alias proof\n---\n\nOnly the real Agent can read this."
    )
    skill_config = SkillConfigManager(tmp_path / "skills.json")
    skills = SkillManager(skill_dir.parent, config_manager=skill_config)
    skill_config.set_agent_types("legacy-guide", ["default"])
    skill_config.set_skill_group_ids("legacy-guide", ["default"])
    skills.reload()
    tools = {tool.name: tool for tool in create_session_tools(manager)}
    tool = tools["create_sub_session"]
    assert tool.args["agent_type"]["default"] == "subagent"

    async def scenario():
        set_session_context(session_id="parent")
        try:
            response = json.loads(await tool.ainvoke({"task_description": "Delegate"}))
            assert response["success"] is True
            session_id = response["session_id"]
            session = manager.get_session(session_id)
            assert session.agent_type == "default"
            assert "Role instructions for default" in session.system_prompt
            assert assembled == [("default", ["read_file"])]
            set_session_context(session_id=session_id, agent_type=session.agent_type, runtime_scope="interactive")
            assert "Only the real Agent can read this." in create_get_skills_tool(skills).func(skill_id="legacy-guide")
            await session.async_save(force=True, strict=True)
            assert AgentSession.load(session_id).agent_type == "default"
        finally:
            set_session_context()
            await manager.shutdown()

    asyncio.run(scenario())


def test_missing_default_subagent_is_a_recognizable_failure(configure_agents, runtime):
    configure_agents(())
    manager, _ = runtime
    result = asyncio.run(manager.create_sub_session("Delegate"))
    assert result["success"] is False
    assert result["error"] == "default_agent_unavailable"
    assert not manager.sessions


@pytest.mark.parametrize(("requested", "actual", "node_type_value"), [
    ("default", "subagent", "default"),
    ("subagent", "default", "{{selected_agent}}"),
])
def test_frozen_alias_starts_node_with_actual_identity_and_still_rejects_drift(
    configure_agents, runtime, tmp_path, requested, actual, node_type_value,
):
    config = configure_agents((actual,))
    manager, assembled = runtime
    node = WorkflowNode(
        id="writer", agent_type=node_type_value, first_message="Write", auto_flow=True,
    )
    workflow = WorkflowDef(workflow_id="wf-alias", name="Alias", nodes=[node])
    values = {"selected_agent": requested}
    snapshot = freeze_workflow_runtime_guards(
        workflow.to_dict(), workflow_dir=tmp_path, parameter_values=values,
        effective_agent_resolver=manager.get_effective_agent_definition,
    )
    frozen = WorkflowDef.from_dict(snapshot)
    frozen_node = frozen.get_node(node.id)
    guard = frozen_node.node_params[RUNTIME_GUARD_KEY]
    assert guard["agent_type"] == requested
    assert frozen_node.agent_type == node_type_value
    effective = manager.get_effective_agent_definition(actual)
    assert effective["agent_type"] == actual
    assert guard["effective_agent_definition_sha256"] == effective_agent_definition_sha256(effective)
    context = NodeContext(
        definition=frozen, node_def=frozen_node, node_state=NodeExecutionState(node_id=node.id),
        shared_ws=tmp_path, parameter_values=values, workflow_id=workflow.workflow_id,
        task_id="task-alias", session_manager=manager,
    )

    async def scenario():
        try:
            launched = await asyncio.wait_for(AgentNode().execute(context), timeout=2)
            assert launched.status == "completed", launched.error
            session = manager.get_session(launched.session_id)
            assert session.agent_type == actual
            assert session.request_fingerprint == build_workflow_llm_request_fingerprint(
                workflow_id=workflow.workflow_id, task_id=context.task_id, node_id=node.id,
                agent_type=actual, input_snapshot=values,
            )
            assert assembled == [(actual, ["read_file"])]
            assert config.update_agent(actual, {"max_turns": 42})
            rejected = await AgentNode().execute(replace(context, node_state=NodeExecutionState(node_id=node.id)))
            assert rejected.status == "failed"
            assert "运行身份已漂移" in rejected.error
            assert not rejected.session_id
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


def test_saved_cron_keeps_historical_name_and_runs_with_new_fallback(configure_agents, runtime, monkeypatch):
    configure_agents(("subagent",))
    manager, _ = runtime
    stored = {"id": "legacy-job", "prompt": "Old schedule"}
    job = CronJob.from_dict(stored)
    assert job.agent_type == "researcher"
    assert CronJob(id="new-job", name="New schedule", prompt="Run", schedule=CronSchedule("once")).agent_type == "subagent"
    results = []
    jobs = SimpleNamespace(mark_job_run=lambda job, status, output: results.append((job.id, status, output)))
    monkeypatch.setattr(runner, "asyncio", SimpleNamespace(sleep=lambda _: asyncio.sleep(0)))

    async def scenario():
        try:
            session_id = await asyncio.wait_for(run_job(manager, jobs, job), timeout=4)
            assert manager.get_session(session_id).agent_type == "subagent"
            assert job.agent_type == "researcher"
            assert results == [("legacy-job", "success", "finished")]
        finally:
            await manager.shutdown()

    asyncio.run(scenario())


@pytest.fixture
def entrypoints(configure_agents, tmp_path, monkeypatch):
    configure_agents(("subagent", "main"))
    cron_dir = tmp_path / "cron"
    monkeypatch.setattr(cron_jobs, "CRON_DIR", cron_dir)
    monkeypatch.setattr(cron_jobs, "CRON_OUTPUT_DIR", cron_dir / "output")
    monkeypatch.setattr(cron_jobs, "JOBS_FILE", cron_dir / "jobs.json")
    monkeypatch.setattr("src.session_index.sync.index_enabled", lambda: False)
    app = FastAPI()
    app.include_router(api_router)
    app.state.session_manager = SimpleNamespace(
        cron_job_manager=cron_jobs.CronJobManager(), cron_scheduler=None,
        create_sub_session=AsyncMock(return_value={"success": True}),
        create_main_session=AsyncMock(return_value={"success": True}),
    )
    return TestClient(app), app.state.session_manager


def test_unknown_agent_is_rejected_by_sub_session_tool_and_main_http(entrypoints):
    client, manager = entrypoints
    tool = next(tool for tool in create_session_tools(manager) if tool.name == "create_sub_session")

    async def create_sub():
        set_session_context(session_id="parent")
        return json.loads(await tool.ainvoke({"task_description": "run", "agent_type": "unknown"}))

    failure = asyncio.run(create_sub())
    assert failure["success"] is False
    assert "unknown" in failure["message"] and "subagent" in failure["message"]
    manager.create_sub_session.assert_not_awaited()

    response = client.post("/api/sessions/main/new", json={"agent_type": "unknown"})
    assert response.status_code == 400
    assert "unknown" in response.json()["detail"] and "subagent" in response.json()["detail"]
    manager.create_main_session.assert_not_awaited()
    assert client.post("/api/sessions/main/new", json={}).json()["success"] is True
    assert manager.create_main_session.await_args.kwargs["agent_type"] == "main"


@pytest.mark.parametrize("transport", ["http", "tool"])
def test_cron_create_and_update_validate_names_and_default_to_subagent(entrypoints, transport):
    client, manager = entrypoints
    if transport == "http":
        path = "/api/cron/jobs"
        def create(**fields):
            response = client.post(path, json={
                "name": "Scheduled", "prompt": "Run",
                "schedule": {"kind": "interval", "every_minutes": 5}, **fields,
            })
            return response.json(), response.status_code

        def update(job_id, **fields):
            response = client.put(f"{path}/{job_id}", json=fields)
            return response.json(), response.status_code
    else:
        tool = create_cronjob_tool(manager)

        def create(**fields):
            result = asyncio.run(tool.ainvoke({"action": "create", "prompt": "Run", "schedule": "interval:5", **fields}))
            return json.loads(result), None

        def update(job_id, **fields):
            result = asyncio.run(tool.ainvoke({"action": "update", "job_id": job_id, **fields}))
            return json.loads(result), None

    failure, status = create(agent_type="unknown")
    assert status == (400 if transport == "http" else None)
    message = failure.get("detail") or failure["message"]
    assert "unknown" in message and "subagent" in message
    assert manager.cron_job_manager.load_jobs() == []

    created, _ = create()
    assert created["success"] is True
    job_id = created["job"]["id"]
    assert created["job"]["agent_type"] == "subagent"
    failure, status = update(job_id, agent_type="unknown")
    assert status == (400 if transport == "http" else None)
    message = failure.get("detail") or failure["message"]
    assert "unknown" in message and "subagent" in message
    assert manager.cron_job_manager.load_jobs()[0].agent_type == "subagent"
    updated, _ = update(job_id, agent_type="default")
    assert updated["success"] is True
    assert manager.cron_job_manager.load_jobs()[0].agent_type == "default"


def test_http_workflow_create_defaults_to_subagent_and_historical_node_does_not(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr("src.workflow.manager.WORKFLOWS_DIR", tmp_path / "workflows")
    monkeypatch.setattr("src.workflow.manager.DATA_DIR", tmp_path)
    monkeypatch.setattr("src.workflow.manager.WorkspaceManager", lambda: WorkspaceManager(base_dir=tmp_path / "ws"))
    app = FastAPI()
    app.include_router(workflow_router)
    app.state.workflow_manager = WorkflowManager(SessionManager())
    client = TestClient(app)
    node = {"id": "writer", "node_type": "agent", "first_message": "Write"}
    response = client.post("/api/workflows", json={
        "name": "New workflow", "nodes": [node], "edges": [
            {"source": "__start__", "target": "writer"},
            {"source": "writer", "target": "__end__"},
        ],
    })
    assert response.status_code == 200, response.text
    assert response.json()["definition"]["nodes"][0]["agent_type"] == "subagent"
    assert WorkflowNode.from_dict(node).agent_type == "default"
