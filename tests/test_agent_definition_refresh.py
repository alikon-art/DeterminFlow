"""Executor 新建会话读取最新 Agent 定义。

process 模式下，API 新建或修改 Agent 后不重启，
新的 Workflow Task 使用新定义。已经创建的会话保留原来的 prompt。
模型只使用 127.0.0.1 上的本地假服务。
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from httpx import ASGITransport

from src.agent.config_manager import AgentConfigManager
from src.agent.definition import set_agent_config_manager
from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.extension_host import LayeredJsonConfig
from src.session.prompt_builder import PromptBuilder
from src.web.api_routes import router as api_router
from src.web.workflow_routes import router as workflow_router
from src.workflow.executor_client import WorkflowExecutorClient
from src.workflow.manager import WorkflowManager
from tests.fake_model_http import State, bind_server
from tests.workflow_executor_pool_harness import (
    ProcessTracker,
    isolate_executor_runtime,
    start_real_pool,
    stop_pool_and_collect_leftovers,
)

AGENT_TYPE = "nb003refreshagent"
PROMPT_V1 = "NB003-REFRESH-PROMPT-V1"
PROMPT_V2 = "NB003-REFRESH-PROMPT-V2"
TASK_TIMEOUT_SECONDS = 90.0


class _PromptManager:
    def __init__(self):
        self.content = "refresh-probe"

    def get_sections(self, prompt_template):
        return [{
            "name": prompt_template,
            "content": self.content,
            "enabled": True,
        }]


class _ModelManager:
    def get_provider(self, provider_id):
        return {
            "provider_id": provider_id,
            "provider_type": "openai_compatible",
            "base_url": "http://127.0.0.1:9/v1",
            "api_key": "test-key-not-used",
            "models": ["fake-model"],
        }

    def get_default_params(self):
        return {"temperature": 0}

    def get_retry_config(self):
        return {"max_retries": 0, "delays": []}


def _write_agents(path: Path, max_turns: int) -> None:
    path.write_text(
        json.dumps({
            "version": "1.0",
            "agents": {
                "writer": {
                    "description": "refresh probe",
                    "prompt_template": "subagent",
                    "tools": [],
                    "model": "local-fake:fake-model",
                    "max_turns": max_turns,
                    "system_prompt_template": PROMPT_V1,
                    "include_skills": False,
                    "include_rules": False,
                }
            },
        }),
        encoding="utf-8",
    )


def _manager(tmp_path: Path, max_turns: int = 3) -> AgentConfigManager:
    path = tmp_path / "agents_config.json"
    _write_agents(path, max_turns)
    return AgentConfigManager(path)


def test_unchanged_mtime_does_not_reload(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    calls = {"count": 0}
    original = manager._load

    def counting_load():
        calls["count"] += 1
        return original()

    manager._load = counting_load
    assert manager.reload_if_changed() is False
    assert calls["count"] == 0
    assert manager.get_agent_config("writer")["max_turns"] == 3


def test_external_write_reloads_before_new_session_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.agent.definition as definition_module

    manager = _manager(tmp_path, max_turns=3)
    monkeypatch.setattr(
        definition_module,
        "_agent_config_manager",
        definition_module._agent_config_manager,
    )
    set_agent_config_manager(manager)
    session_manager = SessionManager()
    session_manager.inject_dependencies(agent_config_manager=manager)
    session_manager.set_builders(PromptBuilder(_PromptManager()), object())
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: _ModelManager(),
    )
    existing = AgentSession(
        session_type="sub",
        agent_type="writer",
        system_prompt=PROMPT_V1,
    )
    existing.model_id = "local-fake:fake-model"
    existing.model_params = {"temperature": 0}

    old_definition = session_manager.get_effective_agent_definition("writer")
    assert old_definition is not None
    from src.workflow.runtime import effective_agent_definition_sha256

    old_sha = effective_agent_definition_sha256(old_definition)
    _write_agents(manager.config_file, max_turns=9)

    with pytest.raises(RuntimeError, match="运行身份已漂移"):
        session_manager.verify_effective_agent_definition(
            "writer",
            expected_sha256=old_sha,
        )

    assert existing.system_prompt == PROMPT_V1
    assert existing.model_id == "local-fake:fake-model"
    assert existing.model_params == {"temperature": 0}
    refreshed = session_manager.get_effective_agent_definition("writer")
    assert refreshed is not None
    assert refreshed["max_turns"] == 9
    new_sha = effective_agent_definition_sha256(refreshed)
    assert new_sha != old_sha
    session_manager.verify_effective_agent_definition(
        "writer",
        expected_sha256=new_sha,
    )


def test_layered_store_sees_other_process_add(tmp_path: Path) -> None:
    base = tmp_path / "agents_config.json"
    base.write_text(json.dumps({"version": "1.0", "agents": {}}), encoding="utf-8")

    def store() -> LayeredJsonConfig:
        return LayeredJsonConfig(base, (), dict_sections=("agents",))

    executor = AgentConfigManager(base, config_store=store())
    controller = AgentConfigManager(base, config_store=store())
    assert controller.add_agent(AGENT_TYPE, {
        "description": "created through the shared file",
        "prompt_template": "subagent",
        "tools": [],
        "model": "local-fake:fake-model",
        "max_turns": 2,
        "system_prompt_template": PROMPT_V1,
    })
    assert executor.get_agent_config(AGENT_TYPE) is None
    assert executor.reload_if_changed() is True
    loaded = executor.get_agent_config(AGENT_TYPE)
    assert loaded is not None
    assert loaded["system_prompt_template"] == PROMPT_V1
    assert executor.reload_if_changed() is False


def _assert_converges_to_max_turns(manager: AgentConfigManager, max_turns: int) -> None:
    """内存里还是旧定义时，下一次检查必须读到新内容，不能跳过。"""
    loaded = manager.get_agent_config("writer")
    if loaded is None or loaded["max_turns"] != max_turns:
        assert manager.reload_if_changed() is True
    assert manager.get_agent_config("writer")["max_turns"] == max_turns
    assert manager.reload_if_changed() is False


def test_write_between_read_and_stat_is_not_left_stale(tmp_path: Path) -> None:
    manager = _manager(tmp_path, max_turns=3)
    _write_agents(manager.config_file, max_turns=7)
    original = manager._load
    armed = {"value": True}

    def load_then_replace():
        config = original()
        if armed["value"]:
            armed["value"] = False
            _write_agents(manager.config_file, max_turns=11)
        return config

    manager._load = load_then_replace
    assert manager.reload_if_changed() is True
    manager._load = original
    _assert_converges_to_max_turns(manager, 11)


def test_init_write_during_load_is_not_left_stale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "agents_config.json"
    _write_agents(path, max_turns=3)
    original = AgentConfigManager._load
    armed = {"value": True}

    def load_then_replace(self):
        config = original(self)
        if armed["value"]:
            armed["value"] = False
            _write_agents(path, max_turns=8)
        return config

    monkeypatch.setattr(AgentConfigManager, "_load", load_then_replace)
    manager = AgentConfigManager(path)
    monkeypatch.setattr(AgentConfigManager, "_load", original)
    _assert_converges_to_max_turns(manager, 8)


def test_plain_save_does_not_reload_same_bytes(tmp_path: Path) -> None:
    manager = _manager(tmp_path, max_turns=3)
    assert manager.update_agent("writer", {"description": "kept"}) is True
    assert manager.reload_if_changed() is False
    saved = manager.get_agent_config("writer")
    assert saved is not None
    assert saved["description"] == "kept"
    assert saved["max_turns"] == 3
    document = json.loads(manager.config_file.read_text(encoding="utf-8"))
    assert document["version"] == "1.0"


def test_post_save_stat_race_does_not_hide_the_next_edit(tmp_path: Path) -> None:
    manager = _manager(tmp_path, max_turns=3)
    original = manager._source_signature
    calls = {"count": 0}

    def signature_then_foreign_write():
        calls["count"] += 1
        if calls["count"] == 1:
            _write_agents(manager.config_file, max_turns=6)
        return original()

    manager._source_signature = signature_then_foreign_write
    assert manager.update_agent("writer", {"description": "saved"}) is True
    manager._source_signature = original
    assert manager.reload_if_changed() is True
    replaced = manager.get_agent_config("writer")
    assert replaced is not None
    assert replaced["max_turns"] == 6
    assert replaced["description"] == "refresh probe"
    assert manager.reload_if_changed() is False


def test_running_session_keeps_creation_max_turns_after_new_session_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.agent.definition as definition_module
    from src.config import MAX_TOOL_ROUNDS

    manager = _manager(tmp_path, max_turns=3)
    monkeypatch.setattr(definition_module, "_agent_config_manager", manager)
    session_manager = SessionManager()
    session_manager.inject_dependencies(agent_config_manager=manager)
    builder = PromptBuilder(_PromptManager())
    monkeypatch.setattr(builder, "build", lambda *args, **kwargs: PROMPT_V1)

    class _Assembler:
        def build(self, *args, **kwargs):
            return []

    session_manager.set_builders(builder, _Assembler())
    monkeypatch.setattr(AgentSession, "setup_graph", lambda self, llm, tools: None)
    monkeypatch.setattr(AgentSession, "start_consumer", lambda self: None)
    monkeypatch.setattr(
        "src.core.llm_client.create_startup_llm",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        "src.agent.session_manager._try_emit_event",
        lambda event: None,
    )

    async def scenario():
        first = await session_manager.create_main_session(agent_type="writer")
        running = session_manager.get_session(first["session_id"])
        assert running is not None
        assert running._resolve_tool_rounds(None) == 3
        assert running.system_prompt == PROMPT_V1
        assert running.model_id == "local-fake:fake-model"

        _write_agents(manager.config_file, max_turns=9)
        second = await session_manager.create_main_session(agent_type="writer")
        created = session_manager.get_session(second["session_id"])
        assert created is not None
        assert running._resolve_tool_rounds(None) == 3
        assert running._resolve_tool_rounds(4) == 4
        assert running.system_prompt == PROMPT_V1
        assert running.model_id == "local-fake:fake-model"
        assert created._resolve_tool_rounds(None) == 9
        assert created._resolve_tool_rounds(4) == 4

        persisted = running.to_dict()
        assert "max_turns" not in persisted
        assert "_creation_max_turns" not in persisted
        restored = AgentSession.from_dict(persisted)
        assert restored._creation_max_turns == 9
        assert restored._resolve_tool_rounds(None) == 9

        bare = AgentSession(agent_type="writer")
        assert bare._creation_max_turns == 9
        assert bare._resolve_tool_rounds(None) == 9
        monkeypatch.setattr(
            definition_module,
            "get_agent_definition",
            lambda agent_type: None,
        )
        assert bare._resolve_tool_rounds(None) == 9
        assert AgentSession(agent_type="missing")._resolve_tool_rounds(None) == MAX_TOOL_ROUNDS
        assert running._resolve_tool_rounds(None) == 3

    asyncio.run(scenario())


def _models_document(port: int) -> dict:
    return {
        "default_params": {
            "thinking_enabled": False,
            "reasoning_effort": "low",
            "temperature": 0,
            "top_p": 1.0,
            "presence_penalty": 0.0,
            "thinking_budget": None,
        },
        "retry": {"max_retries": 0, "delays": []},
        "providers": {
            "local-fake": {
                "name": "Local Fake",
                "provider_type": "openai_compatible",
                "base_url": f"http://127.0.0.1:{port}/v1",
                "api_key": "test-key-not-used",
                "models": ["fake-model"],
            }
        },
    }


def _point_saved_agents_at_fake(path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    for agent in document.get("agents", {}).values():
        if isinstance(agent, dict):
            agent["model"] = "local-fake:fake-model"
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _controller_app(runtime):
    from src.core.model_manager import ModelManager
    import src.core.model_manager as model_manager_module
    from src.prompts.manager import PromptManager
    from src.rules.config_manager import RuleConfigManager
    from src.rules.manager import RuleManager
    from src.skills.config_manager import SkillConfigManager
    from src.skills.manager import SkillManager
    from src.skills.storage import SkillStorageLayout

    config_dir = runtime.config_dir
    data_dir = runtime.data_dir
    model_manager_module._model_manager = ModelManager(
        str(config_dir / "models_config.json")
    )
    skills = SkillStorageLayout.from_root(data_dir / "skills")
    skill_manager = SkillManager(
        skills.local,
        SkillConfigManager(
            config_dir / "skills_config.json",
            config_store=LayeredJsonConfig(
                config_dir / "skills_config.json",
                (),
                dict_sections=("skills", "skill_configs"),
                list_sections=("groups",),
            ),
        ),
        builtin_skills_dir=skills.builtin,
        marketplace_skills_dir=skills.marketplace,
        provenance_path=data_dir / "resource-provenance.json",
    )
    skill_manager.initialize_if_empty()
    rule_manager = RuleManager(
        data_dir / "rules",
        RuleConfigManager(
            config_dir / "rules_config.json",
            config_store=LayeredJsonConfig(
                config_dir / "rules_config.json",
                (),
                dict_sections=("rules", "rule_configs"),
                list_sections=("groups",),
            ),
        ),
    )
    rule_manager.initialize_if_empty()
    prompt_manager = PromptManager(
        config_file=config_dir / "prompts_config.json",
        cache_file=data_dir / "system_prompt.json",
        history_file=data_dir / "prompt_history.json",
        config_store=LayeredJsonConfig(
            config_dir / "prompts_config.json",
            (),
            dict_sections=("agents",),
        ),
    )
    agent_manager = AgentConfigManager(
        config_dir / "agents_config.json",
        config_store=LayeredJsonConfig(
            config_dir / "agents_config.json",
            (),
            dict_sections=("agents",),
        ),
    )
    set_agent_config_manager(agent_manager)
    session_manager = SessionManager()
    session_manager.inject_dependencies(agent_config_manager=agent_manager)
    session_manager.set_builders(
        PromptBuilder(prompt_manager, skill_manager, rule_manager),
        object(),
    )
    workflow_manager = WorkflowManager(session_manager)
    app = FastAPI()
    app.include_router(api_router)
    app.include_router(workflow_router)
    app.state.agent_config_manager = agent_manager
    app.state.session_manager = session_manager
    app.state.workflow_manager = workflow_manager
    return app, workflow_manager


def _workflow_body() -> dict:
    return {
        "name": "nb003-agent-refresh",
        "http_execution_policy": "public",
        "nodes": [{
            "id": "writer",
            "label": "writer",
            "node_type": "agent",
            "agent_type": AGENT_TYPE,
            "first_message": "reply ok",
            "auto_flow": True,
            "enable_complete_node_task": False,
        }],
        "edges": [
            {"source": "__start__", "target": "writer"},
            {"source": "writer", "target": "__end__"},
        ],
    }


def _node_errors(task: dict) -> str:
    parts = []
    for node_id, state in (task.get("node_states") or {}).items():
        if isinstance(state, dict) and state.get("error"):
            parts.append(f"{node_id}: {state['error']}")
    return "; ".join(parts)


async def _run_new_task(
    client: httpx.AsyncClient,
    workflow_id: str,
    executor_client: WorkflowExecutorClient,
) -> dict:
    created = await client.post(f"/api/workflows/{workflow_id}/tasks", json={})
    assert created.status_code == 200, created.text
    task_id = created.json()["task_id"]
    started = await client.post(
        f"/api/workflows/{workflow_id}/tasks/{task_id}/run",
        json={},
    )
    assert started.status_code == 200, started.text
    assert started.json().get("success") is True
    deadline = asyncio.get_running_loop().time() + TASK_TIMEOUT_SECONDS
    last_body: dict = {}
    while asyncio.get_running_loop().time() < deadline:
        response = await client.get(
            f"/api/workflows/{workflow_id}/tasks/{task_id}"
        )
        assert response.status_code == 200, response.text
        last_body = response.json()
        status = last_body["task"]["status"]
        if status in {"completed", "failed", "stopped", "cancelled"}:
            task = last_body["task"]
            assert status == "completed", _node_errors(task) or task
            # Task completion is published before the Executor's final Session
            # save. Wait for its run coroutine to finish before reading JSON.
            executor_status: dict = {}
            try:
                async with asyncio.timeout_at(deadline):
                    while True:
                        executor_status = await executor_client.call("status")
                        if executor_status["active_task_count"] == 0:
                            return task
                        await asyncio.sleep(0.02)
            except TimeoutError:
                pytest.fail(
                    f"Executor did not finish task cleanup: {executor_status}"
                )
        await asyncio.sleep(0.02)
    pytest.fail(f"task did not finish: {last_body}")


def _session_prompt(data_dir: Path, session_id: str) -> str:
    path = data_dir / "sessions" / f"{session_id}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    return str(document.get("system_prompt") or "")


def _fake_call_count(state: State) -> int:
    return sum(
        1
        for item in state.stats()["recent"]
        if item.get("type") == "openai_chat" and item.get("http_status") == 200
    )


# A live Executor sees HTTP-created changes across multiple tasks without
# restarting.
@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="Unix socket process executor")
def test_process_api_agent_create_and_update_apply_to_new_task_without_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = State()
    server = bind_server(state)
    thread_started = False
    try:
        import threading

        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        thread_started = True
        port = int(server.server_address[1])
        assert server.server_address[0] == "127.0.0.1"
        assert port not in {5432, 18020, 18220}

        import src.agent.definition as definition_module
        import src.core.model_manager as model_manager_module

        monkeypatch.setattr(
            definition_module,
            "_agent_config_manager",
            definition_module._agent_config_manager,
        )
        monkeypatch.setattr(
            model_manager_module,
            "_model_manager",
            model_manager_module._model_manager,
        )
        runtime = isolate_executor_runtime(tmp_path, monkeypatch)
        monkeypatch.setenv("DETERMINFLOW_WORKFLOW_EXECUTOR_MODE", "process")
        monkeypatch.setenv("DETERMINFLOW_WORKFLOW_EXECUTOR_COUNT", "1")
        models_path = runtime.config_dir / "models_config.json"
        models_path.write_text(
            json.dumps(_models_document(port), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        _point_saved_agents_at_fake(runtime.config_dir / "agents_config.json")
        from src.core.model_manager import ModelManager

        ModelManager(str(models_path))

        async def scenario():
            pool = None
            tracker = ProcessTracker()
            app = None
            try:
                pool = await start_real_pool(runtime, executor_count=1)
                tracker.add_pool(pool)
                executor_pids = {
                    executor_id: int(pid)
                    for executor_id, pid in pool.member_pids.items()
                }
                executor_client = pool.client_for(pool.executor_ids[0])
                calls_after_start = _fake_call_count(state)
                app, workflow_manager = _controller_app(runtime)
                workflow_manager.attach_execution_delegate(pool)
                transport = ASGITransport(app=app)
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://test",
                    timeout=60,
                ) as client:
                    created_agent = await client.post(
                        "/api/agent-definitions",
                        json={
                            "agent_type": AGENT_TYPE,
                            "description": "process refresh",
                            "tools": [],
                            "model": "local-fake:fake-model",
                            "max_turns": 2,
                            "system_prompt_template": PROMPT_V1,
                            "model_params": {
                                "temperature": 0,
                                "thinking_enabled": False,
                            },
                        },
                    )
                    assert created_agent.status_code == 200, created_agent.text
                    created_workflow = await client.post(
                        "/api/workflows",
                        json=_workflow_body(),
                    )
                    assert created_workflow.status_code == 200, created_workflow.text
                    workflow_id = created_workflow.json()["definition"]["workflow_id"]
                    first_task = await _run_new_task(
                        client, workflow_id, executor_client,
                    )
                    first_session_id = first_task["node_states"]["writer"]["session_id"]
                    first_prompt = _session_prompt(runtime.data_dir, first_session_id)
                    assert PROMPT_V1 in first_prompt
                    assert _fake_call_count(state) > calls_after_start

                    updated = await client.put(
                        f"/api/agent-definitions/{AGENT_TYPE}",
                        json={"system_prompt_template": PROMPT_V2},
                    )
                    assert updated.status_code == 200, updated.text
                    second_task = await _run_new_task(
                        client, workflow_id, executor_client,
                    )
                    second_session_id = second_task["node_states"]["writer"]["session_id"]
                    assert second_session_id != first_session_id
                    assert PROMPT_V1 in _session_prompt(
                        runtime.data_dir, first_session_id,
                    )
                    assert PROMPT_V2 not in _session_prompt(
                        runtime.data_dir, first_session_id,
                    )
                    assert PROMPT_V2 in _session_prompt(
                        runtime.data_dir, second_session_id,
                    )
                    assert _fake_call_count(state) >= calls_after_start + 2
                assert {
                    executor_id: int(pid)
                    for executor_id, pid in pool.member_pids.items()
                } == executor_pids
            finally:
                leftover = await stop_pool_and_collect_leftovers(
                    pool, tracker, runtime,
                )
                assert leftover == []

        asyncio.run(scenario())
    finally:
        if thread_started:
            server.shutdown()
        server.server_close()
