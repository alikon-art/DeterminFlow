"""U1 API contracts, using the real user and plugin config layers."""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.agent import definition
from src.agent.config_manager import AgentConfigManager
from src.extension_api.registrar import OwnedPath
from src.prompts.manager import PromptManager
from src.resources.layered_json import LayeredJsonConfig
from src.web.api_routes import router


SECTION = {
    "name": "role", "content": "Source prompt", "order": 3, "enabled": False,
    "workflow_only": False, "chat_only": True, "cache_break": True,
    "cache_break_reason": "Scope changes by chat",
}
VARIABLE = {
    "key": "topic", "name": "Topic", "description": "Subject",
    "default": "example", "required": True,
}
SOURCE = {
    "sections": [SECTION],
    "template_variables": [VARIABLE],
    "preambles": {"intro": "Source preamble"},
}


@pytest.fixture
def api(tmp_path, monkeypatch):
    def store(kind, base, plugin):
        base_file = tmp_path / f"{kind}.json"
        base_file.write_text(json.dumps({"agents": base}))
        plugin_file = tmp_path / f"plugin-{kind}.json"
        plugin_file.write_text(json.dumps({"agents": plugin}))
        return LayeredJsonConfig(
            base_file, [OwnedPath("demo", plugin_file)], dict_sections=("agents",),
            resource_type=kind,
        )

    agent_store = store("agents", {
        "main": {"prompt_template": "main"},
        "subagent": {"prompt_template": "subagent"},
        "legacy.writer": {"prompt_template": "subagent"},
    }, {"demo.writer": {"prompt_template": "demo-prompt"}})
    prompt_store = store("prompts", {
        "main": SOURCE, "subagent": SOURCE, "cli_adapter": SOURCE, "shared": SOURCE,
        "writer-2": SOURCE,
    }, {"demo-prompt": SOURCE})
    agents = AgentConfigManager(agent_store.base_file, config_store=agent_store)
    prompts = PromptManager(
        prompt_store.base_file, tmp_path / "cache.json", tmp_path / "history.json",
        config_store=prompt_store,
    )
    monkeypatch.setattr(definition, "_agent_config_manager", agents)
    app = FastAPI()
    app.include_router(router)
    app.state.agent_config_manager = agents
    app.state.prompt_manager = prompts
    return TestClient(app), agents, prompts


def test_create_and_read_back_same_name_prompt_with_no_edits(api):
    client, agents, prompts = api
    name = "custom_mk3a"
    response = client.post("/api/agent-definitions", json={
        "agent_type": name, "prompt_template": "ignored",
        "prompt": {"copy_from": "subagent", "sections": None, "template_variables": None},
    })
    assert response.status_code == 200, response.text
    assert response.json() == {"success": True, "message": f"已添加 agent {name}"}

    config = client.get("/api/agent-definitions/config").json()["config"]
    assert config["agents"][name]["prompt_template"] == name
    assert prompts.get_config(name) == SOURCE
    assert json.loads(agents.config_file.read_text())["agents"][name]["prompt_template"] == name
    assert json.loads(prompts.config_file.read_text())["agents"][name] == SOURCE
    assert name not in prompts.owners("agents")
    changed = {**SECTION, "content": "Own prompt"}
    assert client.put(f"/api/prompt-sections?prompt_type={name}", json={"sections": [changed]}).status_code == 200
    assert prompts.get_sections(name) == [changed]
    assert prompts.get_config("subagent") == SOURCE


def test_create_with_draft_preserves_fields_and_copies_preambles(api):
    client, _, prompts = api
    edited = {**SECTION, "name": "draft", "content": "Draft prompt", "workflow_only": True}
    variable = {**VARIABLE, "default": "draft subject"}
    response = client.post("/api/agent-definitions", json={
        "agent_type": "draft-writer",
        "prompt": {
            "copy_from": "demo-prompt",
            "sections": [{**edited, "token_estimate": 99, "content_preview": "ignored"}],
            "template_variables": [variable],
        },
    })
    assert response.status_code == 200, response.text
    assert prompts.get_config("draft-writer") == {
        "sections": [edited], "template_variables": [variable], "preambles": SOURCE["preambles"],
    }


@pytest.mark.parametrize(("name", "prompt", "status"), [
    ("agent", {"copy_from": "missing"}, 404),
    ("writer-2", {}, 409),
    ("subagent", None, 409),
    ("writer-2", {"sections": [{"name": "x", "content": "x", "order": "3"}]}, 400),
    ("demo.writer", {"sections": "invalid"}, 403),
    ("demo-prompt", {"sections": "invalid"}, 403),
], ids=["missing-source", "template-exists", "agent-exists", "bad-section-before-conflict",
        "agent-plugin-before-validation", "prompt-plugin-before-validation"])
def test_create_prompt_errors_leave_files_unchanged(api, name, prompt, status):
    client, agents, prompts = api
    files = (agents.config_file, prompts.config_file)
    original = [path.read_bytes() for path in files]
    response = client.post("/api/agent-definitions", json={"agent_type": name, "prompt": prompt})
    assert response.status_code == status, response.text
    if status == 403:
        assert response.json()["detail"]["code"] == "extension_resource_read_only"
    assert [path.read_bytes() for path in files] == original


@pytest.mark.parametrize("name", ["_x", "a.b", "user_injection", "", "a" * 65])
def test_create_rejects_invalid_or_reserved_name(api, name):
    client, agents, prompts = api
    response = client.post("/api/agent-definitions", json={"agent_type": name, "prompt": {}})
    assert response.status_code == 400, response.text
    assert name not in agents.get_all_agents()
    assert name not in prompts.list_agent_types()


@pytest.mark.parametrize("write_outcome", ["absent", "written", "unreadable"])
def test_create_failure_rereads_agents_before_compensating(api, monkeypatch, write_outcome):
    client, agents, prompts = api
    save = agents._save_config

    def unreadable():
        raise OSError("cannot read persisted config")

    def failed_save(config):
        if write_outcome == "written":
            save(config)
        elif write_outcome == "unreadable":
            monkeypatch.setattr(agents, "_load", unreadable)
        raise OSError("failed to finish saving Agent")

    monkeypatch.setattr(agents, "_save_config", failed_save)
    response = client.post("/api/agent-definitions", json={"agent_type": "writer", "prompt": {}})
    assert response.status_code == 400, response.text
    stored = json.loads(agents.config_file.read_text())["agents"]
    assert ("writer" in stored) is (write_outcome == "written")
    assert ("writer" in prompts.list_agent_types()) is (write_outcome != "absent")


def test_legacy_create_binding_defaults_and_visibility(api):
    client, agents, _ = api
    response = client.post("/api/agent-definitions", json={
        "agent_type": "writer-2", "prompt_template": "shared",
        "visible_skill_group_ids": [], "visible_rule_group_ids": ["rule-group"],
    })
    assert response.status_code == 200, response.text
    stored = agents.get_agent_config("writer-2")
    assert stored["prompt_template"] == "shared"
    assert stored["visible_skill_group_ids"] == []
    assert stored["visible_rule_group_ids"] == ["rule-group"]

    response = client.post("/api/agent-definitions", json={"agent_type": "plain", "prompt": None})
    assert response.status_code == 200, response.text
    assert agents.get_agent_config("plain")["prompt_template"] == "subagent"
    response = client.post("/api/agent-definitions", json={
        "agent_type": "unbound", "prompt_template": "missing",
    })
    assert response.status_code == 400
    assert agents.get_agent_config("unbound") is None


def test_put_keeps_legacy_names_and_validates_new_names_and_bindings(api):
    client, agents, _ = api
    path = "/api/agent-definitions"
    assert client.put(f"{path}/legacy.writer", json={"prompt_template": "shared"}).status_code == 200
    assert client.put(f"{path}/legacy.writer", json={"prompt_template": "missing"}).status_code == 400
    assert agents.get_agent_config("legacy.writer")["prompt_template"] == "shared"
    assert client.put(f"{path}/new.invalid", json={"description": "rejected"}).status_code == 400
    assert client.put(f"{path}/new-valid", json={"prompt_template": "missing"}).status_code == 400
    assert agents.get_agent_config("new-valid") is None
    assert client.put(f"{path}/new-valid", json={"prompt_template": "shared"}).status_code == 200
    assert agents.get_agent_config("new-valid")["prompt_template"] == "shared"


@pytest.mark.parametrize(("name", "binding", "other_reference", "deleted"), [
    ("writer-2", "writer-2", False, True),
    ("writer-2", "shared", False, False),
    ("writer-2", "writer-2", True, False),
    ("cli_adapter", "cli_adapter", False, False),
    ("demo-prompt", "demo-prompt", False, False),
], ids=["own-template", "same-name-orphan", "shared-template", "builtin", "plugin"])
def test_agent_delete_cleans_up_only_its_unreferenced_user_prompt(api, name, binding, other_reference, deleted):
    client, agents, prompts = api
    assert agents.add_agent(name, {"prompt_template": binding})
    if other_reference:
        assert agents.add_agent("copy", {"prompt_template": name})
    response = client.delete(f"/api/agent-definitions/{name}")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "success": True, "message": f"已删除 agent {name} 的配置", "prompt_deleted": deleted,
    }
    assert agents.get_agent_config(name) is None
    assert (name in prompts.list_agent_types()) is not deleted


def test_direct_template_delete_protects_references_and_builtins(api):
    client, agents, prompts = api
    assert agents.add_agent("one", {"prompt_template": "shared"})
    assert client.delete("/api/prompt-templates/shared").status_code == 409
    protected = client.delete("/api/prompt-templates/cli_adapter")
    assert protected.status_code == 200
    assert protected.json()["success"] is False
    assert client.delete("/api/prompt-templates/demo-prompt").status_code == 403
    assert {"shared", "cli_adapter", "demo-prompt"} <= set(prompts.list_agent_types())
    assert client.delete("/api/prompt-templates/writer-2").json()["success"] is True
    missing = client.delete("/api/prompt-templates/writer-2")
    assert missing.status_code == 200 and missing.json()["success"] is False


def test_chat_only_and_other_section_fields_round_trip(api):
    client, _, prompts = api
    path = "/api/prompt-sections"
    assert client.get(path).json()["sections"][0]["chat_only"] is True
    sections = client.get(path, params={"include_content": True}).json()["sections"]
    assert sections[0]["chat_only"] is True
    response = client.put(path, json={"sections": [{**sections[0], "content_preview": "ignore"}]})
    assert response.status_code == 200, response.text
    assert prompts.get_sections("main") == [SECTION]

    assert client.put(f"{path}/role", json={"chat_only": False}).status_code == 200
    new = {**SECTION, "name": "next", "workflow_only": True}
    assert client.post(path, json=new).status_code == 200
    assert prompts.get_section("role") == {**SECTION, "chat_only": False}
    assert prompts.get_section("next") == new
