from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src.agent.definition import AgentDefinition
from src.session.context import (
    get_calling_agent_identity,
    get_session_context,
    set_session_context,
)
from src.skills.config_manager import SkillConfigManager
from src.skills.manager import SkillManager
from src.skills.tools import (
    _SKILLS_ACCESS_DENIED,
    _skill_not_found_message,
    create_get_skills_tool,
)


def _write_skill(root: Path, skill_id: str, *, body: str = "body", scope: str = "all") -> Path:
    skill_dir = root / skill_id
    (skill_dir / "references").mkdir(parents=True)
    metadata = "metadata:\n  determinflow.scope: workflow\n" if scope == "workflow" else ""
    (skill_dir / "SKILL.md").write_text(
        (
            f"---\nname: {skill_id}\ndescription: {skill_id} description\n"
            f"{metadata}---\n\n{body}\n"
        ),
        encoding="utf-8",
    )
    (skill_dir / "references" / "notes.md").write_text("notes-body", encoding="utf-8")
    return skill_dir


def _manager(tmp_path: Path) -> SkillManager:
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    _write_skill(skills_root, "shared-guide")
    _write_skill(skills_root, "library-guide")
    _write_skill(skills_root, "coder-guide")
    _write_skill(skills_root, "writer-guide")
    _write_skill(skills_root, "disabled-guide")
    _write_skill(skills_root, "workflow-guide", scope="workflow")
    config = SkillConfigManager(tmp_path / "skills_config.json")
    manager = SkillManager(skills_root, config_manager=config)
    config.set_agent_types("coder-guide", ["coder"])
    config.set_agent_types("writer-guide", ["writer"])
    config.set_enabled("disabled-guide", False)
    config.set_skill_group_ids("shared-guide", ["default"])
    config.set_skill_group_ids("library-guide", ["library"])
    config.set_skill_group_ids("coder-guide", ["coding"])
    config.set_skill_group_ids("writer-guide", ["writing"])
    config.set_skill_group_ids("disabled-guide", ["default"])
    config.set_skill_group_ids("workflow-guide", ["default"])
    manager.reload()
    return manager


def _bind(*, agent_type: str, runtime_scope: str, **extra) -> None:
    set_session_context(
        session_id="sess-1",
        agent_type=agent_type,
        runtime_scope=runtime_scope,
        **extra,
    )


def _tool(manager: SkillManager):
    return create_get_skills_tool(manager)


@pytest.fixture(autouse=True)
def _reset_session_context():
    set_session_context()
    yield
    set_session_context()


@pytest.fixture
def definitions(monkeypatch: pytest.MonkeyPatch):
    catalog = {
        "main": AgentDefinition(
            agent_type="main",
            description="main",
            visible_skill_group_ids=["default"],
        ),
        "coder": AgentDefinition(
            agent_type="coder",
            description="coder",
            visible_skill_group_ids=["coding", "default"],
            include_skills=False,
        ),
        "writer": AgentDefinition(
            agent_type="writer",
            description="writer",
            visible_skill_group_ids=["writing"],
        ),
        "open-agent": AgentDefinition(
            agent_type="open-agent",
            description="open",
            visible_skill_group_ids=None,
        ),
        "blind-agent": AgentDefinition(
            agent_type="blind-agent",
            description="blind",
            visible_skill_group_ids=[],
        ),
        "plugin-page-assistant": AgentDefinition(
            agent_type="plugin-page-assistant",
            description="plugin",
            visible_skill_group_ids=["default"],
        ),
    }
    monkeypatch.setattr(
        "src.agent.definition.get_agent_definition",
        lambda agent_type: catalog.get(agent_type),
    )
    return catalog


def test_calling_identity_requires_agent_type_and_runtime_scope():
    assert get_calling_agent_identity() is None
    set_session_context(agent_type="main")
    assert get_calling_agent_identity() is None
    set_session_context(agent_type="main", runtime_scope="task")
    assert get_calling_agent_identity() is None
    set_session_context(agent_type="  ", runtime_scope="interactive")
    assert get_calling_agent_identity() is None
    set_session_context(agent_type="main", runtime_scope="interactive")
    assert get_calling_agent_identity() == ("main", "interactive")
    set_session_context(agent_type=" writer ", runtime_scope="workflow")
    assert get_calling_agent_identity() == ("writer", "workflow")


def test_get_skills_schema_rejects_model_supplied_identity(tmp_path: Path, definitions):
    tool = _tool(_manager(tmp_path))
    fields = set(tool.args_schema.model_fields)
    assert fields == {"skill_id", "resource_path"}
    parsed = tool.args_schema.model_validate(
        {
            "skill_id": "shared-guide",
            "agent_type": "open-agent",
            "visible_skill_group_ids": ["writing"],
            "runtime_scope": "workflow",
        }
    )
    assert parsed.model_dump() == {"skill_id": "shared-guide", "resource_path": None}


@pytest.mark.parametrize("runtime_scope", [None, False, [], {}, 42])
def test_malformed_runtime_scope_fails_closed(runtime_scope, tmp_path, definitions):
    set_session_context(agent_type="main", runtime_scope=runtime_scope)
    assert get_calling_agent_identity() is None
    tool = _tool(_manager(tmp_path))
    assert tool.func() == _SKILLS_ACCESS_DENIED
    assert tool.func(skill_id="shared-guide") == _SKILLS_ACCESS_DENIED


def test_concurrent_tool_calls_keep_separate_agent_visibility(tmp_path, definitions):
    tool = _tool(_manager(tmp_path))

    async def invoke_as(agent_type):
        _bind(agent_type=agent_type, runtime_scope="interactive")
        await asyncio.sleep(0)
        return await tool.ainvoke({})

    async def scenario():
        return await asyncio.gather(invoke_as("coder"), invoke_as("writer"))

    coder, writer = asyncio.run(scenario())
    assert "`coder-guide`" in coder and "`writer-guide`" not in coder
    assert "`writer-guide`" in writer and "`coder-guide`" not in writer


def test_missing_or_unknown_identity_fails_closed(tmp_path: Path, definitions):
    tool = _tool(_manager(tmp_path))
    assert tool.func() == _SKILLS_ACCESS_DENIED
    _bind(agent_type="ghost", runtime_scope="interactive")
    assert tool.func() == _SKILLS_ACCESS_DENIED
    assert "shared-guide" not in tool.func()
    _bind(agent_type="main", runtime_scope="interactive")
    listed = tool.func()
    assert listed != _SKILLS_ACCESS_DENIED
    assert "**ID**: `shared-guide`" in listed


def test_main_interactive_filters_enabled_groups_and_workflow_only(
    tmp_path: Path, definitions
):
    manager = _manager(tmp_path)
    tool = _tool(manager)
    _bind(agent_type="main", runtime_scope="interactive", session_type="main")
    listed = tool.func()
    assert "**ID**: `shared-guide`" in listed
    assert "`coder-guide`" not in listed
    assert "`writer-guide`" not in listed
    assert "`library-guide`" not in listed
    assert "`disabled-guide`" not in listed
    assert "`workflow-guide`" not in listed
    for hidden_id in ("coder-guide", "disabled-guide", "workflow-guide", "library-guide"):
        result = tool.func(skill_id=hidden_id)
        assert result == _skill_not_found_message(hidden_id)
        assert "无权" not in result
        assert "不可见" not in result
    assert tool.func(
        skill_id="coder-guide", resource_path="references/notes.md"
    ) == _skill_not_found_message("coder-guide")
    assert tool.func(skill_id="missing-guide") == _skill_not_found_message("missing-guide")
    missing = json.loads(tool.func(skill_id="missing-guide"))
    assert missing["ok"] is False
    assert (missing["error"]["code"], missing["error"]["reason"], missing["error"]["retry"]) == (
        "not_found", "skill_not_found", "fix_arguments")
    content = tool.func(skill_id="shared-guide")
    assert content.startswith('<skill_content name="shared-guide">')
    assert "body" in content
    assert "<file>references/notes.md</file>" in content
    assert tool.func(skill_id="shared-guide", resource_path="references/notes.md") == "notes-body"


def test_custom_agent_and_include_skills_do_not_control_get_skills(
    tmp_path: Path, definitions
):
    tool = _tool(_manager(tmp_path))
    _bind(agent_type="coder", runtime_scope="interactive")
    listed = tool.func()
    assert "**ID**: `shared-guide`" in listed
    assert "**ID**: `coder-guide`" in listed
    assert "`library-guide`" not in listed
    assert "`writer-guide`" not in listed
    assert "body" in tool.func(skill_id="coder-guide")


def test_null_group_does_not_restrict_empty_group_hides_all(tmp_path: Path, definitions):
    tool = _tool(_manager(tmp_path))
    _bind(agent_type="open-agent", runtime_scope="interactive")
    listed = tool.func()
    assert "**ID**: `shared-guide`" in listed
    assert "**ID**: `library-guide`" in listed
    assert "**ID**: `coder-guide`" not in listed
    _bind(agent_type="blind-agent", runtime_scope="interactive")
    assert tool.func() == "当前没有可用的 skills。"
    assert tool.func(skill_id="shared-guide") == _skill_not_found_message("shared-guide")
    assert tool.func(skill_id="missing-guide") == _skill_not_found_message("missing-guide")


def test_workflow_node_sees_workflow_only_interactive_plugin_agent_does_not(
    tmp_path: Path, definitions
):
    tool = _tool(_manager(tmp_path))
    _bind(
        agent_type="main",
        runtime_scope="workflow",
        session_type="sub",
        workflow_id="wf-1",
    )
    listed = tool.func()
    assert "**ID**: `workflow-guide`" in listed
    assert "body" in tool.func(skill_id="workflow-guide")

    _bind(agent_type="coder", runtime_scope="workflow", session_type="sub")
    coder_listed = tool.func()
    assert "**ID**: `workflow-guide`" in coder_listed
    assert "**ID**: `coder-guide`" in coder_listed
    assert "`writer-guide`" not in coder_listed

    _bind(
        agent_type="plugin-page-assistant",
        runtime_scope="interactive",
        session_type="sub",
        workflow_id="stale-wf",
    )
    plugin_listed = tool.func()
    assert "**ID**: `shared-guide`" in plugin_listed
    assert "`workflow-guide`" not in plugin_listed
    assert tool.func(skill_id="workflow-guide") == _skill_not_found_message(
        "workflow-guide"
    )
    assert tool.func(skill_id="missing-guide") == _skill_not_found_message(
        "missing-guide"
    )


def test_runtime_scope_not_inferred_from_session_type_or_workflow_id(
    tmp_path: Path, definitions
):
    tool = _tool(_manager(tmp_path))
    _bind(
        agent_type="main",
        runtime_scope="interactive",
        session_type="sub",
        workflow_id="wf-1",
        on_node_complete=lambda: None,
    )
    listed = tool.func()
    assert "`workflow-guide`" not in listed


def test_admin_summary_still_lists_hidden_skills(tmp_path: Path, definitions):
    manager = _manager(tmp_path)
    tool = _tool(manager)
    _bind(agent_type="main", runtime_scope="interactive")
    summary_ids = {item["id"] for item in manager.get_skills_summary()}
    assert summary_ids >= {
        "shared-guide",
        "coder-guide",
        "disabled-guide",
        "workflow-guide",
    }
    listed = tool.func()
    assert "`disabled-guide`" not in listed
    assert "`coder-guide`" not in listed


def test_resource_path_rejects_traversal_and_symlink_escape(tmp_path: Path, definitions):
    manager = _manager(tmp_path)
    tool = _tool(manager)
    secret = tmp_path / "secret.txt"
    secret.write_text("secret-content", encoding="utf-8")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "leaked.txt").write_text("leaked-content", encoding="utf-8")
    skill_dir = tmp_path / "skills" / "shared-guide"
    (skill_dir / "references" / "escape.md").symlink_to(secret)
    (skill_dir / "references" / "out").symlink_to(outside_dir, target_is_directory=True)

    _bind(agent_type="main", runtime_scope="interactive")
    missing_resource = json.loads(tool.func(
        skill_id="shared-guide", resource_path="references/missing.md"
    ))
    assert missing_resource["ok"] is False
    error = missing_resource["error"]
    assert (error["code"], error["reason"], error["retry"]) == (
        "not_found", "skill_resource_not_found", "fix_arguments")
    assert error["state"] == {"resources": ["references/notes.md"]}

    for path in (
        "../secret.txt",
        str(secret),
        "references/escape.md",
        "references/out/leaked.txt",
        "references/../../secret.txt",
    ):
        result = tool.func(skill_id="shared-guide", resource_path=path)
        assert json.loads(result)["error"]["reason"] == "skill_resource_not_found"
        assert "secret-content" not in result
        assert "leaked-content" not in result

    content = tool.func(skill_id="shared-guide")
    assert "escape.md" not in content
    assert "leaked.txt" not in content
    assert "<file>references/notes.md</file>" in content
    assert manager.get_skill_file("shared-guide", "references/notes.md") == "notes-body"
    assert manager.get_skill_file("shared-guide", "references/escape.md") is None
    assert manager.get_skill_file("shared-guide", "../secret.txt") is None


def test_session_context_min_contract_includes_runtime_scope():
    old = get_session_context()
    assert isinstance(old, dict)
    set_session_context(
        session_id="s",
        agent_type="main",
        runtime_scope="interactive",
        workspace_path="",
        parent_id=None,
        on_node_complete=None,
    )
    ctx = get_session_context()
    assert ctx["agent_type"] == "main"
    assert ctx["runtime_scope"] == "interactive"


def test_visible_skill_keeps_existing_in_directory_resource_reads(tmp_path, definitions):
    manager = _manager(tmp_path)
    skill_dir = tmp_path / "skills" / "shared-guide"
    (skill_dir / "guide.md").write_text("local-guide", encoding="utf-8")
    (skill_dir / "references" / "alias.md").symlink_to(skill_dir / "guide.md")
    _bind(agent_type="main", runtime_scope="interactive")
    tool = _tool(manager)
    assert "name: shared-guide" in tool.func(skill_id="shared-guide", resource_path="SKILL.md")
    assert tool.func(skill_id="shared-guide", resource_path="guide.md") == "local-guide"
    assert tool.func(skill_id="shared-guide", resource_path="references/alias.md") == "local-guide"
    assert "references/alias.md" in tool.func(skill_id="shared-guide")


# --- Merged from test_plugin_skill_visibility_projection.py ---
"""Plugin resource projection must preserve runtime Skill visibility semantics."""


import json
from pathlib import Path

import pytest

from src.agent.definition import AgentDefinition
from src.extension_api import ExtensionManifest
from src.extension_api.registrar import OwnedPath
from src.extension_host.resource_ids import ResourceIdResolver
from src.extension_host.resource_preparation import prepare_plugin_resources
from src.extension_host.resources import LayeredJsonConfig
from src.session.context import set_session_context
from src.skills.config_manager import SkillConfigManager
from src.skills.manager import SkillManager
from src.skills.tools import create_get_skills_tool


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


# Cover omitted, null and empty visibility, cross-group denial, and allows in
# both runtime scopes.
@pytest.mark.parametrize("groups,runtime_scope", [
    ('omitted', 'interactive'),
    (None, 'workflow'),
    ([], 'interactive'),
    (['writers'], 'interactive'),
    (['writers'], 'workflow'),
    (['other'], 'workflow'),
])
def test_projected_visibility_controls_list_body_and_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, groups, runtime_scope: str,
) -> None:
    resources = tmp_path / "plugin" / "resources"
    agent = {"description": "writer"}
    if groups != "omitted":
        agent.update(visible_skill_group_ids=groups, visible_rule_group_ids=groups)
    _json(resources / "agents.json", {"agents": {"writer": agent}})
    configs = {
        "craft": {"agent_types": ["writer"], "enabled": True},
        "disabled": {"agent_types": ["writer"], "enabled": False},
        "workflow": {"agent_types": ["writer"], "workflow_only": True},
        "unrelated": {"agent_types": ["main"], "enabled": True},
    }
    _json(resources / "skills.json", {
        "skills": {key: {"group_ids": ["writers"]} for key in configs},
        "skill_configs": configs,
        "groups": [{"id": "writers", "name": "Writers", "skill_ids": list(configs)},
                   {"id": "other", "name": "Other", "skill_ids": []}],
    })
    _json(resources / "rules.json", {"groups": [{"id": "writers"}, {"id": "other"}]})
    for key in configs:
        bundle = resources / "skill-bundles" / key
        (bundle / "references").mkdir(parents=True)
        (bundle / "SKILL.md").write_text(
            f"---\nname: {key}\ndescription: {key}\n---\n{key}-body\n",
            encoding="utf-8",
        )
        (bundle / "references" / "notes.md").write_text(f"{key}-reference", encoding="utf-8")
    paths = {kind: [OwnedPath("demo", resources / f"{kind}.json")]
             for kind in ("agents", "skills", "rules")}
    paths["skill_bundles"] = [OwnedPath("demo", resources / "skill-bundles")]
    prepared = prepare_plugin_resources(
        ExtensionManifest(extension_id="demo", name="Demo", version="1.0.0", resource_prefix="demo"),
        paths, runtime_root=tmp_path / "runtime", resolver=ResourceIdResolver(), revision="test",
    )
    projected = json.loads(prepared.paths["agents"][0].path.read_text())["agents"]["demo-writer"]
    for field in ("visible_skill_group_ids", "visible_rule_group_ids"):
        if groups == "omitted":
            assert field not in projected
        else:
            expected = [f"demo-{group}" for group in groups] if isinstance(groups, list) else None
            assert projected[field] == expected
    definition = AgentDefinition(agent_type="demo-writer", **projected)
    monkeypatch.setattr("src.agent.definition.get_agent_definition", lambda _: definition)
    base = tmp_path / "skills_config.json"
    _json(base, {"skills": {}, "skill_configs": {}, "groups": []})
    store = LayeredJsonConfig(base, prepared.paths["skills"],
                              dict_sections=("skills", "skill_configs"), list_sections=("groups",))
    manager = SkillManager(tmp_path / "user-skills", SkillConfigManager(base, config_store=store),
                           resource_roots=prepared.paths["skill_bundles"])
    tool = create_get_skills_tool(manager)
    set_session_context(session_id="projection-test", agent_type="demo-writer", runtime_scope=runtime_scope)
    try:
        listed = tool.func()
        group_visible = groups in ("omitted", None, ["writers"])
        for key in configs:
            visible = group_visible and (key == "craft" or (key == "workflow" and runtime_scope == "workflow"))
            assert (f"`demo-{key}`" in listed) is visible
            body = tool.func(skill_id=f"demo-{key}")
            resource = tool.func(skill_id=f"demo-{key}", resource_path="references/notes.md")
            assert (f"{key}-body" in body) is visible
            assert (resource == f"{key}-reference") is visible
    finally:
        set_session_context()
