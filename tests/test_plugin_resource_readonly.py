"""Installed plugin definitions stay authoritative after runtime saves."""

import copy
import fcntl
import json
import logging
import os
import stat
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.agent.definition as agent_definitions
from src.agent.config_manager import AgentConfigManager
from src.extension_api.registrar import OwnedPath
from src.extension_host.resources import LayeredJsonConfig, ResourceReadOnlyError
from src.resources.layered_json import preview_override_migrations
from src.prompts.manager import PromptManager
from src.rules.config_manager import RuleConfigManager
from src.rules.manager import RuleManager
from src.skills.config_manager import SkillConfigManager
from src.skills.manager import SkillManager
from src.skills.tools import create_skill_group_manage_tool
from src.rules.tools import create_rule_group_manage_tool
from src.web.api_routes import router
from src.web.resource_routes import router as inspection_router
from src.web.workflow_routes import router as workflow_router


SCHEMAS = {
    "agents": (("agents",), ()),
    "prompts": (("agents",), ()),
    "skills": (("skills", "skill_configs"), ("groups",)),
    "rules": (("rules", "rule_configs"), ("groups",)),
    "preset_phrases": ((), ("phrases",)),
}


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _store(tmp_path, resource_type, plugin, base=None, **kwargs):
    base_file = tmp_path / "config" / f"{resource_type}_config.json"
    layer = tmp_path / "plugin" / f"{resource_type}.json"
    _write(base_file, base or {})
    _write(layer, plugin)
    dict_sections, list_sections = SCHEMAS[resource_type]
    store = LayeredJsonConfig(
        base_file, [OwnedPath("demo", layer)], dict_sections=dict_sections,
        list_sections=list_sections, resource_type=resource_type, **kwargs,
    )
    return store, layer


def test_model_fields_merge_without_freezing_plugin_upgrade_and_reset(tmp_path):
    default = {"model": "provider:default", "model_params": {"temperature": 0.5},
               "tools": ["read"], "max_turns": 10}
    store, layer = _store(tmp_path, "agents", {"agents": {"demo.writer": default}},
                          {"agents": {"main": {"model": "core"}}})
    resolved = store.load()
    resolved["agents"]["demo.writer"].update({
        "model": "provider:custom", "model_params": {"reasoning_effort": "high"},
        "tools": ["stale-tool"], "include_rules": False,
    })
    resolved["agents"]["main"].update({"model": "local:new", "tools": ["custom"]})
    store.save(resolved)
    assert json.loads(store.override_file.read_text()) == {
        "schema_version": 2, "extensions": {"demo": {"values": {"agents": {
            "demo.writer": {"model": "provider:custom", "model_params": {"reasoning_effort": "high"}},
        }}}},
    }
    upgraded = {**default, "tools": ["read", "write"], "max_turns": 100, "new_field": True}
    _write(layer, {"agents": {"demo.writer": upgraded}})
    assert store.load()["agents"]["demo.writer"] == {
        **upgraded, "model": "provider:custom", "model_params": {"reasoning_effort": "high"},
    }
    assert json.loads(store.base_file.read_text())["agents"] == {
        "main": {"model": "local:new", "tools": ["custom"]},
    }
    resolved = store.load()
    resolved["agents"]["demo.writer"].update({"model": default["model"], "model_params": default["model_params"]})
    store.save(resolved)
    assert json.loads(store.override_file.read_text())["extensions"] == {}
    assert store.load()["agents"]["demo.writer"] == upgraded


@pytest.mark.parametrize("resource_type", ["skills", "rules"])
def test_automatic_defaults_and_bulk_omission_never_write_plugin_copies(tmp_path, resource_type):
    section = resource_type
    runtime_section = f"{resource_type[:-1]}_configs"
    store, _ = _store(tmp_path, resource_type, {section: {"demo-item": {}}})
    resolved = store.load()
    resolved[section]["demo-item"]["group_ids"] = ["default"]
    resolved[runtime_section] = {"demo-item": {"enabled": True, "priority": 50}}
    store.save(resolved)
    assert json.loads(store.base_file.read_text())[section] == {}
    assert json.loads(store.base_file.read_text())[runtime_section] == {}
    assert not store.override_file.exists()
    store.save({})
    assert store.load()[section]["demo-item"] == {}


@pytest.mark.parametrize("resource_type,declared_runtime", [
    ("skills", False), ("skills", True), ("rules", False), ("rules", True),
])
def test_plugin_ownership_cleans_base_entries_in_both_paired_sections(tmp_path, resource_type, declared_runtime):
    runtime = f"{resource_type[:-1]}_configs"
    declared = runtime if declared_runtime else resource_type
    opposite = resource_type if declared_runtime else runtime
    defaults = {"enabled": True} if declared_runtime else {"group_ids": []}
    legacy = {"agent_types": ["private-agent"], "priority": 1, "enabled": False}
    base = {resource_type: {}, runtime: {}, "groups": [{"id": "default", "name": "Default"}]}
    base[opposite]["demo-item"] = legacy
    base[resource_type]["mine"] = {"group_ids": ["default"]}
    base[runtime]["mine"] = ({"enabled": False, "priority": 50, "auto_inject": False, "agent_types": []}
                             if resource_type == "skills" else {"enabled": False, "workflow_only": False})
    store, layer = _store(tmp_path, resource_type, {declared: {"demo-item": defaults}}, base)
    _write(store.override_file, {"extensions": {}})
    original_base = store.base_file.read_bytes()
    original_override = store.override_file.read_bytes()
    original_layer = layer.read_bytes()
    preview = store.preview_migration()
    assert store.base_file.read_bytes() == original_base
    assert store.override_file.read_bytes() == original_override
    assert preview == [{
        "source": "base_config", "resource_type": resource_type, "resource_id": "demo-item",
        "retained_fields": [], "discarded_fields": [
            {"field": f"{opposite}.agent_types", "differs_from_default": True},
            {"field": f"{opposite}.enabled", "differs_from_default": True},
            {"field": f"{opposite}.priority", "differs_from_default": True},
        ],
    }]
    assert "private-agent" not in json.dumps(preview)
    cls = SkillConfigManager if resource_type == "skills" else RuleConfigManager
    manager = cls(store.base_file, config_store=store)
    assert manager.sync_with_directory(["demo-item", "mine"])
    assert manager.get_agent_types("demo-item") == []
    if resource_type == "skills":
        assert manager.get_enabled("demo-item") is True
        assert manager.get_priority("demo-item") is None  # Core Skill priority remains the model default, 50.
    else:
        assert manager.get_rule_configs()["demo-item"].get("enabled", True) is True
        assert manager.get_workflow_only("demo-item") in {None, False}
    persisted = json.loads(store.base_file.read_text())
    assert all("demo-item" not in persisted[section] for section in (resource_type, runtime))
    assert persisted[runtime]["mine"] == base[runtime]["mine"]
    assert layer.read_bytes() == original_layer
    if resource_type == "skills":
        bundle = tmp_path / "bundle" / "demo-item"
        bundle.mkdir(parents=True)
        (bundle / "SKILL.md").write_text("---\nname: demo-item\ndescription: Plugin skill\n---\nContent\n", encoding="utf-8")
        skills = SkillManager(tmp_path / "local", manager, resource_roots=[OwnedPath("demo", bundle.parent)])
        skill = skills.get_skill("demo-item")
        assert skill.enabled is True
        assert skill.priority == 50
        assert skill.agent_types == []
    base_backup, = store.base_file.parent.glob(f"{store.base_file.name}.bak-*")
    override_backup, = store.override_file.parent.glob(f"{store.override_file.name}.bak-*")
    assert base_backup.read_bytes() == original_base
    assert override_backup.read_bytes() == original_override
    assert base_backup.name.split(".bak-")[1] == override_backup.name.split(".bak-")[1]
    assert stat.S_IMODE(base_backup.stat().st_mode) == 0o600
    assert stat.S_IMODE(override_backup.stat().st_mode) == 0o600
    store.load()
    assert len(list(store.base_file.parent.glob("*.bak-*"))) == 1
    assert len(list(store.override_file.parent.glob("*.bak-*"))) == 1
    # An already-versioned override file must not let later base leftovers leak,
    # including an exact-section collision or an inactive plugin.
    for section in (resource_type, runtime):
        persisted[section]["demo-item"] = {"enabled": False, "agent_types": ["private-agent"]}
    _write(store.base_file, persisted)
    store.owner_enabled = lambda _: False
    resolved = store.load()
    assert all("demo-item" not in resolved[section] for section in (resource_type, runtime))
    assert all("demo-item" not in json.loads(store.base_file.read_text())[section]
               for section in (resource_type, runtime))


def test_migration_and_saves_keep_file_modes_and_private_backups(tmp_path):
    previous_umask = os.umask(0o022)
    try:
        store, _ = _store(tmp_path, "agents", {"agents": {"demo.writer": {"model": "default"}}})
        _write(store.override_file, {"extensions": {"demo": {"values": {"agents": {
            "demo.writer": {"model": "custom", "tools": ["old"]},
        }}}}})
        store.base_file.chmod(0o640)
        store.override_file.chmod(0o600)
        resolved = store.load()
        assert stat.S_IMODE(store.override_file.stat().st_mode) == 0o600
        assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in store.override_file.parent.glob("*.bak-*"))
        store.save(resolved)
        assert stat.S_IMODE(store.base_file.stat().st_mode) == 0o640
        assert stat.S_IMODE(store.override_file.stat().st_mode) == 0o600
        store.override_file.unlink()
        store.save(resolved)
        assert stat.S_IMODE(store.override_file.stat().st_mode) == 0o600
    finally:
        os.umask(previous_umask)


def test_first_migration_serializes_two_loaders_and_rechecks_version(tmp_path, monkeypatch):
    store, layer = _store(tmp_path, "agents", {"agents": {"demo.writer": {"model": "default"}}})
    _write(store.override_file, {"extensions": {"demo": {"values": {"agents": {
        "demo.writer": {"model": "custom", "tools": ["old"]},
    }}}}})
    original = store.override_file.read_bytes()
    ready = threading.Event()
    release = threading.Event()
    second_lock_attempt = threading.Event()
    local = threading.local()
    real_replace = os.replace
    real_flock = fcntl.flock

    def controlled_replace(source, target):
        if target == store.override_file and getattr(local, "name", "") == "first":
            ready.set()
            assert release.wait(5), "first writer was not released"
        return real_replace(source, target)

    def observed_flock(fd, operation):
        if operation == fcntl.LOCK_EX and getattr(local, "name", "") == "second":
            second_lock_attempt.set()
        return real_flock(fd, operation)

    def load(name):
        local.name = name
        other = LayeredJsonConfig(store.base_file, [OwnedPath("demo", layer)], dict_sections=("agents",),
                                  override_file=store.override_file, resource_type="agents")
        return other.load()

    monkeypatch.setattr(os, "replace", controlled_replace)
    monkeypatch.setattr(fcntl, "flock", observed_flock)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(load, "first")
        try:
            assert ready.wait(5), "first loader never reached replacement"
            second = executor.submit(load, "second")
            assert second_lock_attempt.wait(5), "second loader did not acquire the migration lock"
        finally:
            release.set()
        assert first.result(timeout=5) == second.result(timeout=5)
    backups = list(store.override_file.parent.glob("*.bak-*"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == original
    assert json.loads(store.override_file.read_text()) == {
        "schema_version": 2, "extensions": {"demo": {"values": {"agents": {"demo.writer": {"model": "custom"}}}}},
    }


def test_atomic_writers_use_separate_temporary_files(tmp_path, monkeypatch):
    target = tmp_path / "shared.json"
    barrier = threading.Barrier(2)
    paths = []
    real_replace = os.replace

    def simultaneous_replace(source, destination):
        paths.append(str(source))
        barrier.wait(timeout=5)
        return real_replace(source, destination)

    monkeypatch.setattr(os, "replace", simultaneous_replace)
    with ThreadPoolExecutor(max_workers=2) as executor:
        writers = [executor.submit(LayeredJsonConfig._atomic_write, target, {"writer": index}) for index in range(2)]
        for writer in writers:
            writer.result(timeout=5)
    assert len(set(paths)) == 2
    assert json.loads(target.read_text()) in ({"writer": 0}, {"writer": 1})
    assert sorted(path.name for path in tmp_path.iterdir()) == ["shared.json"]


@pytest.mark.parametrize("resource_type,plugin,section,item_id,fields", [
    ("agents", {"agents": {"demo-item": {"model": "default"}}}, "agents", "demo-item", {"model": "custom", "tools": ["secret-value"]}),
    ("prompts", {"agents": {"demo-item": {"sections": []}}}, "agents", "demo-item", {"model": "custom", "sections": ["secret-value"]}),
    ("skills", {"skill_configs": {"demo-item": {}}}, "skill_configs", "demo-item", {"enabled": False, "priority": 90}),
    ("rules", {"rules": {"demo-item": {}}}, "rules", "demo-item", {"group_ids": ["secret-value"]}),
    ("preset_phrases", {"phrases": [{"id": "demo-item", "content": "original"}]}, "phrases", "demo-item", {"id": "demo-item", "content": "secret-value"}),
])
def test_legacy_migration_backs_up_once_and_discards_non_model_fields(
    tmp_path, caplog, resource_type, plugin, section, item_id, fields,
):
    store, _ = _store(tmp_path, resource_type, plugin)
    old = {"extensions": {"demo": {"values": {section: {item_id: fields}}, "deleted": {section: [item_id]}},
                          "missing": {"values": {section: {"missing-item": {"model": "secret-value"}}}}}}
    _write(store.override_file, old)
    original = store.override_file.read_bytes()
    store.validate_sources()
    assert store.override_file.read_bytes() == original
    assert not list(store.override_file.parent.glob("*.bak-*"))
    with caplog.at_level(logging.INFO, logger="src.extension_host.resources"):
        result = store.load()
    backups = list(store.override_file.parent.glob(f"{store.override_file.name}.bak-*"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == original
    assert "secret-value" not in caplog.text
    assert caplog.records
    assert all(f"resource_type={resource_type}" in record.message for record in caplog.records)
    migrated = json.loads(store.override_file.read_text())
    if resource_type == "agents":
        assert migrated["extensions"] == {"demo": {"values": {"agents": {item_id: {"model": "custom"}}}}}
        assert result["agents"][item_id] == {"model": "custom"}
    else:
        assert migrated == {"schema_version": 2, "extensions": {}}
        if resource_type == "preset_phrases":
            assert result["phrases"][0]["content"] == "original"
    store.load()
    assert list(store.override_file.parent.glob(f"{store.override_file.name}.bak-*")) == backups


def test_migration_retains_only_inactive_model_differences(tmp_path):
    active = set()
    store, _ = _store(tmp_path, "agents", {"agents": {"demo.writer": {"model": "default", "model_params": {}}}},
                      owner_enabled=lambda owner: owner in active)
    _write(store.override_file, {"extensions": {"demo": {"values": {"agents": {"demo.writer": {
        "model": "custom", "model_params": {}, "tools": ["old"],
    }}}}}})
    assert "demo.writer" not in store.load().get("agents", {})
    store.save({"agents": {"main": {"model": "new"}}})
    assert json.loads(store.override_file.read_text())["extensions"]["demo"]["values"]["agents"] == {
        "demo.writer": {"model": "custom"},
    }
    active.add("demo")
    assert store.load()["agents"]["demo.writer"] == {"model": "custom", "model_params": {}}


def test_failed_migration_replace_leaves_original_and_backup(tmp_path, monkeypatch):
    store, _ = _store(tmp_path, "agents", {"agents": {"demo.writer": {"model": "default"}}})
    _write(store.override_file, {"extensions": {"demo": {"values": {"agents": {"demo.writer": {"tools": []}}}}}})
    original = store.override_file.read_bytes()

    def fail_write(*args):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(store, "_atomic_write", fail_write)
    with pytest.raises(OSError, match="simulated"):
        store.load()
    assert store.override_file.read_bytes() == original
    assert next(store.override_file.parent.glob("*.bak-*")).read_bytes() == original


def test_base_cleanup_backs_up_both_files_before_first_replacement(tmp_path, monkeypatch):
    store, _ = _store(tmp_path, "skills", {"skills": {"demo.skill": {}}}, {
        "skills": {}, "skill_configs": {"demo.skill": {"enabled": False}},
    })
    _write(store.override_file, {"extensions": {}})
    originals = {path: path.read_bytes() for path in (store.base_file, store.override_file)}

    def fail_write(path, data):
        assert path == store.base_file
        for original, content in originals.items():
            backup, = original.parent.glob(f"{original.name}.bak-*")
            assert backup.read_bytes() == content
        raise OSError("simulated base replacement failure")

    monkeypatch.setattr(store, "_atomic_write", fail_write)
    with pytest.raises(OSError, match="base replacement"):
        store.load()
    assert all(path.read_bytes() == content for path, content in originals.items())


def test_migration_preview_reports_only_field_decisions_without_writes(tmp_path):
    agents, _ = _store(tmp_path, "agents", {"agents": {"demo.writer": {
        "model": "default", "model_params": None, "tools": ["read"], "max_turns": 100,
    }}}, owner_enabled=lambda _: False)
    skills, _ = _store(tmp_path, "skills", {"skill_configs": {"demo.skill": {"enabled": True}}})
    _write(agents.override_file, {"extensions": {"demo": {"values": {"agents": {
        "demo.writer": {"model": "private-model", "model_params": None, "tools": ["read"], "max_turns": 10,
                        "extension_options": {"api_key": "private-key"}},
        "gone": {"model": "private-model"},
    }}, "deleted": {"agents": ["demo.writer"]}}}})
    _write(skills.override_file, {"extensions": {"demo": {"values": {
        "skill_configs": {"demo.skill": {"enabled": False}},
    }}}})

    def snapshot():
        return {str(path.relative_to(tmp_path)): (path.stat().st_mtime_ns, path.read_bytes())
                for path in tmp_path.rglob("*") if path.is_file()}

    before = snapshot()
    report = preview_override_migrations([agents, skills])
    assert snapshot() == before
    assert len(report) == 4
    assert all(set(row) == {"source", "resource_type", "resource_id", "retained_fields", "discarded_fields"} for row in report)
    assert "private-model" not in json.dumps(report)
    assert "private-key" not in json.dumps(report)
    assert report[0] == {
        "source": "extension_overrides",
        "resource_type": "agents", "resource_id": "demo.writer", "retained_fields": ["agents.model"],
        "discarded_fields": [
            {"field": "agents.extension_options", "differs_from_default": True},
            {"field": "agents.max_turns", "differs_from_default": True},
            {"field": "agents.model_params", "differs_from_default": False},
            {"field": "agents.tools", "differs_from_default": False},
        ],
    }
    assert report[1]["discarded_fields"] == [{"field": "agents.model", "differs_from_default": None}]
    assert report[2]["discarded_fields"] == [{"field": "agents.deleted", "differs_from_default": True}]
    assert report[3]["discarded_fields"] == [{"field": "skill_configs.enabled", "differs_from_default": True}]
    agents.load()
    skills.load()
    migrated = json.loads(agents.override_file.read_text())["extensions"]["demo"]["values"]["agents"]["demo.writer"]
    assert [f"agents.{field}" for field in migrated] == report[0]["retained_fields"]
    assert json.loads(skills.override_file.read_text())["extensions"] == {}


def test_migration_preview_does_not_create_missing_directories(tmp_path):
    store = LayeredJsonConfig(tmp_path / "missing" / "agents_config.json", dict_sections=("agents",))
    assert preview_override_migrations([store]) == []
    assert not list(tmp_path.iterdir())


def test_preview_entry_import_does_not_initialize_host_or_runtime_config(tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for kind in ("CONFIG", "DATA", "LOGS"):
        env[f"DETERMINFLOW_{kind}_DIR"] = str(tmp_path / kind.lower())
    code = """
import sys
from pathlib import Path
from src.resources.layered_json import LayeredJsonConfig, preview_override_migrations
assert "src.extension_host" not in sys.modules
assert "src.config" not in sys.modules
store = LayeredJsonConfig(Path(sys.argv[1]) / "agents_config.json", dict_sections=("agents",))
assert preview_override_migrations([store]) == []
"""
    result = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)],
                            env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert not list(tmp_path.iterdir())


@pytest.fixture
def resources(tmp_path, monkeypatch):
    stores = {}
    stores["agents"], _ = _store(tmp_path, "agents", {"agents": {"demo.writer": {
        "model": "provider:default", "model_params": {"temperature": 0.5}, "tools": ["read"], "max_turns": 10,
    }}}, {"agents": {"main": {"model": "core"}}})
    stores["prompts"], _ = _store(tmp_path, "prompts", {"agents": {"demo.prompt": {
        "sections": [{"name": "role", "content": "original"}], "preambles": {},
    }}}, {"agents": {"main": {"sections": []}}})
    for resource_type, item_id in (("skills", "demo-skill"), ("rules", "demo-rule")):
        runtime = f"{resource_type[:-1]}_configs"
        stores[resource_type], _ = _store(tmp_path, resource_type, {
            resource_type: {item_id: {"group_ids": ["demo-group"]}},
            runtime: {item_id: {"enabled": True}},
            "groups": [{"id": "demo-group", "name": "Plugin group"}],
        })
    stores["preset_phrases"], _ = _store(tmp_path, "preset_phrases", {
        "phrases": [{"id": "demo-phrase", "label": "Original", "content": "Original"}],
    })
    app = FastAPI()
    app.include_router(router)
    app.include_router(workflow_router)
    state = app.state
    state.agent_config_manager = AgentConfigManager(stores["agents"].base_file, config_store=stores["agents"])
    monkeypatch.setattr(agent_definitions, "_agent_config_manager", state.agent_config_manager)
    state.prompt_manager = PromptManager(
        stores["prompts"].base_file, tmp_path / "cache.json", tmp_path / "history.json", config_store=stores["prompts"],
    )
    skill_bundle = tmp_path / "skill-bundle"
    rule_bundle = tmp_path / "rule-bundle"
    for root, item_id, filename in ((skill_bundle, "demo-skill", "SKILL.md"), (rule_bundle, "demo-rule", "RULE.md")):
        path = root / item_id / filename
        path.parent.mkdir(parents=True)
        path.write_text(f"---\nname: {item_id}\ndescription: Plugin resource\n---\nOriginal content\n", encoding="utf-8")
    state.skill_manager = SkillManager(
        tmp_path / "skills", SkillConfigManager(stores["skills"].base_file, config_store=stores["skills"]),
        resource_roots=[OwnedPath("demo", skill_bundle)],
    )
    state.rule_manager = RuleManager(
        tmp_path / "rules", RuleConfigManager(stores["rules"].base_file, config_store=stores["rules"]),
        resource_roots=[OwnedPath("demo", rule_bundle)],
    )
    state.preset_phrases_store = stores["preset_phrases"]
    state.extension_resource_stores = stores
    with TestClient(app) as client:
        yield client, state, stores


def test_portal_model_put_and_get_remain_compatible_and_main_stays_editable(resources):
    client, state, stores = resources
    assert client.put("/api/agent-definitions/demo.writer", json={
        "model": "provider:custom", "model_params": {"temperature": 0.8},
    }).status_code == 200
    agents = {item["agent_type"]: item for item in client.get("/api/agent-definitions").json()["agent_types"]}
    assert agents["demo.writer"]["model"] == "provider:custom"
    assert agents["demo.writer"]["resource_access"] == {
        "owner": "demo", "editable_fields": ["model", "model_params"],
    }
    assert "resource_access" not in agents["main"]
    assert client.put("/api/agent-definitions/main", json={"model": "core:new", "tools": ["write"], "max_turns": 80}).status_code == 200
    assert state.agent_config_manager.get_agent_config("main")["max_turns"] == 80
    assert client.put("/api/agent-definitions/demo.writer", json={"model": "provider:default", "model_params": {"temperature": 0.5}}).status_code == 200
    assert json.loads(stores["agents"].override_file.read_text())["extensions"] == {}


@pytest.mark.parametrize("method,path,payload,field", [
    ("put", "/agent-definitions/demo.writer", {"tools": ["write"], "model": "forbidden"}, "tools"),
    ("put", "/agent-definitions/demo.writer", {"include_skills": False}, "include_skills"),
    ("put", "/agent-definitions/demo.writer/visibility", {"visible_skill_group_ids": []}, "visible_skill_group_ids"),
    ("delete", "/agent-definitions/demo.writer", None, None),
    ("put", "/prompt-sections/role?prompt_type=demo.prompt", {"content": "changed"}, "sections"),
    ("put", "/prompt-sections/template-variables?prompt_type=demo.prompt", {"template_variables": []}, "template_variables"),
])
def test_agent_and_prompt_api_rejections_are_structured_and_atomic(resources, method, path, payload, field):
    _assert_api_rejected(resources, method, path, payload, field)


@pytest.mark.parametrize("method,path,payload,field", [
    ("post", "/skills/demo-skill/toggle?enabled=false", None, "enabled"),
    ("post", "/skills/demo-skill/priority?priority=99", None, "priority"),
    ("post", "/skills/demo-skill/auto-inject?enabled=false", None, "auto_inject"),
    ("post", "/skills/demo-skill/assign", {"agent_types": ["main"]}, "agent_types"),
    ("put", "/skills/demo-skill/groups", {"group_ids": []}, "group_ids"),
    ("post", "/skills/demo-skill/workflow-only?enabled=true", None, "scope_override"),
])
def test_skill_runtime_settings_are_readonly(resources, method, path, payload, field):
    _assert_api_rejected(resources, method, path, payload, field)


# Each case protects a distinct resource write entry: rule assignment/scope/group,
# phrase content/deletion, and group edits/deletion for both configuration types.
# Each row enters a different write handler: rule assignment, execution scope
# and groups, phrase update/delete, and skill/rule group update/delete.
@pytest.mark.parametrize("method,path,payload,field", [
    ("post", "/rules/demo-rule/assign", {"agent_types": ["main"]}, "agent_types"),
    ("post", "/rules/demo-rule/workflow-only?enabled=true", None, "workflow_only"),
    ("put", "/rules/demo-rule/groups", {"group_ids": []}, "group_ids"),
    ("put", "/preset-phrases/demo-phrase", {"content": "changed"}, "content"),
    ("delete", "/preset-phrases/demo-phrase", None, None),
    ("put", "/skills/groups/demo-group", {"name": "changed"}, "name"),
    ("delete", "/skills/groups/demo-group", None, None),
    ("put", "/rules/groups/demo-group", {"description": "changed"}, "description"),
    ("delete", "/rules/groups/demo-group", None, None),
])
def test_other_resource_api_rejections(resources, method, path, payload, field):
    _assert_api_rejected(resources, method, path, payload, field)


@pytest.mark.parametrize("method,path,payload,field", [
    ("put", "/skills/demo-skill", {"content": "changed"}, "content"),
    ("delete", "/skills/demo-skill", None, None),
    ("put", "/rules/demo-rule", {"content": "changed"}, "content"),
    ("delete", "/rules/demo-rule", None, None),
    ("delete", "/prompt-templates/demo.prompt", None, None),
])
def test_plugin_bundle_and_prompt_template_mutations_have_policy_errors(resources, method, path, payload, field):
    _assert_api_rejected(resources, method, path, payload, field)


def _assert_api_rejected(resources, method, path, payload, field):
    client, state, stores = resources
    files = {store.base_file: store.base_file.read_bytes() for store in stores.values()}
    before = state.agent_config_manager.get_all_agents()
    response = client.request(method, f"/api{path}", json=payload)
    assert response.status_code == 403, response.text
    error = response.json()["detail"]
    assert error["code"] == "extension_resource_read_only"
    assert error["resource_owner"] == "demo"
    if field:
        assert field in error["fields"]
    assert all(path.read_bytes() == content for path, content in files.items())
    assert state.agent_config_manager.get_all_agents() == before
    assert not any(store.override_file.exists() for store in stores.values())


def test_config_managers_reject_tool_and_prompt_mutations_before_changing_memory(resources):
    _, state, stores = resources
    skills = state.skill_manager.config_manager
    rules = state.rule_manager.config_manager
    prompts = state.prompt_manager
    actions = [
        lambda: skills.remove_skill("demo-skill"),
        lambda: rules.remove_rule("demo-rule"),
        lambda: prompts.update_preambles({}, "demo.prompt"),
        lambda: prompts.rename_section("role", "new-role", "demo.prompt"),
        lambda: prompts.delete_agent_type("demo.prompt"),
        lambda: state.agent_config_manager.add_agent("demo.writer", {"tools": []}),
    ]
    before = {key: copy.deepcopy(store.load()) for key, store in stores.items()}
    for action in actions:
        with pytest.raises(ResourceReadOnlyError):
            action()
    assert {key: store.load() for key, store in stores.items()} == before
    assert skills.get_enabled("demo-skill") is True


def test_group_tools_cannot_mutate_plugin_membership_in_memory(resources):
    _, state, _ = resources
    skills = state.skill_manager.config_manager
    rules = state.rule_manager.config_manager
    assert skills.create_group({"id": "local-group", "name": "Local"})
    assert rules.create_group({"id": "local-group", "name": "Local"})
    skill_result = create_skill_group_manage_tool(state.skill_manager).invoke({
        "action": "add_to_group", "group_id": "local-group", "skill_id": "demo-skill",
    })
    rule_result = create_rule_group_manage_tool(state.rule_manager).invoke({
        "action": "add_to_group", "group_id": "local-group", "rule_id": "demo-rule",
    })
    assert "只读" in skill_result
    assert "只读" in rule_result
    assert skills.get_skill_group_ids("demo-skill") == ["demo-group"]
    assert rules.get_rule_group_ids("demo-rule") == ["demo-group"]


def test_inspection_is_readonly_even_for_legacy_data_and_redacts_provider_secrets(tmp_path):
    store, _ = _store(tmp_path, "agents", {"agents": {"demo.writer": {"model": "provider:default", "model_params": {}}}})
    _write(store.override_file, {"extensions": {"demo": {"values": {"agents": {"demo.writer": {
        "model": "provider:custom", "tools": ["must-not-be-returned"],
        "model_params": {"temperature": 0.9, "api_key": "must-not-be-returned", "extra_body": {"headers": {"Authorization": "must-not-be-returned"}}},
    }}}}}})
    original = store.override_file.read_bytes()
    app = FastAPI()
    app.include_router(inspection_router, prefix="/api")
    app.state.extension_resource_stores = {"agents": store}
    with TestClient(app) as client:
        response = client.get("/api/extension-resource-overrides")
    assert response.status_code == 200
    assert "must-not-be-returned" not in response.text
    item, = response.json()["resources"]
    assert item["fields"] == ["model", "model_params"]
    assert item["resource_access"] == {"owner": "demo", "editable_fields": ["model", "model_params"]}
    assert item["defaults"] == {"model": "provider:default", "model_params": {}}
    assert item["effective"]["model_params"] == {"temperature": 0.9, "api_key": "[redacted]", "extra_body": "[redacted]"}
    assert store.override_file.read_bytes() == original
    assert not list(store.override_file.parent.glob("*.bak-*"))


@pytest.mark.parametrize("resource_type,item_id", [("skills", "demo-skill"), ("rules", "demo-rule")])
def test_resource_access_metadata_in_summaries_details_and_groups(resources, resource_type, item_id):
    client, state, stores = resources
    expected = {"owner": "demo", "editable_fields": []}
    summary = client.get(f"/api/{resource_type}/summary").json()[resource_type]
    assert next(item for item in summary if item["id"] == item_id)["resource_access"] == expected
    if resource_type == "skills":
        listing = client.get("/api/skills").json()["skills"]
        assert next(item for item in listing if item["id"] == item_id)["resource_access"] == expected
    assert client.get(f"/api/{resource_type}/{item_id}").json()["resource_access"] == expected
    groups = client.get(f"/api/{resource_type}/groups").json()["groups"]
    assert next(group for group in groups if group["id"] == "demo-group")["resource_access"] == expected
    assert all("resource_access" not in group for group in groups if group["id"] != "demo-group")
    # Bundle ownership remains authoritative when there is no matching JSON declaration.
    stores[resource_type].layers.clear()
    manager = getattr(state, f"{resource_type[:-1]}_manager")
    manager.reload()
    assert client.get(f"/api/{resource_type}/{item_id}").json()["resource_access"] == expected
    assert client.get(f"/api/{resource_type}/summary").json()[resource_type][0]["resource_access"] == expected
    # A bundle is still read-only when a manager runs without a JSON config manager.
    manager.config_manager = None
    assert client.get(f"/api/{resource_type}/{item_id}").json()["resource_access"] == expected
    assert client.get(f"/api/{resource_type}/summary").json()[resource_type][0]["resource_access"] == expected


def test_prompt_access_metadata_preserves_template_list_contract(resources):
    client, _, stores = resources
    expected = {"owner": "demo", "editable_fields": []}
    templates = client.get("/api/prompt-templates").json()
    assert templates["templates"] == ["demo.prompt", "main"]
    assert templates["resource_access"] == {"demo.prompt": expected}
    for path in ("/api/prompt-sections", "/api/prompt-sections/config"):
        assert client.get(path, params={"prompt_type": "demo.prompt"}).json()["resource_access"] == expected
        assert "resource_access" not in client.get(path, params={"prompt_type": "main"}).json()
    assert "resource_access" not in client.get("/api/prompt").json()
    _write(stores["prompts"].base_file, {"agents": {}})
    _write(stores["prompts"].layers[0].path, {"agents": {"main": {"sections": []}}})
    assert client.get("/api/prompt").json()["resource_access"] == expected


def test_phrase_metadata_is_response_only_and_local_items_remain_editable(resources):
    client, _, stores = resources
    created = client.post("/api/preset-phrases", json={"label": "Local", "content": "Local"}).json()
    phrases = {item["id"]: item for item in client.get("/api/preset-phrases").json()}
    assert phrases["demo-phrase"]["resource_access"] == {"owner": "demo", "editable_fields": []}
    assert "resource_access" not in phrases[created["id"]]
    assert client.put(f'/api/preset-phrases/{created["id"]}', json={"content": "Changed"}).status_code == 200
    assert client.delete(f'/api/preset-phrases/{created["id"]}').status_code == 200
    assert "resource_access" not in json.dumps(stores["preset_phrases"].load())


@pytest.mark.parametrize("resource_type,item_id,filename", [
    ("skills", "demo-skill", "SKILL.md"), ("rules", "demo-rule", "RULE.md"),
])
def test_inactive_plugin_collision_has_same_access_metadata_as_write_guard(resources, resource_type, item_id, filename):
    client, state, stores = resources
    manager = getattr(state, f"{resource_type[:-1]}_manager")
    stores[resource_type].owner_enabled = lambda _: False
    manager.loader.owner_enabled = lambda _: False
    local_root = getattr(manager, f"{resource_type}_dir")
    local = local_root / item_id / filename
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(f"---\nname: {item_id}\ndescription: Local resource\n---\nLocal content\n", encoding="utf-8")
    manager.reload()
    assert manager.list_all()[0].metadata["resource_owner"] == "user"
    expected = {"owner": "demo", "editable_fields": []}
    summaries = client.get(f"/api/{resource_type}/summary").json()[resource_type]
    assert next(item for item in summaries if item["id"] == item_id)["resource_access"] == expected
    assert client.get(f"/api/{resource_type}/{item_id}").json()["resource_access"] == expected
    response = client.put(f"/api/{resource_type}/{item_id}", json={"description": "Changed"})
    assert response.status_code == 403
    assert response.json()["detail"]["resource_owner"] == expected["owner"]
    assert local.read_text(encoding="utf-8").endswith("Local content\n")


def test_all_agent_catalogs_and_config_include_response_only_access(resources):
    client, state, stores = resources
    before = copy.deepcopy(state.agent_config_manager.get_config())
    expected = {"owner": "demo", "editable_fields": ["model", "model_params"]}
    for path in ("/api/agent-definitions", "/api/agent-types", "/api/workflows/agent-types/list"):
        response = client.get(path)
        assert response.status_code == 200, response.text
        body = response.json()
        rows = body if isinstance(body, list) else body["agent_types"]
        entries = {item["agent_type"]: item for item in rows}
        assert entries["demo.writer"]["resource_access"] == expected
        assert all("resource_access" not in item for item in rows if item["agent_type"] != "demo.writer")
    config = client.get("/api/agent-definitions/config").json()["config"]
    assert config["agents"]["demo.writer"]["resource_access"] == expected
    assert "resource_access" not in config["agents"]["main"]
    assert state.agent_config_manager.get_config() == before
    assert "resource_access" not in json.dumps(stores["agents"].load())


def test_unchanged_plugin_write_responses_keep_access_metadata(resources):
    client, _, _ = resources
    expected = {"owner": "demo", "editable_fields": []}
    assert client.put("/api/skills/demo-skill", json={}).json()["skill"]["resource_access"] == expected
    assert client.put("/api/preset-phrases/demo-phrase", json={}).json()["resource_access"] == expected
