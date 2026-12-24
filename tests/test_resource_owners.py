from __future__ import annotations

import json
from pathlib import Path

import src.agent.definition as definition
from src.agent.config_manager import AgentConfigManager
from src.extension_api.registrar import OwnedPath
from src.extension_host.resources import LayeredJsonConfig
from src.workflow.manager import workflow_owner


def _store(tmp_path: Path, running: set[str]) -> LayeredJsonConfig:
    base = tmp_path / "agents.json"
    base.write_text(json.dumps({"agents": {"main": {"model": "core"}, "custom_mine": {}}}), encoding="utf-8")
    novel = tmp_path / "novel.json"
    novel.write_text(json.dumps({"agents": {"novel.writer": {}}}), encoding="utf-8")
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"agents": {"other.editor": {}}}), encoding="utf-8")
    return LayeredJsonConfig(
        base, [OwnedPath("novel", novel), OwnedPath("other", other)],
        dict_sections=["agents"], owner_enabled=lambda owner: owner in running,
    )


def test_owners_name_the_running_extension_of_each_item(tmp_path: Path):
    store = _store(tmp_path, running={"novel"})
    assert store.owners("agents") == {"novel.writer": "novel"}
    assert store.owners("skills") == {}


def test_agent_list_carries_the_providing_plugin(tmp_path: Path, monkeypatch):
    store = _store(tmp_path, running={"novel", "other"})
    manager = AgentConfigManager(tmp_path / "agents.json", config_store=store)
    monkeypatch.setattr(definition, "_agent_config_manager", manager)

    owners = {entry["agent_type"]: entry["resource_owner"] for entry in definition.list_agent_types()}

    assert owners == {"main": None, "custom_mine": None, "novel.writer": "novel", "other.editor": "other"}


def test_a_workflow_owner_comes_from_its_extension_marker(tmp_path: Path):
    plugin = tmp_path / "plugin-flow"
    plugin.mkdir()
    (plugin / ".extension.json").write_text(json.dumps({"owner": "bishu-novel", "active": True}), encoding="utf-8")
    mine = tmp_path / "my-flow"
    mine.mkdir()
    broken = tmp_path / "broken-flow"
    broken.mkdir()
    (broken / ".extension.json").write_text("{", encoding="utf-8")

    assert workflow_owner(plugin) == "bishu-novel"
    assert workflow_owner(mine) is None
    assert workflow_owner(broken) is None
