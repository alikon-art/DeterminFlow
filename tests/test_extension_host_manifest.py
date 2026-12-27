from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import APIRouter
from fastapi.testclient import TestClient
from starlette.middleware.base import BaseHTTPMiddleware

from src.agent.config_manager import AgentConfigManager
from src.extension_api import CoreRuntime, HealthCheckResult
from src.extension_api.registrar import OwnedPath
from src.extension_host import ExtensionManager, LayeredJsonConfig
from src.tools.registry import ToolRegistry
from src.web_server import create_app
from tests._extension_host_support import (
    _write_manifest,
    _runtime,
)


def test_only_official_public_api_receives_core_account_session(tmp_path: Path):
    _write_manifest(tmp_path / "extensions" / "public-api", "public-api")
    _write_manifest(tmp_path / "extensions" / "third-party", "third-party")
    manager = ExtensionManager(
        tmp_path,
        enabled=["public-api", "third-party"],
        discover_entry_points=False,
    )
    manager._applied_plugin_records["public-api"] = SimpleNamespace(trust="official")
    account_session = object()
    runtime = _runtime(services={"_official_account_session": account_session})

    official_runtime = manager._owner_runtime("public-api", runtime)
    third_party_runtime = manager._owner_runtime("third-party", runtime)

    assert official_runtime.get_service("account_session") is account_session
    assert official_runtime.get_service("_official_account_session") is None
    assert third_party_runtime.get_service("account_session") is None
    assert third_party_runtime.get_service("_official_account_session") is None


def test_third_party_public_api_cannot_receive_core_account_session(tmp_path: Path):
    _write_manifest(tmp_path / "extensions" / "public-api", "public-api")
    manager = ExtensionManager(
        tmp_path,
        enabled=["public-api"],
        discover_entry_points=False,
    )
    manager._applied_plugin_records["public-api"] = SimpleNamespace(trust="third_party")
    runtime = _runtime(services={"_official_account_session": object()})

    assert manager._owner_runtime("public-api", runtime).get_service("account_session") is None


def test_extension_dependencies_load_before_dependents(tmp_path: Path):
    _write_manifest(tmp_path / "extensions" / "base", "base")
    _write_manifest(tmp_path / "extensions" / "feature", "feature", ["base"])

    manager = ExtensionManager(
        tmp_path,
        enabled=["feature"],
        discover_entry_points=False,
    )

    statuses = {item["id"]: item for item in manager.get_statuses()}
    assert statuses["base"]["enabled"] is True
    assert statuses["feature"]["enabled"] is True
    assert manager._load_order == ["base", "feature"]


def test_statuses_carry_the_declared_right_pane(tmp_path: Path):
    _write_manifest(tmp_path / "extensions" / "plain", "plain")
    _write_manifest(tmp_path / "extensions" / "tabbed", "tabbed")
    manifest = tmp_path / "extensions" / "tabbed" / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[page]\nstatic_dir = "ui"\n\n[right_pane]\nlabel = "浏览器"\nicon = "globe"\n',
        encoding="utf-8",
    )
    (manifest.parent / "ui").mkdir()
    (manifest.parent / "ui" / "index.html").write_text("<p>page</p>", encoding="utf-8")

    manager = ExtensionManager(
        tmp_path,
        enabled=["plain", "tabbed"],
        discover_entry_points=False,
    )

    statuses = {item["id"]: item for item in manager.get_statuses()}
    assert statuses["tabbed"]["right_pane"] == {"label": "浏览器", "icon": "globe"}
    assert statuses["plain"]["right_pane"] is None


def test_missing_dependency_blocks_only_dependent_in_non_strict_mode(
    tmp_path: Path,
):
    _write_manifest(
        tmp_path / "extensions" / "feature",
        "feature",
        ["not-installed"],
    )

    manager = ExtensionManager(
        tmp_path,
        enabled=["feature"],
        discover_entry_points=False,
    )

    statuses = {item["id"]: item for item in manager.get_statuses()}
    assert statuses["not-installed"]["status"] == "missing"
    assert statuses["feature"]["status"] == "blocked"
    assert "依赖扩展 not-installed" in statuses["feature"]["error"]


def test_missing_dependency_fails_strict_startup(tmp_path: Path):
    _write_manifest(
        tmp_path / "extensions" / "feature",
        "feature",
        ["not-installed"],
    )
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "extensions.json").write_text(
        json.dumps({"enabled": ["feature"], "strict_startup": True}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="缺少扩展依赖: not-installed"):
        ExtensionManager(tmp_path, discover_entry_points=False)


def test_extension_dependency_cycle_isolated_in_non_strict_mode(tmp_path: Path):
    _write_manifest(tmp_path / "extensions" / "one", "one", ["two"])
    _write_manifest(tmp_path / "extensions" / "two", "two", ["one"])

    manager = ExtensionManager(
        tmp_path,
        enabled=["one"],
        discover_entry_points=False,
    )

    statuses = {item["id"]: item for item in manager.get_statuses()}
    assert statuses["one"]["status"] == "degraded"
    assert "依赖形成环" in statuses["one"]["error"]
    assert statuses["two"]["status"] == "blocked"


def test_extension_dependency_cycle_rejected_in_strict_mode(tmp_path: Path):
    _write_manifest(tmp_path / "extensions" / "one", "one", ["two"])
    _write_manifest(tmp_path / "extensions" / "two", "two", ["one"])
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "extensions.json").write_text(
        json.dumps({"enabled": ["one"], "strict_startup": True}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="依赖形成环"):
        ExtensionManager(tmp_path, discover_entry_points=False)


def test_broken_disabled_manifest_is_isolated(tmp_path: Path):
    extension_dir = tmp_path / "extensions" / "broken_extension"
    extension_dir.mkdir(parents=True)
    (extension_dir / "extension.toml").write_text(
        "[extension\nid = [",
        encoding="utf-8",
    )

    manager = ExtensionManager(
        tmp_path,
        enabled=[],
        discover_entry_points=False,
    )

    status = manager.get_statuses()[0]
    assert status["id"] == "broken-extension"
    assert status["enabled"] is False
    assert status["status"] == "degraded"
    assert "扩展清单无效" in status["error"]


def test_strict_startup_rejects_enabled_broken_manifest(tmp_path: Path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "extensions.json").write_text(
        json.dumps({"enabled": ["broken"], "strict_startup": True}),
        encoding="utf-8",
    )
    extension_dir = tmp_path / "extensions" / "broken"
    extension_dir.mkdir(parents=True)
    (extension_dir / "extension.toml").write_text("not valid toml = [", encoding="utf-8")

    with pytest.raises(ValueError, match="扩展清单无效"):
        ExtensionManager(tmp_path, discover_entry_points=False)


def test_unknown_manifest_resource_type_is_degraded(tmp_path: Path):
    extension_dir = tmp_path / "extensions" / "unknown-resource"
    _write_manifest(extension_dir, "unknown-resource")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[resources]\nworkflow = "resources/workflows"\n',
        encoding="utf-8",
    )

    manager = ExtensionManager(
        tmp_path,
        enabled=["unknown-resource"],
        discover_entry_points=False,
    )

    status = manager.get_statuses()[0]
    assert status["status"] == "degraded"
    assert "未知资源类型: workflow" in status["error"]


def test_manifest_resource_cannot_escape_extension_directory(tmp_path: Path):
    outside_resource = tmp_path / "outside-agents.json"
    outside_resource.write_text('{"agents": {}}', encoding="utf-8")
    extension_dir = tmp_path / "extensions" / "escaping"
    _write_manifest(extension_dir, "escaping")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[resources]\nagents = "../../outside-agents.json"\n',
        encoding="utf-8",
    )

    manager = ExtensionManager(
        tmp_path,
        enabled=["escaping"],
        discover_entry_points=False,
    )

    status = manager.get_statuses()[0]
    assert status["status"] == "degraded"
    assert "资源必须位于扩展目录内" in status["error"]


def test_layered_config_writes_extension_changes_to_override(tmp_path: Path):
    base_file = tmp_path / "config" / "agents.json"
    base_file.parent.mkdir(parents=True)
    base_file.write_text(json.dumps({"agents": {"main": {"model": "core"}}}), encoding="utf-8")
    extension_file = tmp_path / "extension-agents.json"
    extension_file.write_text(
        json.dumps({"agents": {"novel.writer": {"model": "extension"}}}),
        encoding="utf-8",
    )
    store = LayeredJsonConfig(
        base_file,
        [OwnedPath("novel", extension_file)],
        dict_sections=["agents"],
    )

    resolved = store.load()
    resolved["agents"]["novel.writer"]["model"] = "custom"
    store.save(resolved)

    persisted_base = json.loads(base_file.read_text(encoding="utf-8"))
    assert set(persisted_base["agents"]) == {"main"}
    assert store.load()["agents"]["novel.writer"]["model"] == "custom"


def test_layered_config_ignores_cross_owner_and_stale_overrides(tmp_path: Path):
    base_file = tmp_path / "config" / "agents.json"
    base_file.parent.mkdir(parents=True)
    base_file.write_text(
        json.dumps({"agents": {"main": {"model": "core"}}}),
        encoding="utf-8",
    )
    novel_file = tmp_path / "novel-agents.json"
    novel_file.write_text(
        json.dumps({"agents": {"novel.writer": {"model": "novel"}}}),
        encoding="utf-8",
    )
    other_file = tmp_path / "other-agents.json"
    other_file.write_text(
        json.dumps({"agents": {"other.editor": {"model": "other"}}}),
        encoding="utf-8",
    )
    override_file = tmp_path / "config" / "extension-overrides" / "agents.json"
    override_file.parent.mkdir(parents=True)
    override_file.write_text(
        json.dumps({
            "extensions": {
                "novel": {
                    "values": {
                        "agents": {
                            "main": {"model": "hijacked"},
                            "novel.writer": {"model": "custom"},
                            "other.editor": {"model": "hijacked"},
                            "novel.removed": {"model": "stale"},
                        }
                    },
                    "deleted": {"agents": ["main", "other.editor", "novel.removed"]},
                }
            }
        }),
        encoding="utf-8",
    )
    store = LayeredJsonConfig(
        base_file,
        [OwnedPath("novel", novel_file), OwnedPath("other", other_file)],
        dict_sections=["agents"],
        override_file=override_file,
    )

    resolved = store.load()

    assert resolved["agents"] == {
        "main": {"model": "core"},
        "novel.writer": {"model": "custom"},
        "other.editor": {"model": "other"},
    }

    store.save(resolved)
    persisted = json.loads(override_file.read_text(encoding="utf-8"))
    assert persisted == {
        "schema_version": 2,
        "extensions": {
            "novel": {
                "values": {"agents": {"novel.writer": {"model": "custom"}}},
            }
        }
    }


def test_inactive_extension_override_survives_core_save_and_reactivation(
    tmp_path: Path,
):
    active = {"novel": False}
    base_file = tmp_path / "config" / "agents.json"
    base_file.parent.mkdir(parents=True)
    base_file.write_text(
        json.dumps({"agents": {"main": {"model": "core"}}}),
        encoding="utf-8",
    )
    extension_file = tmp_path / "novel-agents.json"
    extension_file.write_text(
        json.dumps({"agents": {"novel.writer": {"model": "default"}}}),
        encoding="utf-8",
    )
    override_file = tmp_path / "config" / "extension-overrides" / "agents.json"
    override_file.parent.mkdir(parents=True)
    expected_override = {
        "schema_version": 2,
        "extensions": {
            "novel": {
                "values": {"agents": {"novel.writer": {"model": "custom"}}},
            }
        }
    }
    override_file.write_text(json.dumps(expected_override), encoding="utf-8")
    store = LayeredJsonConfig(
        base_file,
        [OwnedPath("novel", extension_file)],
        dict_sections=["agents"],
        override_file=override_file,
        owner_enabled=lambda owner: active[owner],
    )

    inactive_config = store.load()
    inactive_config["agents"]["main"]["model"] = "core-updated"
    store.save(inactive_config)

    assert json.loads(override_file.read_text(encoding="utf-8")) == expected_override
    active["novel"] = True
    assert store.load()["agents"] == {
        "main": {"model": "core-updated"},
        "novel.writer": {"model": "custom"},
    }


def test_core_app_has_no_product_extension_routes(tmp_path: Path):
    manager = ExtensionManager(tmp_path, enabled=[], discover_entry_points=False)
    paths = create_app(manager).openapi()["paths"]

    assert "/api/extensions" in paths
    assert "/api/hindsight/config" not in paths
    assert "/api/teardown/overview" not in paths
    assert not any(path.startswith("/api/v1/novel") for path in paths)
