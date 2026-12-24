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
    _InstalledExtension,
    _create_unhealthy_extension,
    _create_routed_unhealthy_extension,
    _write_manifest,
    _runtime,
)


def test_non_strict_missing_resource_marks_extension_degraded(tmp_path: Path):
    extension_dir = tmp_path / "extensions" / "missing-resource"
    _write_manifest(extension_dir, "missing-resource")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[resources]\nworkflows = "resources/missing"\n',
        encoding="utf-8",
    )

    manager = ExtensionManager(
        tmp_path,
        enabled=["missing-resource"],
        discover_entry_points=False,
    )

    status = manager.get_statuses()[0]
    assert status["status"] == "degraded"
    assert "资源不存在" in status["error"]
    assert manager.resource_paths("workflows") == []


def test_non_strict_malformed_json_resource_marks_extension_degraded(
    tmp_path: Path,
):
    extension_dir = tmp_path / "extensions" / "malformed"
    _write_manifest(extension_dir, "malformed")
    resources_dir = extension_dir / "resources"
    resources_dir.mkdir()
    (resources_dir / "agents.json").write_text("{invalid", encoding="utf-8")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[resources]\nagents = "resources/agents.json"\n',
        encoding="utf-8",
    )

    manager = ExtensionManager(
        tmp_path,
        enabled=["malformed"],
        discover_entry_points=False,
    )
    asyncio.run(manager.start(_runtime()))

    status = manager.get_statuses()[0]
    assert status["status"] == "degraded"
    assert "扩展注册失败" in status["error"]
    assert manager.resource_paths("agents") == []


def test_non_strict_invalid_workflow_resource_marks_extension_degraded(
    tmp_path: Path,
):
    extension_dir = tmp_path / "extensions" / "invalid-workflow"
    _write_manifest(extension_dir, "invalid-workflow")
    workflow_dir = extension_dir / "resources" / "workflows" / "wf-demo"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "definition.json").write_text(
        json.dumps({"workflow_id": "wrong-id", "name": "Demo"}),
        encoding="utf-8",
    )
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[resources]\nworkflows = "resources/workflows"\n',
        encoding="utf-8",
    )

    manager = ExtensionManager(
        tmp_path,
        enabled=["invalid-workflow"],
        discover_entry_points=False,
    )

    status = manager.get_statuses()[0]
    assert status["status"] == "degraded"
    assert "Workflow definition ID 必须与目录名一致" in status["error"]
    assert manager.resource_paths("workflows") == []


def test_non_strict_cross_extension_resource_conflict_degrades_later_owner(
    tmp_path: Path,
):
    for extension_id in ("first", "second"):
        extension_dir = tmp_path / "extensions" / extension_id
        _write_manifest(extension_dir, extension_id)
        resources_dir = extension_dir / "resources"
        resources_dir.mkdir()
        (resources_dir / "agents.json").write_text(
            json.dumps({"agents": {"shared.agent": {"model": extension_id}}}),
            encoding="utf-8",
        )
        manifest = extension_dir / "extension.toml"
        manifest.write_text(
            manifest.read_text(encoding="utf-8")
            + '\n[resources]\nagents = "resources/agents.json"\n',
            encoding="utf-8",
        )

    manager = ExtensionManager(
        tmp_path,
        enabled=["first", "second"],
        discover_entry_points=False,
    )
    asyncio.run(manager.start(_runtime()))

    statuses = {item["id"]: item for item in manager.get_statuses()}
    assert statuses["first"]["status"] == "running"
    assert statuses["second"]["status"] == "degraded"
    assert "扩展资源冲突: agents.shared.agent" in statuses["second"]["error"]
    assert [path.owner for path in manager.resource_paths("agents")] == ["first"]


def test_resource_validation_uses_redirected_config_directory(tmp_path: Path):
    custom_config = tmp_path / "instance-config"
    custom_config.mkdir()
    (custom_config / "agents_config.json").write_text(
        json.dumps({"agents": {"shared.agent": {"model": "core"}}}),
        encoding="utf-8",
    )
    extension_dir = tmp_path / "extensions" / "redirected"
    _write_manifest(extension_dir, "redirected")
    resources_dir = extension_dir / "resources"
    resources_dir.mkdir()
    (resources_dir / "agents.json").write_text(
        json.dumps({"agents": {"shared.agent": {"model": "extension"}}}),
        encoding="utf-8",
    )
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[resources]\nagents = "resources/agents.json"\n',
        encoding="utf-8",
    )

    manager = ExtensionManager(
        tmp_path,
        config_file=custom_config / "extensions.json",
        enabled=["redirected"],
        discover_entry_points=False,
    )

    status = manager.get_statuses()[0]
    assert status["status"] == "degraded"
    assert "扩展资源冲突: agents.shared.agent" in status["error"]


def test_strict_startup_fails_fast_for_malformed_resource(tmp_path: Path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "extensions.json").write_text(
        json.dumps({"enabled": ["malformed"], "strict_startup": True}),
        encoding="utf-8",
    )
    extension_dir = tmp_path / "extensions" / "malformed"
    _write_manifest(extension_dir, "malformed")
    resources_dir = extension_dir / "resources"
    resources_dir.mkdir()
    (resources_dir / "agents.json").write_text("{invalid", encoding="utf-8")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[resources]\nagents = "resources/agents.json"\n',
        encoding="utf-8",
    )

    with pytest.raises(json.JSONDecodeError):
        ExtensionManager(tmp_path, discover_entry_points=False)
    snapshot_root = tmp_path / "data" / "plugins" / "runtime-config"
    assert not snapshot_root.exists() or not any(snapshot_root.iterdir())


def test_degraded_extension_route_is_gated_with_503(tmp_path: Path):
    extension_dir = tmp_path / "extensions" / "unhealthy"
    _write_manifest(extension_dir, "unhealthy")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + f'\nbackend = "{__name__}:_create_routed_unhealthy_extension"\n',
        encoding="utf-8",
    )
    manager = ExtensionManager(
        tmp_path,
        enabled=["unhealthy"],
        discover_entry_points=False,
    )
    asyncio.run(manager.start(_runtime()))
    client = TestClient(create_app(manager))

    response = client.get("/api/test-extension/ping")

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "code": "extension_unavailable",
        "extension_id": "unhealthy",
        "status": "degraded",
        "error": "dependency unavailable",
    }


def test_layered_resources_activate_only_for_running_extensions(tmp_path: Path, monkeypatch):
    base_file = tmp_path / "config" / "agents.json"
    base_file.parent.mkdir(parents=True)
    base_file.write_text(
        json.dumps({"agents": {"main": {"model": "core"}}}),
        encoding="utf-8",
    )
    running_dir = tmp_path / "extensions" / "running"
    unhealthy_dir = tmp_path / "extensions" / "unhealthy"
    _write_manifest(running_dir, "running")
    _write_manifest(unhealthy_dir, "unhealthy")
    for extension_dir, agent_id in (
        (running_dir, "running.agent"),
        (unhealthy_dir, "unhealthy.agent"),
    ):
        resources_dir = extension_dir / "resources"
        resources_dir.mkdir()
        (resources_dir / "agents.json").write_text(
            json.dumps({"agents": {agent_id: {"model": agent_id}}}),
            encoding="utf-8",
        )
        manifest = extension_dir / "extension.toml"
        manifest.write_text(
            manifest.read_text(encoding="utf-8")
            + '\n[resources]\nagents = "resources/agents.json"\n',
            encoding="utf-8",
        )
    unhealthy_manifest = unhealthy_dir / "extension.toml"
    # backend belongs in the extension table, before the resources table.
    raw_manifest = unhealthy_manifest.read_text(encoding="utf-8")
    raw_manifest = raw_manifest.replace(
        '\n[resources]',
        f'\nbackend = "{__name__}:_create_unhealthy_extension"\n\n[resources]',
        1,
    )
    unhealthy_manifest.write_text(raw_manifest, encoding="utf-8")
    manager = ExtensionManager(
        tmp_path,
        enabled=["running", "unhealthy"],
        discover_entry_points=False,
    )
    store = LayeredJsonConfig(
        base_file,
        manager.resource_paths("agents"),
        dict_sections=["agents"],
        owner_enabled=manager.is_running,
    )

    agents = AgentConfigManager(base_file, config_store=store)
    assert set(store.load()["agents"]) == {"main"}
    assert agents.get_agent_config("unhealthy.agent") is None

    async def exercise_startup():
        inside_startup = asyncio.Event()
        outside_checked = asyncio.Event()
        startup_finished = asyncio.Event()

        async def observe_public_catalog():
            await inside_startup.wait()
            try:
                assert agents.get_agent_config("unhealthy.agent") is None
            finally:
                outside_checked.set()

        async def observe_after_startup():
            await startup_finished.wait()
            assert agents.get_agent_config("unhealthy.agent") is None

        async def start_unhealthy(runtime):
            assert agents.get_agent_config("unhealthy.agent") == {"model": "unhealthy.agent"}
            assert agents.get_agent_config("running.agent") == {"model": "running.agent"}
            background_checks.append(asyncio.create_task(observe_after_startup()))
            inside_startup.set()
            await outside_checked.wait()

        background_checks = []
        monkeypatch.setattr(manager._extensions["unhealthy"], "start", start_unhealthy)
        observer = asyncio.create_task(observe_public_catalog())
        try:
            await manager.start(_runtime(services={"agent_config_manager": agents}))
            assert manager.get_state("unhealthy")["error"] == "dependency unavailable"
        finally:
            inside_startup.set()
            startup_finished.set()
            await asyncio.gather(observer, *background_checks)

    asyncio.run(exercise_startup())

    assert manager.is_running("running") is True
    assert manager.is_running("unhealthy") is False
    assert set(store.load()["agents"]) == {"main", "running.agent"}
    assert agents.get_agent_config("unhealthy.agent") is None


def test_workflow_provision_updates_defaults_without_overwriting_user_changes(
    tmp_path: Path,
):
    extension_dir = tmp_path / "extensions" / "workflows"
    _write_manifest(extension_dir, "workflows")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[resources]\nworkflows = "resources/workflows"\n',
        encoding="utf-8",
    )
    source_dir = extension_dir / "resources" / "workflows" / "wf-demo"
    script_dir = source_dir / "script"
    script_dir.mkdir(parents=True)
    definition = source_dir / "definition.json"
    script = script_dir / "run.py"
    definition.write_text(
        '{"workflow_id": "wf-demo", "name": "Demo", "version": 1}',
        encoding="utf-8",
    )
    script.write_text("version = 1\n", encoding="utf-8")
    manager = ExtensionManager(
        tmp_path,
        enabled=["workflows"],
        discover_entry_points=False,
    )
    target_root = tmp_path / "data" / "workflows"

    manager.provision_workflows(target_root)
    target_definition = target_root / "wf-demo" / "definition.json"
    target_script = target_root / "wf-demo" / "script" / "run.py"
    target_script.write_text("user_change = True\n", encoding="utf-8")
    definition.write_text(
        '{"workflow_id": "wf-demo", "name": "Demo", "version": 2}',
        encoding="utf-8",
    )
    script.write_text("version = 2\n", encoding="utf-8")

    manager.provision_workflows(target_root)

    assert json.loads(target_definition.read_text(encoding="utf-8"))["version"] == 2
    assert target_script.read_text(encoding="utf-8") == "user_change = True\n"


def _workflow_provision_fixture(tmp_path: Path):
    extension_dir = tmp_path / "extensions" / "workflows"
    _write_manifest(extension_dir, "workflows")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + '\n[resources]\nworkflows = "resources/workflows"\n',
        encoding="utf-8",
    )
    source_dir = extension_dir / "resources" / "workflows" / "wf-demo"
    script_dir = source_dir / "script"
    script_dir.mkdir(parents=True)
    (source_dir / "definition.json").write_text(
        '{"workflow_id": "wf-demo", "name": "Demo", "version": 1}',
        encoding="utf-8",
    )
    source_script = script_dir / "run.py"
    source_script.write_text("version = 1\n", encoding="utf-8")
    manager = ExtensionManager(
        tmp_path,
        enabled=["workflows"],
        discover_entry_points=False,
    )
    target_root = tmp_path / "data" / "workflows"
    manager.provision_workflows(target_root)
    return manager, source_script, target_root / "wf-demo"


def test_workflow_provision_removes_unchanged_deleted_extension_file(
    tmp_path: Path,
):
    manager, source_script, target_dir = _workflow_provision_fixture(tmp_path)
    target_script = target_dir / "script" / "run.py"
    source_script.unlink()

    warnings = manager.provision_workflows(target_dir.parent)

    assert warnings == []
    assert target_script.exists() is False
    marker = json.loads((target_dir / ".extension.json").read_text(encoding="utf-8"))
    assert "script/run.py" not in marker["files"]
    assert "orphaned_files" not in marker


def test_workflow_provision_preserves_and_reports_modified_deleted_file(
    tmp_path: Path,
):
    manager, source_script, target_dir = _workflow_provision_fixture(tmp_path)
    target_script = target_dir / "script" / "run.py"
    target_script.write_text("user_change = True\n", encoding="utf-8")
    source_script.unlink()

    warnings = manager.provision_workflows(target_dir.parent)

    assert warnings == [
        "扩展 Workflow wf-demo 已移除文件 script/run.py，检测到用户修改，已保留"
    ]
    assert target_script.read_text(encoding="utf-8") == "user_change = True\n"
    marker = json.loads((target_dir / ".extension.json").read_text(encoding="utf-8"))
    assert marker["orphaned_files"]["script/run.py"]["reason"] == "user_modified"


def test_workflow_removed_by_plugin_update_is_marked_inactive(tmp_path: Path):
    manager, source_script, target_dir = _workflow_provision_fixture(tmp_path)
    source_dir = source_script.parents[1]
    source_script.unlink()
    source_script.parent.rmdir()
    (source_dir / "definition.json").unlink()
    source_dir.rmdir()

    manager.provision_workflows(target_dir.parent)

    marker = json.loads(
        (target_dir / ".extension.json").read_text(encoding="utf-8")
    )
    assert marker["owner"] == "workflows"
    assert marker["active"] is False
    assert manager.workflow_owner_enabled(target_dir) is False


def test_removed_workflow_resource_declaration_deactivates_old_marker(
    tmp_path: Path,
):
    _manager, _source_script, target_dir = _workflow_provision_fixture(tmp_path)
    manifest_path = tmp_path / "extensions" / "workflows" / "extension.toml"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").split(
            "\n[resources]",
            maxsplit=1,
        )[0],
        encoding="utf-8",
    )
    updated_manager = ExtensionManager(
        tmp_path,
        enabled=["workflows"],
        discover_entry_points=False,
    )

    updated_manager.provision_workflows(target_dir.parent)

    marker = json.loads(
        (target_dir / ".extension.json").read_text(encoding="utf-8")
    )
    assert marker["active"] is False


def test_disabled_entry_point_is_not_imported(tmp_path: Path, monkeypatch):
    loads = []
    groups = []

    class FakeEntryPoint:
        name = "installed-demo"
        dist = SimpleNamespace(version="1.0.0")

        def load(self):
            loads.append(self.name)
            return _InstalledExtension

    def fake_entry_points(**kwargs):
        groups.append(kwargs["group"])
        return [FakeEntryPoint()]

    monkeypatch.setattr(
        "src.extension_host.manager.metadata.entry_points",
        fake_entry_points,
    )

    ExtensionManager(tmp_path, enabled=[], discover_entry_points=True)

    assert loads == []

    enabled_manager = ExtensionManager(
        tmp_path,
        enabled=["installed-demo"],
        discover_entry_points=True,
    )

    assert loads == ["installed-demo"]
    assert enabled_manager.is_enabled("installed-demo")
    assert groups == [
        "determinflow.extensions",
        "ai_company.extensions",
        "determinflow.extensions",
        "ai_company.extensions",
    ]
