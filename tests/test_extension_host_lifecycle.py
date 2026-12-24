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
    _create_unhealthy_extension,
    _create_broken_registration_extension,
    _lifecycle_events,
    _create_tracked_process_extension,
    _create_slow_tracked_dependent_extension,
    _create_tracked_unhealthy_extension,
    _create_tracked_dependent_extension,
    _create_failing_tool_extension,
    _create_implicit_owner_tool_extension,
    _write_manifest,
    _FakeToolRegistry,
    _runtime,
)


def test_failed_health_check_marks_extension_degraded(tmp_path: Path):
    extension_dir = tmp_path / "extensions" / "unhealthy"
    _write_manifest(extension_dir, "unhealthy")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + f'\nbackend = "{__name__}:_create_unhealthy_extension"\n',
        encoding="utf-8",
    )
    manager = ExtensionManager(
        tmp_path,
        enabled=["unhealthy"],
        discover_entry_points=False,
    )
    asyncio.run(manager.start(_runtime()))

    status = next(item for item in manager.get_statuses() if item["id"] == "unhealthy")
    assert status["status"] == "degraded"
    assert status["error"] == "dependency unavailable"


def test_start_failure_cleans_up_and_blocks_dependents(tmp_path: Path):
    _lifecycle_events.clear()
    base_dir = tmp_path / "extensions" / "base"
    dependent_dir = tmp_path / "extensions" / "dependent"
    _write_manifest(base_dir, "base")
    _write_manifest(dependent_dir, "dependent", ["base"])
    (base_dir / "extension.toml").write_text(
        (base_dir / "extension.toml").read_text(encoding="utf-8")
        + f'\nbackend = "{__name__}:_create_tracked_unhealthy_extension"\n',
        encoding="utf-8",
    )
    (dependent_dir / "extension.toml").write_text(
        (dependent_dir / "extension.toml").read_text(encoding="utf-8")
        + f'\nbackend = "{__name__}:_create_tracked_dependent_extension"\n',
        encoding="utf-8",
    )
    manager = ExtensionManager(
        tmp_path,
        enabled=["dependent"],
        discover_entry_points=False,
    )
    registry = _FakeToolRegistry()

    asyncio.run(manager.start(_runtime(registry)))

    statuses = {item["id"]: item for item in manager.get_statuses()}
    assert statuses["base"]["status"] == "degraded"
    assert statuses["dependent"]["status"] == "blocked"
    assert "依赖扩展 base" in statuses["dependent"]["error"]
    assert _lifecycle_events == ["base:start", "base:stop"]
    assert registry.unregistered == ["base"]


def test_runtime_failure_blocks_dependent_during_async_start(tmp_path: Path):
    _lifecycle_events.clear()
    process_dir = tmp_path / "extensions" / "process"
    dependent_dir = tmp_path / "extensions" / "slow"
    _write_manifest(process_dir, "process")
    _write_manifest(dependent_dir, "slow", ["process"])
    (process_dir / "extension.toml").write_text(
        (process_dir / "extension.toml").read_text(encoding="utf-8")
        + f"""
backend = "{__name__}:_create_tracked_process_extension"
""",
        encoding="utf-8",
    )
    (dependent_dir / "extension.toml").write_text(
        (dependent_dir / "extension.toml").read_text(encoding="utf-8")
        + f'\nbackend = "{__name__}:_create_slow_tracked_dependent_extension"\n',
        encoding="utf-8",
    )
    manager = ExtensionManager(
        tmp_path,
        enabled=["slow"],
        discover_entry_points=False,
    )

    async def exit_dependency():
        await manager._degrade_runtime_extension(
            "process", RuntimeError("运行时失败"), manager._runtime,
        )

    asyncio.run(manager.start(_runtime(services={"exit_dependency": exit_dependency})))

    assert manager.get_state("process")["status"] == "degraded"
    dependent = manager.get_state("slow")
    assert dependent["status"] == "blocked"
    assert "依赖扩展 process 未处于 running 状态" in dependent["error"]
    assert "运行时失败" in dependent["error"]
    assert _lifecycle_events == [
        "process:start",
        "slow:start",
        "process:stop",
        "slow:start-done",
        "slow:stop",
    ]
    assert "slow" not in manager._started_extensions


def test_tool_registration_failure_rolls_back_and_stops_extension(tmp_path: Path):
    _lifecycle_events.clear()
    extension_dir = tmp_path / "extensions" / "tool-extension"
    _write_manifest(extension_dir, "tool-extension")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + f'\nbackend = "{__name__}:_create_failing_tool_extension"\n',
        encoding="utf-8",
    )
    manager = ExtensionManager(
        tmp_path,
        enabled=["tool-extension"],
        discover_entry_points=False,
    )
    registry = _FakeToolRegistry()

    asyncio.run(manager.start(_runtime(registry)))

    status = manager.get_statuses()[0]
    assert status["status"] == "degraded"
    assert status["error"] == "tool registration exploded"
    assert registry.registered == []
    assert registry.unregistered == ["tool-extension"]
    assert _lifecycle_events == ["tool:start", "tool:stop"]


def test_extension_tool_registry_forces_owner_and_unloads_cleanly(tmp_path: Path):
    extension_dir = tmp_path / "extensions" / "implicit-owner"
    _write_manifest(extension_dir, "implicit-owner")
    manifest = extension_dir / "extension.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8")
        + f'\nbackend = "{__name__}:_create_implicit_owner_tool_extension"\n',
        encoding="utf-8",
    )
    manager = ExtensionManager(
        tmp_path,
        enabled=["implicit-owner"],
        discover_entry_points=False,
    )
    registry = ToolRegistry(str(tmp_path / "missing-tool-groups.json"))

    asyncio.run(manager.start(_runtime(registry)))

    tool = next(item for item in registry.get_tools() if item["name"] == "implicit-owner-tool")
    assert tool["owner"] == "implicit-owner"

    asyncio.run(manager.stop())
    assert not any(item["name"] == "implicit-owner-tool" for item in registry.get_tools())


def test_non_strict_registration_failure_discards_partial_contributions(
    tmp_path: Path,
):
    broken_dir = tmp_path / "extensions" / "broken"
    dependent_dir = tmp_path / "extensions" / "dependent"
    _write_manifest(broken_dir, "broken")
    _write_manifest(dependent_dir, "dependent", ["broken"])
    (broken_dir / "extension.toml").write_text(
        (broken_dir / "extension.toml").read_text(encoding="utf-8")
        + f'\nbackend = "{__name__}:_create_broken_registration_extension"\n',
        encoding="utf-8",
    )

    manager = ExtensionManager(
        tmp_path,
        enabled=["dependent"],
        discover_entry_points=False,
    )

    statuses = {item["id"]: item for item in manager.get_statuses()}
    assert statuses["broken"]["status"] == "degraded"
    assert "register exploded" in statuses["broken"]["error"]
    assert statuses["dependent"]["status"] == "blocked"
    assert manager.routers == []
