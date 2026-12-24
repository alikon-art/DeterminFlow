from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fastapi import APIRouter

from src.extension_api import CoreRuntime, HealthCheckResult

class _InstalledExtension:
    manifest = SimpleNamespace(
        extension_id="installed-demo",
        name="Installed Demo",
        version="1.0.0",
        api_version="1",
        description="",
        dependencies=(),
        backend="",
        frontend="",
        capabilities=(),
        base_path=None,
        resources={},
    )

    def register(self, registrar) -> None:
        return None

    async def start(self, runtime) -> None:
        return None

    async def stop(self) -> None:
        return None


class _UnhealthyExtension:
    def register(self, registrar) -> None:
        registrar.add_health_check(
            lambda runtime: HealthCheckResult(False, "dependency unavailable")
        )

    async def start(self, runtime) -> None:
        return None

    async def stop(self) -> None:
        return None


def _create_unhealthy_extension() -> _UnhealthyExtension:
    return _UnhealthyExtension()


_test_router = APIRouter()


@_test_router.get("/api/test-extension/ping")
async def _test_extension_ping():
    return {"ok": True}


class _RoutedUnhealthyExtension(_UnhealthyExtension):
    def register(self, registrar) -> None:
        registrar.add_router(_test_router)
        super().register(registrar)


def _create_routed_unhealthy_extension() -> _RoutedUnhealthyExtension:
    return _RoutedUnhealthyExtension()


class _BrokenRegistrationExtension:
    def register(self, registrar) -> None:
        registrar.add_router(_test_router)
        raise RuntimeError("register exploded")


def _create_broken_registration_extension() -> _BrokenRegistrationExtension:
    return _BrokenRegistrationExtension()


_lifecycle_events: list[str] = []


class _TrackedUnhealthyExtension:
    def register(self, registrar) -> None:
        registrar.add_health_check(
            lambda runtime: HealthCheckResult(False, "base unavailable")
        )
        registrar.add_tool_contributor(
            lambda registry, runtime: _lifecycle_events.append("base:tool")
        )

    async def start(self, runtime) -> None:
        _lifecycle_events.append("base:start")

    async def stop(self) -> None:
        _lifecycle_events.append("base:stop")


class _TrackedDependentExtension:
    def register(self, registrar) -> None:
        return None

    async def start(self, runtime) -> None:
        _lifecycle_events.append("dependent:start")

    async def stop(self) -> None:
        _lifecycle_events.append("dependent:stop")


class _TrackedProcessExtension:
    def register(self, registrar) -> None:
        return None

    async def start(self, runtime) -> None:
        _lifecycle_events.append("process:start")

    async def stop(self) -> None:
        _lifecycle_events.append("process:stop")


def _create_tracked_process_extension() -> _TrackedProcessExtension:
    return _TrackedProcessExtension()


class _SlowTrackedDependentExtension:
    def register(self, registrar) -> None:
        return None

    async def start(self, runtime) -> None:
        _lifecycle_events.append("slow:start")
        await runtime.services["exit_dependency"]()
        _lifecycle_events.append("slow:start-done")

    async def stop(self) -> None:
        _lifecycle_events.append("slow:stop")


def _create_slow_tracked_dependent_extension() -> _SlowTrackedDependentExtension:
    return _SlowTrackedDependentExtension()


def _create_tracked_unhealthy_extension() -> _TrackedUnhealthyExtension:
    return _TrackedUnhealthyExtension()


def _create_tracked_dependent_extension() -> _TrackedDependentExtension:
    return _TrackedDependentExtension()


class _FailingToolExtension:
    def register(self, registrar) -> None:
        registrar.add_tool_contributor(self._register_tool)

    @staticmethod
    def _register_tool(registry, runtime) -> None:
        registry.registered.append("tool-extension")
        raise RuntimeError("tool registration exploded")

    async def start(self, runtime) -> None:
        _lifecycle_events.append("tool:start")

    async def stop(self) -> None:
        _lifecycle_events.append("tool:stop")


def _create_failing_tool_extension() -> _FailingToolExtension:
    return _FailingToolExtension()


class _ImplicitOwnerToolExtension:
    def register(self, registrar) -> None:
        registrar.add_tool_contributor(self._register_tool)

    @staticmethod
    def _register_tool(registry, runtime) -> None:
        assert runtime.tool_registry is registry
        registry.register("implicit-owner-tool", "test", {})

    async def start(self, runtime) -> None:
        return None

    async def stop(self) -> None:
        return None


def _create_implicit_owner_tool_extension() -> _ImplicitOwnerToolExtension:
    return _ImplicitOwnerToolExtension()


def _write_manifest(path: Path, extension_id: str, dependencies: list[str] | None = None) -> None:
    path.mkdir(parents=True)
    dependency_values = ", ".join(f'"{item}"' for item in dependencies or [])
    (path / "extension.toml").write_text(
        "\n".join([
            "[extension]",
            f'id = "{extension_id}"',
            f'name = "{extension_id}"',
            'version = "1.0.0"',
            'api_version = "1"',
            f"dependencies = [{dependency_values}]",
        ]),
        encoding="utf-8",
    )


class _FakeToolRegistry:
    def __init__(self):
        self.unregistered: list[str] = []
        self.registered: list[str] = []

    def unregister_owner(self, owner: str) -> None:
        self.unregistered.append(owner)
        if owner == "tool-extension":
            self.registered.clear()


def _runtime(tool_registry=None, *, services=None) -> CoreRuntime:
    return CoreRuntime(
        app=object(),
        session_manager=object(),
        workflow_runtime=object(),
        tool_registry=tool_registry or _FakeToolRegistry(),
        event_publisher=None,
        services=services or {},
    )
