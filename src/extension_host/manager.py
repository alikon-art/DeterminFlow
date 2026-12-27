"""Project-level extension discovery and lifecycle management."""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import logging
import os
import shutil
import sys
from contextlib import nullcontext
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable

from src.environment import get_determinflow_env
from src.extension_api.models import (
    EXTENSION_API_VERSION,
    CoreRuntime,
    ExtensionManifest,
    HealthCheckResult,
    PromptContextRequest,
    PromptContribution,
)
from src.extension_api.registrar import (
    ExtensionContributions,
    ExtensionRegistrar,
    OwnedPath,
)
from src.session_runtime.registry import SessionRuntimeRegistry
from src.plugin_system import (
    PluginStore,
    install_applied_plugin_requirements,
)

from .lifecycle import load_extension_lifecycle, run_extension_lifecycle
from .manifest import SUPPORTED_RESOURCE_TYPES, parse_extension_manifest
from .plugin_config import (
    PluginConfigStore,
    load_settings_schema,
    prepare_applied_plugin_configs,
    runtime_plugin_settings,
    settings_environment,
)
from .plugin_management import PluginManagement
from .resource_ids import ResourceIdResolver
from .resource_preparation import (
    build_plugin_resource_plan,
    prepare_plugin_resources,
)
from .resource_validation import validate_file_resources
from .runtime_failure import (
    RuntimeStartBlocked,
    cleanup_blocked_start,
    ensure_runtime_start_allowed,
    reload_runtime_resource_managers,
)
from .source_config import load_plugin_sources
from .tool_registry import ExtensionToolRegistry
from .workflow_provisioning import provision_plugin_workflows
from .executor_plane import ExtensionExecutorPlaneMixin

logger = logging.getLogger(__name__)

from .manager_registration import (
    EXTENSION_BLOCKED,
    EXTENSION_DEGRADED,
    EXTENSION_DISABLED,
    EXTENSION_DISCOVERED,
    EXTENSION_LOADED,
    EXTENSION_MISSING,
    EXTENSION_RUNNING,
    EXTENSION_STARTING,
    ExtensionManagerRegistrationMixin,
    _ENTRY_POINT_GROUPS,
    _JSON_RESOURCE_SCHEMAS,
    _ResourceOnlyExtension,
    _SUPPORTED_RESOURCE_TYPES,
)


class ExtensionManager(
    ExtensionManagerRegistrationMixin,
    ExtensionExecutorPlaneMixin,
):
    """Owns discovery, dependency ordering, registration and lifecycle."""

    def __init__(
        self,
        base_dir: Path,
        *,
        config_file: Path | None = None,
        data_dir: Path | None = None,
        workflows_dir: Path | None = None,
        enabled: Iterable[str] | None = None,
        discover_entry_points: bool = True,
        plugins_dir: Path | None = None,
        plugin_store: PluginStore | None = None,
        reuse_prepared_resources: bool = False,
    ):
        self._reuse_prepared_resources = reuse_prepared_resources
        self.base_dir = Path(base_dir).resolve()
        self.data_dir = Path(data_dir or self.base_dir / "data").resolve()
        self.extensions_dir = self.base_dir / "extensions"
        self.config_file = Path(
            config_file or self.base_dir / "config" / "extensions.json"
        ).resolve()
        self.config_dir = self.config_file.parent
        self.plugin_source_file = self.config_dir / "plugin-sources.json"
        self.plugin_sources = tuple(
            load_plugin_sources(self.plugin_source_file)
        )
        self.workflows_dir = Path(
            workflows_dir or self.base_dir / "data" / "workflows"
        ).resolve()
        if plugin_store is not None:
            self.plugin_store = plugin_store
            self.plugins_dir = plugin_store.root
        else:
            self.plugins_dir = Path(
                plugins_dir or self.base_dir / "data" / "plugins"
            ).resolve()
            self.plugin_store = PluginStore(
                self.plugins_dir,
                official_sources=(
                    source.url
                    for source in self.plugin_sources
                    if source.kind == "official"
                ),
                official_source_mirrors={
                    source.url: source.mirrors
                    for source in self.plugin_sources
                    if source.kind == "official"
                },
                source_registries={
                    source.url: source.registry
                    for source in self.plugin_sources
                    if source.registry is not None
                },
            )
        self._applied_plugin_records = (
            self.plugin_store.read_lock()
            if reuse_prepared_resources else self.plugin_store.apply_pending()
        )
        self.plugin_config_store = PluginConfigStore(self.plugins_dir / "config")
        self.plugin_data_dir = self.plugins_dir / "data"
        self.plugin_runtime_resources_dir = self.plugins_dir / "runtime-resources"
        self.resource_resolver = ResourceIdResolver()
        self.contributions = ExtensionContributions()
        self.session_runtime_registry = SessionRuntimeRegistry(owner_is_running=self.is_running)
        self._manifests: dict[str, ExtensionManifest] = {}
        self._extensions: dict[str, Any] = {}
        self._entry_points: dict[str, Any] = {}
        self._states: dict[str, dict[str, Any]] = {}
        self._load_order: list[str] = []
        self._runtime: CoreRuntime | None = None
        self._registered_tool_owners: set[str] = set()
        self._started_extensions: set[str] = set()
        self._executor_active_owners: set[str] = set()
        self._executor_runtime_owners: set[str] = set()
        self._executor_started_extensions: set[str] = set()
        self._executor_registered_tool_owners: set[str] = set()
        self._strict_startup = False
        self._configured_enabled: list[str] = []
        self._missing_enabled: set[str] = set()

        self._discover_local_manifests()
        self._discover_installed_manifests()
        if discover_entry_points:
            self._discover_entry_points()
        requested = self._resolve_enabled(enabled)
        self._load_order = self._resolve_dependencies(requested)
        (
            self._applied_plugin_configs,
            self.applied_plugin_config_store,
        ) = prepare_applied_plugin_configs(
            self.plugin_config_store,
            self._manifests,
            self._load_order,
            snapshot_root=self.plugins_dir / "runtime-config",
            on_error=lambda owner, exc: self._set_state(
                owner, EXTENSION_DEGRADED, f"Plugin 配置无效: {exc}"
            ),
            strict=self._strict_startup,
        )
        try:
            install_applied_plugin_requirements(
                self._manifests,
                (
                    owner
                    for owner in self._load_order
                    if owner in self._applied_plugin_records
                    and owner in self._applied_plugin_configs
                ),
                on_error=lambda owner, exc: self._set_state(
                    owner, EXTENSION_DEGRADED, str(exc)
                ),
                strict=self._strict_startup,
            )
            self._load_and_register()
            self.plugin_management = PluginManagement(self)
        except Exception:
            shutil.rmtree(
                self.applied_plugin_config_store.root,
                ignore_errors=True,
            )
            raise

    def _discover_local_manifests(self) -> None:
        if not self.extensions_dir.exists():
            return
        for manifest_path in sorted(self.extensions_dir.glob("*/extension.toml")):
            self._discover_manifest(manifest_path)

    def _discover_installed_manifests(self) -> None:
        for manifest_path in self.plugin_store.installed_manifest_paths():
            self._discover_manifest(
                manifest_path,
                replace_existing=True,
                use_applied_prefix=True,
            )

    def _discover_manifest(
        self,
        manifest_path: Path,
        *,
        replace_existing: bool = False,
        use_applied_prefix: bool = False,
    ) -> None:
        extension_id = manifest_path.parent.name.replace("_", "-")
        try:
            manifest = parse_extension_manifest(manifest_path)
            extension_id = manifest.extension_id
            if use_applied_prefix:
                record = self._applied_plugin_records.get(extension_id)
                if record is None:
                    raise ValueError(
                        f"Plugin lock 缺少已应用记录: {extension_id}"
                    )
                manifest = replace(
                    manifest,
                    resource_prefix=record.resource_prefix,
                )
            if extension_id in self._manifests and not replace_existing:
                raise ValueError(f"重复扩展 ID: {extension_id}")
        except Exception as exc:
            error = f"扩展清单无效: {manifest_path}: {exc}"
            if extension_id in self._manifests:
                self._set_state(extension_id, EXTENSION_DEGRADED, error)
            else:
                self._manifests[extension_id] = ExtensionManifest(
                    extension_id=extension_id,
                    name=extension_id,
                    version="0.0.0",
                    base_path=manifest_path.parent.resolve(),
                )
                self._states[extension_id] = {
                    "status": EXTENSION_DEGRADED,
                    "error": error,
                }
            logger.warning(error, exc_info=True)
            return

        self._manifests[extension_id] = manifest
        self._states[extension_id] = {
            "status": EXTENSION_DISABLED,
            "error": "",
        }

    def _discover_entry_points(self) -> None:
        for group in _ENTRY_POINT_GROUPS:
            try:
                entry_points = metadata.entry_points(group=group)
            except TypeError:
                entry_points = metadata.entry_points().get(group, [])
            for entry_point in entry_points:
                extension_id = str(entry_point.name).strip()
                if not extension_id:
                    raise ValueError("Extension entry point 缺少名称")
                if extension_id in self._manifests:
                    logger.debug(
                        "更高优先级的扩展定义覆盖 entry point: %s (%s)",
                        extension_id,
                        group,
                    )
                    continue
                distribution = getattr(entry_point, "dist", None)
                self._manifests[extension_id] = ExtensionManifest(
                    extension_id=extension_id,
                    name=extension_id,
                    version=str(getattr(distribution, "version", "0.0.0")),
                    description="Installed Python extension",
                )
                self._entry_points[extension_id] = entry_point
                self._states[extension_id] = {
                    "status": EXTENSION_DISABLED,
                    "error": "",
                }

    def _load_entry_point(self, extension_id: str) -> None:
        entry_point = self._entry_points.get(extension_id)
        if entry_point is None or extension_id in self._extensions:
            return
        loaded = entry_point.load()
        extension = loaded() if callable(loaded) else loaded
        manifest = extension.manifest
        if manifest.extension_id != extension_id:
            raise ValueError(
                f"Extension entry point 名称必须等于 manifest ID: "
                f"{extension_id} != {manifest.extension_id}"
            )
        self._manifests[extension_id] = manifest
        self._extensions[extension_id] = extension

    def _resolve_enabled(self, enabled: Iterable[str] | None) -> list[str]:
        config = {}
        if self.config_file.exists():
            with self.config_file.open("r", encoding="utf-8") as handle:
                config = json.load(handle)
        self._strict_startup = bool(config.get("strict_startup", False))

        env_value = get_determinflow_env("EXTENSIONS")
        if enabled is not None:
            requested = list(enabled)
        elif env_value is not None:
            normalized = env_value.strip().lower()
            requested = [] if normalized in {"", "none", "off"} else [
                item.strip() for item in env_value.split(",") if item.strip()
            ]
        else:
            requested = list(config.get("enabled", []))

        requested = list(dict.fromkeys(requested))
        if any(not isinstance(item, str) or not item.strip() for item in requested):
            raise ValueError("extensions.enabled 必须是非空字符串数组")
        requested = [item.strip() for item in requested]
        self._configured_enabled = requested
        unknown = sorted(set(requested) - set(self._manifests))
        if unknown:
            if self._strict_startup:
                raise ValueError(f"配置启用了未知扩展: {', '.join(unknown)}")
            self._missing_enabled.update(unknown)
            for extension_id in unknown:
                self._manifests[extension_id] = ExtensionManifest(
                    extension_id=extension_id,
                    name=extension_id,
                    version="0.0.0",
                )
                self._states[extension_id] = {
                    "status": EXTENSION_MISSING,
                    "error": "已配置启用，但 Plugin 尚未安装",
                }
            logger.warning("已配置但未安装的 Plugin: %s", ", ".join(unknown))
        return [item for item in requested if item not in self._missing_enabled]























    async def start(self, runtime: CoreRuntime) -> None:
        self._runtime = runtime
        for extension_id in self._load_order:
            if self._states[extension_id]["status"] != EXTENSION_LOADED:
                continue
            dependency_error = self._dependency_error(
                extension_id,
                required_status=EXTENSION_RUNNING,
            )
            if dependency_error:
                self._set_state(
                    extension_id,
                    EXTENSION_BLOCKED,
                    dependency_error,
                )
                continue

            extension = self._extensions[extension_id]
            self._set_state(extension_id, EXTENSION_STARTING)
            try:
                manifest = self._manifests[extension_id]
                lifecycle = (
                    load_extension_lifecycle(
                        manifest.base_path / "extension.toml"
                    )
                    if manifest.base_path is not None
                    else None
                )
                record = self._applied_plugin_records.get(extension_id)
                lifecycle_revision = (
                    record.active_revision.commit
                    if record is not None
                    else manifest.version
                )
                await run_extension_lifecycle(
                    lifecycle,
                    owner=extension_id,
                    plugin_dir=manifest.base_path or self.base_dir,
                    config_file=self.applied_plugin_config_store.path_for(
                        extension_id
                    ),
                    data_dir=self.plugin_data_dir / extension_id,
                    base_dir=self.base_dir,
                    plugin_revision=lifecycle_revision,
                    environment=self.plugin_environment(extension_id),
                )
                ensure_runtime_start_allowed(
                    self, extension_id, EXTENSION_RUNNING, EXTENSION_BLOCKED
                )
                agent_manager = runtime.services.get("agent_config_manager")
                startup_lookup = getattr(agent_manager, "startup_lookup", None)
                agent_scope = (
                    startup_lookup(extension_id)
                    if startup_lookup and any(
                        layer.owner == extension_id for layer in self.resource_paths("agents")
                    )
                    else nullcontext()
                )
                with agent_scope:
                    self._started_extensions.add(extension_id)
                    await extension.start(self._owner_runtime(extension_id, runtime))
                    ensure_runtime_start_allowed(
                        self, extension_id, EXTENSION_RUNNING, EXTENSION_BLOCKED
                    )
                    await self._run_health_checks(extension_id, runtime)
                    ensure_runtime_start_allowed(
                        self, extension_id, EXTENSION_RUNNING, EXTENSION_BLOCKED
                    )
                    await self._register_owner_tools(extension_id, runtime)
                    ensure_runtime_start_allowed(
                        self, extension_id, EXTENSION_RUNNING, EXTENSION_BLOCKED
                    )
                self._set_state(extension_id, EXTENSION_RUNNING)
            except RuntimeStartBlocked:
                await cleanup_blocked_start(
                    self, extension_id, runtime, EXTENSION_BLOCKED
                )
            except Exception as exc:
                await self._degrade_runtime_extension(extension_id, exc, runtime)
                if self._strict_startup:
                    raise

    def plugin_environment(self, owner: str) -> dict[str, str]:
        manifest = self._manifests[owner]
        schema = None
        if manifest.settings_schema and manifest.base_path is not None:
            schema = load_settings_schema(
                manifest.base_path,
                manifest.settings_schema,
            )
        return settings_environment(
            self._applied_plugin_configs.get(owner, {}),
            schema=schema,
        )

    def _owner_runtime(self, owner: str, runtime: CoreRuntime) -> CoreRuntime:
        manifest = self._manifests[owner]
        plugin_config = dict(self._applied_plugin_configs.get(owner, {}))
        if manifest.settings_schema and manifest.base_path is not None:
            plugin_config = runtime_plugin_settings(
                load_settings_schema(
                    manifest.base_path,
                    manifest.settings_schema,
                ),
                plugin_config,
            )
        services = dict(runtime.services)
        services.pop("resource_resolver", None)
        account_session = services.pop("_official_account_session", None)
        applied_record = self._applied_plugin_records.get(owner)
        if (
            owner == "public-api"
            and applied_record is not None
            and applied_record.trust == "official"
            and account_session is not None
        ):
            services["account_session"] = account_session
        services.update({
            "plugin_config": plugin_config,
            "plugin_config_file": self.applied_plugin_config_store.path_for(owner),
            "plugin_data_dir": self.plugin_data_dir / owner,
            "plugin_dir": manifest.base_path,
        })
        return replace(
            runtime,
            tool_registry=ExtensionToolRegistry(runtime.tool_registry, owner),
            services=services,
            resource_owner=owner, resource_dependencies=manifest.dependencies,
            resource_resolver=self.resource_resolver,
        )

    async def stop(self) -> None:
        runtime = self._runtime
        for extension_id in reversed(self._load_order):
            if runtime is not None:
                self._unregister_owner_tools(extension_id, runtime)
                self._registered_tool_owners.discard(extension_id)
            if extension_id not in self._started_extensions:
                if (
                    extension_id in self._extensions
                    and self._states[extension_id]["status"] == EXTENSION_BLOCKED
                ):
                    self._set_state(extension_id, EXTENSION_LOADED)
                continue
            self._started_extensions.discard(extension_id)
            extension = self._extensions[extension_id]
            try:
                await extension.stop()
                self._set_state(extension_id, EXTENSION_LOADED)
            except Exception as exc:
                self._set_state(extension_id, EXTENSION_DEGRADED, f"扩展关闭失败: {exc}")
                logger.warning("扩展关闭失败: %s: %s", extension_id, exc, exc_info=True)
        self._runtime = None
        shutil.rmtree(self.applied_plugin_config_store.root, ignore_errors=True)

    async def build_prompt_context(self, request: PromptContextRequest) -> str:
        contributions: list[PromptContribution] = []
        for owner, provider in self.contributions.prompt_context_providers:
            if not self._runtime_hooks_enabled(owner):
                continue
            try:
                value = await provider.provide(request)
                if isinstance(value, str):
                    value = PromptContribution(value)
                if value and value.content.strip():
                    contributions.append(value)
            except Exception:
                logger.warning("扩展 Prompt 上下文获取失败: %s", owner, exc_info=True)
        contributions.sort(key=lambda item: item.order)
        return "\n\n".join(item.content.strip() for item in contributions)

    async def notify_session_end(self, session: Any) -> None:
        calls = []
        for owner, hook in self.contributions.session_hooks:
            if not self._runtime_hooks_enabled(owner):
                continue
            async def invoke(current_owner: str = owner, current_hook: Any = hook) -> None:
                try:
                    await current_hook.on_session_end(session)
                except Exception:
                    logger.debug("扩展 Session Hook 失败: %s", current_owner, exc_info=True)
            calls.append(invoke())
        if calls:
            await asyncio.gather(*calls)

    def get_statuses(self) -> list[dict[str, Any]]:
        result = []
        for extension_id, manifest in sorted(self._manifests.items()):
            state = self._states[extension_id]
            result.append({
                "id": extension_id,
                "name": manifest.name,
                "version": manifest.version,
                "description": manifest.description,
                "enabled": extension_id in self._load_order,
                "status": state["status"],
                "error": state["error"],
                "dependencies": list(manifest.dependencies),
                "capabilities": list(manifest.capabilities),
                "resource_prefix": manifest.resource_prefix,
                "frontend": manifest.frontend,
                "header_status": (
                    {
                        "endpoint": manifest.header_status.endpoint,
                        "refresh_endpoint": manifest.header_status.refresh_endpoint,
                    }
                    if getattr(manifest, "header_status", None) is not None
                    else None
                ),
                "right_pane": (
                    {
                        "label": manifest.right_pane.label,
                        "icon": manifest.right_pane.icon,
                    }
                    if getattr(manifest, "right_pane", None) is not None
                    else None
                ),
            })
        return result

    def provision_workflows(self, target_root: Path) -> list[str]:
        """Synchronize extension workflows and report preserved orphan files."""
        return provision_plugin_workflows(
            self.resource_paths("workflows"),
            target_root,
            active_owners=set(self._load_order),
        )

    @staticmethod
    def _read_marker(path: Path) -> dict:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def workflow_owner_enabled(self, workflow_dir: Path) -> bool:
        marker = self._read_marker(workflow_dir / ".extension.json")
        owner = marker.get("owner")
        return marker.get("active", True) is not False and (
            not owner or self.is_running(owner)
        )

    def workflow_environment(self, workflow_id: str) -> dict[str, str]:
        """Return the owning Plugin's applied environment for one Workflow."""
        workflow_dir = self.workflows_dir / workflow_id
        try:
            workflow_dir.resolve().relative_to(self.workflows_dir)
        except ValueError:
            return {}
        marker = self._read_marker(workflow_dir / ".extension.json")
        owner = str(marker.get("owner", ""))
        if not owner or not self.is_running(owner):
            return {}
        return self.plugin_environment(owner)
