"""扩展注册、资源校验与运行时降级。"""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import shutil
import sys
from typing import Any

from src.extension_api.models import (
    EXTENSION_API_VERSION,
    CoreRuntime,
    ExtensionManifest,
    HealthCheckResult,
)
from src.extension_api.registrar import (
    ExtensionContributions,
    ExtensionRegistrar,
    OwnedPath,
)
from .manifest import SUPPORTED_RESOURCE_TYPES
from .resource_preparation import (
    build_plugin_resource_plan,
    prepare_plugin_resources,
)
from .resource_validation import validate_file_resources
from .runtime_failure import (
    reload_runtime_resource_managers,
)

logger = logging.getLogger("src.extension_host.manager")


_SUPPORTED_RESOURCE_TYPES = SUPPORTED_RESOURCE_TYPES
_ENTRY_POINT_GROUPS = ("determinflow.extensions", "ai_company.extensions")


EXTENSION_DISABLED = "disabled"
EXTENSION_DISCOVERED = "discovered"
EXTENSION_LOADED = "loaded"
EXTENSION_STARTING = "starting"
EXTENSION_RUNNING = "running"
EXTENSION_DEGRADED = "degraded"
EXTENSION_BLOCKED = "blocked"
EXTENSION_MISSING = "missing"

_JSON_RESOURCE_SCHEMAS = {
    "agents": ("agents_config.json", ("agents",), ()),
    "prompts": ("prompts_config.json", ("agents",), ()),
    "skills": (
        "skills_config.json",
        ("skills", "skill_configs"),
        ("groups",),
    ),
    "rules": (
        "rules_config.json",
        ("rules", "rule_configs"),
        ("groups",),
    ),
    "preset_phrases": ("preset_phrases.json", (), ("phrases",)),
}
class _ResourceOnlyExtension:
    def __init__(self, manifest: ExtensionManifest):
        self.manifest = manifest

    def register(self, registrar: ExtensionRegistrar) -> None:
        return None

    async def start(self, runtime: CoreRuntime) -> None:
        return None

    async def stop(self) -> None:
        return None


class ExtensionManagerRegistrationMixin:
    def _resolve_dependencies(self, requested: list[str]) -> list[str]:
        order: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(extension_id: str) -> None:
            if extension_id in visited:
                return
            if extension_id in visiting:
                error = f"扩展依赖形成环: {extension_id}"
                if self._strict_startup:
                    raise ValueError(error)
                self._set_state(extension_id, EXTENSION_DEGRADED, error)
                return
            manifest = self._manifests.get(extension_id)
            if manifest is None:
                if self._strict_startup:
                    raise ValueError(f"缺少扩展依赖: {extension_id}")
                self._manifests[extension_id] = ExtensionManifest(
                    extension_id=extension_id,
                    name=extension_id,
                    version="0.0.0",
                )
                self._states[extension_id] = {
                    "status": EXTENSION_MISSING,
                    "error": "被已启用 Plugin 依赖，但尚未安装",
                }
                visited.add(extension_id)
                return
            if self._states[extension_id]["status"] == EXTENSION_DEGRADED:
                visited.add(extension_id)
                order.append(extension_id)
                if self._strict_startup:
                    raise ValueError(self._states[extension_id]["error"])
                return
            visiting.add(extension_id)
            try:
                self._load_entry_point(extension_id)
                manifest = self._manifests[extension_id]
                if manifest.api_version != EXTENSION_API_VERSION:
                    raise ValueError(
                        f"扩展 {extension_id} API 版本不兼容: "
                        f"{manifest.api_version} != {EXTENSION_API_VERSION}"
                    )
            except Exception as exc:
                visiting.remove(extension_id)
                visited.add(extension_id)
                order.append(extension_id)
                self._set_state(
                    extension_id,
                    EXTENSION_DEGRADED,
                    f"扩展加载失败: {exc}",
                )
                logger.warning(
                    "扩展加载降级: %s: %s",
                    extension_id,
                    exc,
                    exc_info=True,
                )
                if self._strict_startup:
                    raise
                return

            for dependency in manifest.dependencies:
                visit(dependency)
            visiting.remove(extension_id)
            visited.add(extension_id)
            order.append(extension_id)
            if self._states[extension_id]["status"] == EXTENSION_DISABLED:
                self._set_state(extension_id, EXTENSION_DISCOVERED)

        for extension_id in requested:
            visit(extension_id)
        return order

    @staticmethod
    def _load_backend(spec: str) -> Any:
        module_name, separator, attribute = spec.partition(":")
        if not separator or not module_name or not attribute:
            raise ValueError(f"无效 backend entrypoint: {spec}")
        loaded = getattr(importlib.import_module(module_name), attribute)
        return loaded() if callable(loaded) else loaded

    def _load_and_register(self) -> None:
        for extension_id in self._load_order:
            if self._states[extension_id]["status"] == EXTENSION_DEGRADED:
                continue
            dependency_error = self._dependency_error(
                extension_id,
                required_status=EXTENSION_LOADED,
            )
            if dependency_error:
                self._set_state(
                    extension_id,
                    EXTENSION_BLOCKED,
                    dependency_error,
                )
                continue

            manifest = self._manifests[extension_id]
            pending = ExtensionContributions()
            try:
                extension = self._extensions.get(extension_id)
                if extension is None:
                    if manifest.base_path is not None:
                        plugin_path = str(manifest.base_path)
                        if plugin_path not in sys.path:
                            sys.path.append(plugin_path)
                    extension = (
                        self._load_backend(manifest.backend)
                        if manifest.backend
                        else _ResourceOnlyExtension(manifest)
                    )
                    self._extensions[extension_id] = extension
                registrar = ExtensionRegistrar(manifest, pending)
                self._register_manifest_resources(manifest, registrar)
                extension.register(registrar)
                revision = self.resource_revision(extension_id)
                if (
                    manifest.resource_prefix
                    or extension_id in self._applied_plugin_records
                ):
                    prepared = prepare_plugin_resources(
                        manifest,
                        pending.resource_paths,
                        runtime_root=self.plugin_runtime_resources_dir,
                        resolver=self.resource_resolver,
                        revision=revision,
                        read_only=self._reuse_prepared_resources,
                    )
                    pending.resource_paths = prepared.paths
                else:
                    self.resource_resolver.register(
                        build_plugin_resource_plan(
                            manifest,
                            pending.resource_paths,
                        )
                    )
                    pending.resource_paths = {
                        resource_type: [
                            OwnedPath(path.owner, path.path, revision)
                            for path in paths
                        ]
                        for resource_type, paths
                        in pending.resource_paths.items()
                    }
                self._validate_pending_resources(pending)
                self.session_runtime_registry.register_plugin(
                    extension_id, (runtime for _, runtime in pending.session_runtimes),
                )
            except Exception as exc:
                self.resource_resolver.unregister(extension_id)
                shutil.rmtree(
                    self.plugin_runtime_resources_dir / extension_id,
                    ignore_errors=True,
                )
                self._extensions.pop(extension_id, None)
                self._set_state(
                    extension_id,
                    EXTENSION_DEGRADED,
                    f"扩展注册失败: {exc}",
                )
                logger.warning(
                    "扩展注册降级: %s: %s",
                    extension_id,
                    exc,
                    exc_info=True,
                )
                if self._strict_startup:
                    raise
                continue

            self._merge_contributions(pending)
            self._set_state(extension_id, EXTENSION_LOADED)

    def _set_state(self, extension_id: str, status: str, error: str = "") -> None:
        self._states[extension_id] = {"status": status, "error": error}

    def _dependency_error(
        self,
        extension_id: str,
        *,
        required_status: str,
    ) -> str:
        manifest = self._manifests[extension_id]
        for dependency in manifest.dependencies:
            state = self._states.get(dependency, {})
            if state.get("status") == required_status:
                continue
            dependency_status = state.get("status", "missing")
            dependency_error = state.get("error", "")
            details = f": {dependency_error}" if dependency_error else ""
            return (
                f"依赖扩展 {dependency} 未处于 {required_status} 状态 "
                f"({dependency_status}){details}"
            )
        return ""

    def _merge_contributions(self, pending: ExtensionContributions) -> None:
        self.contributions.routers.extend(pending.routers)
        self.contributions.tool_contributors.extend(pending.tool_contributors)
        self.contributions.prompt_context_providers.extend(
            pending.prompt_context_providers
        )
        self.contributions.session_hooks.extend(pending.session_hooks)
        self.contributions.session_runtimes.extend(pending.session_runtimes)
        self.contributions.health_checks.extend(pending.health_checks)
        for resource_type, paths in pending.resource_paths.items():
            self.contributions.resource_paths.setdefault(resource_type, []).extend(paths)

    def _validate_pending_resources(
        self,
        pending: ExtensionContributions,
    ) -> None:
        from src.resources.config_paths import resource_config_dir

        from .resources import LayeredJsonConfig

        unknown_resources = sorted(
            set(pending.resource_paths) - _SUPPORTED_RESOURCE_TYPES
        )
        if unknown_resources:
            raise ValueError(
                "未知资源类型: " + ", ".join(unknown_resources)
            )

        for resource_type, schema in _JSON_RESOURCE_SCHEMAS.items():
            pending_paths = pending.resource_paths.get(resource_type, [])
            if not pending_paths:
                continue
            filename, dict_sections, list_sections = schema
            existing_paths = self.contributions.resource_paths.get(resource_type, [])
            config_dir = resource_config_dir(self.config_dir) if resource_type == "agents" else self.config_dir
            store = LayeredJsonConfig(
                config_dir / filename,
                [*existing_paths, *pending_paths],
                dict_sections=dict_sections,
                list_sections=list_sections,
            )
            store.validate_sources()

        self._validate_workflow_resources(pending)
        validate_file_resources(self.data_dir, self.contributions, pending)

    def _validate_workflow_resources(
        self,
        pending: ExtensionContributions,
    ) -> None:
        from src.workflow.definition import WorkflowDef

        pending_roots = pending.resource_paths.get("workflows", [])
        if not pending_roots:
            return

        claimed: dict[str, str] = {}
        existing_roots = self.contributions.resource_paths.get("workflows", [])
        for owned_root in [*existing_roots, *pending_roots]:
            if not owned_root.path.is_dir():
                raise ValueError(
                    f"扩展 {owned_root.owner} Workflow 资源必须是目录: "
                    f"{owned_root.path}"
                )
            for source_dir in sorted(owned_root.path.iterdir()):
                definition = source_dir / "definition.json"
                if not source_dir.is_dir() or not definition.exists():
                    continue
                existing_owner = claimed.get(source_dir.name)
                if existing_owner is not None:
                    raise ValueError(
                        f"扩展 Workflow 冲突: {source_dir.name} "
                        f"({existing_owner} vs {owned_root.owner})"
                    )
                document = json.loads(definition.read_text(encoding="utf-8"))
                if not isinstance(document, dict):
                    raise ValueError(f"Workflow definition 顶层必须是对象: {definition}")
                workflow = WorkflowDef.from_dict(document)
                if workflow.workflow_id != source_dir.name:
                    raise ValueError(
                        "Workflow definition ID 必须与目录名一致: "
                        f"{workflow.workflow_id} != {source_dir.name}"
                    )
                validation_errors = workflow.auto_pair_gateways() + workflow.validate()
                if validation_errors:
                    raise ValueError(
                        f"Workflow definition 校验失败: {definition}: "
                        + "；".join(validation_errors)
                    )
                claimed[source_dir.name] = owned_root.owner

                target_dir = self.workflows_dir / source_dir.name
                marker = self._read_marker(target_dir / ".extension.json")
                marker_owner = marker.get("owner")
                if marker_owner and marker_owner != owned_root.owner:
                    raise ValueError(
                        f"扩展 Workflow 冲突: {source_dir.name} "
                        f"({marker_owner} vs {owned_root.owner})"
                    )
                if (target_dir / "definition.json").exists() and not marker_owner:
                    raise ValueError(
                        f"扩展 Workflow 与用户/Core Workflow 冲突: "
                        f"{source_dir.name}"
                    )

    @staticmethod
    def _register_manifest_resources(
        manifest: ExtensionManifest,
        registrar: ExtensionRegistrar,
    ) -> None:
        for resource_type, configured_paths in manifest.resources.items():
            paths = configured_paths if isinstance(configured_paths, list) else [configured_paths]
            for configured_path in paths:
                registrar.add_resource_path(resource_type, configured_path)

    def resource_paths(self, resource_type: str) -> list[OwnedPath]:
        return list(self.contributions.resource_paths.get(resource_type, []))

    def resource_revision(self, extension_id: str) -> str:
        """Return the immutable revision backing one Plugin's resources."""
        record = self._applied_plugin_records.get(extension_id)
        if record is not None:
            revision = record.active_revision
            return f"{revision.commit}:{revision.content_sha256}"
        manifest = self._manifests.get(extension_id)
        if manifest is None:
            return ""
        return f"local:{manifest.version}"

    @property
    def routers(self) -> list[tuple[str, Any]]:
        return list(self.contributions.routers)

    def is_enabled(self, extension_id: str) -> bool:
        return extension_id in self._load_order

    def is_running(self, extension_id: str) -> bool:
        return self._states.get(extension_id, {}).get("status") == EXTENSION_RUNNING

    def get_state(self, extension_id: str) -> dict[str, Any]:
        state = self._states.get(extension_id)
        if state is None:
            return {"status": "missing", "error": "扩展不存在"}
        return dict(state)

    async def _register_owner_tools(
        self,
        owner: str,
        runtime: CoreRuntime,
    ) -> None:
        if owner in self._registered_tool_owners:
            return
        owner_runtime = self._owner_runtime(owner, runtime)
        for contributor_owner, contributor in self.contributions.tool_contributors:
            if contributor_owner != owner:
                continue
            result = contributor(owner_runtime.tool_registry, owner_runtime)
            if inspect.isawaitable(result):
                await result
        self._registered_tool_owners.add(owner)
        logger.info("扩展工具已注册: %s", owner)

    @staticmethod
    def _unregister_owner_tools(owner: str, runtime: CoreRuntime) -> None:
        unregister = getattr(runtime.tool_registry, "unregister_owner", None)
        if unregister is None:
            logger.warning("ToolRegistry 不支持按 owner 回滚: %s", owner)
            return
        unregister(owner)

    async def _deactivate_owner(self, owner: str, runtime: CoreRuntime) -> str:
        from src.session_runtime.deactivation import deactivate_runtime_owner

        self.session_runtime_registry.revoke_plugin(owner)
        self._unregister_owner_tools(owner, runtime)
        self._registered_tool_owners.discard(owner)

        cleanup_errors: list[str] = []
        await deactivate_runtime_owner(self.session_runtime_registry, owner, runtime.session_manager)
        if owner in self._started_extensions:
            self._started_extensions.discard(owner)
            try:
                await self._extensions[owner].stop()
            except Exception as exc:
                logger.warning("扩展失败清理异常: %s: %s", owner, exc, exc_info=True)
                cleanup_errors.append(f"Extension 清理失败: {exc}")
        return "".join(f"；{message}" for message in cleanup_errors)

    async def _degrade_runtime_extension(
        self,
        owner: str,
        exc: Exception,
        runtime: CoreRuntime,
    ) -> None:
        cleanup_error = await self._deactivate_owner(owner, runtime)
        self._set_state(owner, EXTENSION_DEGRADED, f"{exc}{cleanup_error}")
        reload_runtime_resource_managers(runtime)
        logger.warning("扩展降级: %s: %s", owner, exc, exc_info=True)

    async def _run_health_checks(self, owner: str, runtime: CoreRuntime) -> None:
        owner_runtime = self._owner_runtime(owner, runtime)
        for check_owner, check in self.contributions.health_checks:
            if check_owner != owner:
                continue
            result = check(owner_runtime)
            if inspect.isawaitable(result):
                result = await result
            if result is None or result is True:
                continue
            if isinstance(result, HealthCheckResult):
                if result.healthy:
                    continue
                message = result.message or "健康检查未通过"
            elif result is False:
                message = "健康检查未通过"
            else:
                raise TypeError(f"扩展 {owner} 返回了无效健康检查结果: {result!r}")
            raise RuntimeError(message)
