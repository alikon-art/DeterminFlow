"""插件包安装、更新与回滚。"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from .models import PluginLockRecord, PluginRevision
from .registry import (
    PluginRegistryConfig,
    PluginRegistryError,
    download_registry_package,
    extract_plugin_zip,
    fetch_signed_manifest,
    select_registry_plugin,
)


LOCK_SCHEMA_VERSION = 1


class PluginStoreError(RuntimeError):
    """Base error for package installation and lock operations."""


class InvalidPluginPackageError(PluginStoreError):
    """Raised when a checkout violates the package contract."""


class PluginStoreInstallMixin:
    def install(
        self,
        plugin_id: str,
        source: str,
        *,
        ref: str = "HEAD",
        subdirectory: str = "",
        resource_prefix: str | None = None,
        acknowledge_risk: bool = False,
        preflight: Callable[[Path], None] | None = None,
    ) -> PluginLockRecord:
        plugin_id = self._normalize_plugin_id(plugin_id)
        prefix_override = self._normalize_resource_prefix_override(
            resource_prefix
        )
        with self._mutex:
            records = self.read_lock()
            if plugin_id in records:
                raise PluginStoreError(f"plugin already installed: {plugin_id}")
            canonical_source, source_kind, clone_source = self.canonicalize_source(
                source
            )
            trust = self._require_source_trust(canonical_source, acknowledge_risk)
            normalized_subdirectory = self._validate_subdirectory(subdirectory)
            revision = self._materialize(
                plugin_id,
                canonical_source,
                clone_source,
                ref,
                normalized_subdirectory,
                preflight=preflight,
            )
            declared_resource_prefix = self._manifest_resource_prefix(revision)
            effective_resource_prefix = (
                declared_resource_prefix
                if prefix_override is None
                else prefix_override
            )
            self._ensure_resource_prefix_available(
                records,
                plugin_id,
                effective_resource_prefix,
            )
            record = PluginLockRecord(
                plugin_id=plugin_id,
                source=canonical_source,
                source_kind=source_kind,
                trust=trust,
                subdirectory=normalized_subdirectory,
                active_revision=revision,
                resource_prefix=effective_resource_prefix,
                resource_prefix_override=prefix_override,
                pending_action="install",
            )
            records[plugin_id] = record
            self._write_records(records)
            return record

    def update(
        self,
        plugin_id: str,
        *,
        ref: str = "HEAD",
        source: str | None = None,
        subdirectory: str | None = None,
        acknowledge_risk: bool = False,
        preflight: Callable[[Path], None] | None = None,
    ) -> PluginLockRecord:
        plugin_id = self._normalize_plugin_id(plugin_id)
        with self._mutex:
            records = self.read_lock()
            current = self._require_record(records, plugin_id)
            raw_source = source if source is not None else current.source
            canonical_source, source_kind, clone_source = self.canonicalize_source(
                raw_source
            )
            if canonical_source != current.source:
                raise PluginStoreError(
                    "plugin source cannot change during update; install it as a new package"
                )
            trust = self._require_source_trust(canonical_source, acknowledge_risk)
            normalized_subdirectory = (
                current.subdirectory
                if subdirectory is None
                else self._validate_subdirectory(subdirectory)
            )
            if normalized_subdirectory != current.subdirectory:
                raise PluginStoreError(
                    "plugin subdirectory cannot change during update"
                )
            revision = self._materialize(
                plugin_id,
                canonical_source,
                clone_source,
                ref,
                normalized_subdirectory,
                preflight=preflight,
            )
            declared_resource_prefix = self._manifest_resource_prefix(revision)
            effective_resource_prefix = (
                declared_resource_prefix
                if current.resource_prefix_override is None
                else current.resource_prefix_override
            )
            self._ensure_resource_prefix_available(
                records,
                plugin_id,
                effective_resource_prefix,
            )
            history = self._prepend_unique_revision(
                current.active_revision,
                current.history,
                exclude=revision,
            )
            record = PluginLockRecord(
                plugin_id=plugin_id,
                source=canonical_source,
                source_kind=source_kind,
                trust=trust,
                subdirectory=normalized_subdirectory,
                active_revision=revision,
                resource_prefix=effective_resource_prefix,
                resource_prefix_override=current.resource_prefix_override,
                history=history,
                pending_action="update",
            )
            records[plugin_id] = record
            self._write_records(records)
            return record

    def rollback(
        self,
        plugin_id: str,
        *,
        commit: str | None = None,
        preflight: Callable[[Path], None] | None = None,
    ) -> PluginLockRecord:
        plugin_id = self._normalize_plugin_id(plugin_id)
        with self._mutex:
            records = self.read_lock()
            current = self._require_record(records, plugin_id)
            if not current.history:
                raise PluginStoreError(f"plugin has no rollback revision: {plugin_id}")
            target = next(
                (
                    revision
                    for revision in current.history
                    if commit is None or revision.commit == commit
                ),
                None,
            )
            if target is None:
                raise PluginStoreError(
                    f"plugin rollback revision not found: {plugin_id}/{commit}"
                )
            if not Path(target.checkout_path).is_dir():
                raise PluginStoreError(
                    f"plugin rollback checkout is missing: {target.checkout_path}"
                )
            if preflight is not None:
                preflight(Path(target.checkout_path))
            declared_resource_prefix = self._manifest_resource_prefix(target)
            effective_resource_prefix = (
                declared_resource_prefix
                if current.resource_prefix_override is None
                else current.resource_prefix_override
            )
            self._ensure_resource_prefix_available(
                records,
                plugin_id,
                effective_resource_prefix,
            )
            remaining = tuple(item for item in current.history if item != target)
            history = self._prepend_unique_revision(
                current.active_revision,
                remaining,
                exclude=target,
            )
            record = PluginLockRecord(
                plugin_id=current.plugin_id,
                source=current.source,
                source_kind=current.source_kind,
                trust=current.trust,
                subdirectory=current.subdirectory,
                active_revision=target,
                resource_prefix=effective_resource_prefix,
                resource_prefix_override=current.resource_prefix_override,
                history=history,
                pending_action="rollback",
            )
            records[plugin_id] = record
            self._write_records(records)
            return record

    def mark_uninstall(self, plugin_id: str) -> PluginLockRecord:
        return self._set_pending_action(plugin_id, "remove")

    def apply_pending(self) -> dict[str, PluginLockRecord]:
        """Apply desired actions at process startup without deleting plugin data."""
        with self._mutex:
            current = self.read_lock()
            applied: dict[str, PluginLockRecord] = {}
            changed = False
            for plugin_id, record in current.items():
                if record.pending_remove:
                    changed = True
                    continue
                if record.pending_action is not None:
                    changed = True
                    record = PluginLockRecord(
                        plugin_id=record.plugin_id,
                        source=record.source,
                        source_kind=record.source_kind,
                        trust=record.trust,
                        subdirectory=record.subdirectory,
                        active_revision=record.active_revision,
                        resource_prefix=record.resource_prefix,
                        resource_prefix_override=record.resource_prefix_override,
                        history=record.history,
                        pending_action=None,
                    )
                applied[plugin_id] = record
            if changed:
                self._write_records(applied)
            return applied

    def cancel_uninstall(self, plugin_id: str) -> PluginLockRecord:
        return self._set_pending_action(plugin_id, None)

    def clear_pending_action(self, plugin_id: str) -> PluginLockRecord:
        return self._set_pending_action(plugin_id, None)

    def get(self, plugin_id: str) -> PluginLockRecord | None:
        return self.read_lock().get(self._normalize_plugin_id(plugin_id))

    def read_lock(self) -> dict[str, PluginLockRecord]:
        with self._mutex:
            if not self.lock_path.exists():
                return {}
            try:
                document = json.loads(self.lock_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise PluginStoreError(f"invalid plugin lock: {exc}") from exc
            if (
                not isinstance(document, dict)
                or document.get("schema_version") != LOCK_SCHEMA_VERSION
            ):
                raise PluginStoreError("invalid plugin lock schema")
            raw_plugins = document.get("plugins", {})
            if not isinstance(raw_plugins, dict):
                raise PluginStoreError("invalid plugin lock plugins mapping")
            records: dict[str, PluginLockRecord] = {}
            for raw_id, payload in raw_plugins.items():
                plugin_id = self._normalize_plugin_id(raw_id)
                if not isinstance(payload, dict):
                    raise PluginStoreError(f"invalid plugin lock record: {plugin_id}")
                records[plugin_id] = self._record_from_payload(plugin_id, payload)
            self._validate_resource_prefixes(records)
            return records

    def installed_manifest_paths(self) -> list[Path]:
        manifests: list[Path] = []
        for plugin_id, record in sorted(self.read_lock().items()):
            if record.pending_remove:
                continue
            checkout = self._verify_revision(plugin_id, record.active_revision)
            manifest = checkout / "extension.toml"
            manifests.append(manifest)
        return manifests

    def verify(self, plugin_id: str) -> PluginLockRecord:
        record = self._require_record(
            self.read_lock(),
            self._normalize_plugin_id(plugin_id),
        )
        self._verify_revision(record.plugin_id, record.active_revision)
        return record

    def snapshot(self) -> dict[str, Any]:
        """Return a deterministic desired-state document suitable for hashing."""
        return self._document_from_records(self.read_lock())

    def _set_pending_action(
        self,
        plugin_id: str,
        action: str | None,
    ) -> PluginLockRecord:
        plugin_id = self._normalize_plugin_id(plugin_id)
        with self._mutex:
            records = self.read_lock()
            current = self._require_record(records, plugin_id)
            record = PluginLockRecord(
                plugin_id=current.plugin_id,
                source=current.source,
                source_kind=current.source_kind,
                trust=current.trust,
                subdirectory=current.subdirectory,
                active_revision=current.active_revision,
                resource_prefix=current.resource_prefix,
                resource_prefix_override=current.resource_prefix_override,
                history=current.history,
                pending_action=action,
            )
            records[plugin_id] = record
            self._write_records(records)
            return record

    def _materialize(
        self,
        plugin_id: str,
        canonical_source: str,
        clone_source: str,
        ref: str,
        subdirectory: str,
        *,
        preflight: Callable[[Path], None] | None = None,
    ) -> PluginRevision:
        requested_ref = self._validate_ref(ref)
        stage_root: Path | None = None
        registry_error = ""
        try:
            registry = self._source_registries.get(canonical_source)
            if registry is not None:
                stage_root = Path(
                    tempfile.mkdtemp(prefix=f"{plugin_id}-", dir=self.staging_dir)
                )
                try:
                    return self._materialize_from_registry(
                        plugin_id,
                        canonical_source,
                        requested_ref,
                        subdirectory,
                        registry,
                        stage_root,
                        preflight=preflight,
                    )
                except (PluginRegistryError, InvalidPluginPackageError) as exc:
                    registry_error = str(exc)
                    shutil.rmtree(stage_root, ignore_errors=True)
                    stage_root = None
            stage_root = Path(
                tempfile.mkdtemp(prefix=f"{plugin_id}-", dir=self.staging_dir)
            )
            return self._materialize_from_git(
                plugin_id,
                canonical_source,
                clone_source,
                requested_ref,
                subdirectory,
                stage_root,
                preflight=preflight,
            )
        except Exception as exc:
            if isinstance(exc, PluginStoreError) and not registry_error:
                raise
            raise PluginStoreError(
                f"failed to install plugin {plugin_id}: "
                + (f"加速下载失败: {registry_error}; Git 回退失败: " if registry_error else "")
                + str(exc)
            ) from exc
        finally:
            if stage_root is not None:
                shutil.rmtree(stage_root, ignore_errors=True)

    def _materialize_from_registry(
        self,
        plugin_id: str,
        canonical_source: str,
        requested_ref: str,
        subdirectory: str,
        registry: PluginRegistryConfig,
        stage_root: Path,
        *,
        preflight: Callable[[Path], None] | None,
    ) -> PluginRevision:
        fetched = fetch_signed_manifest(
            registry,
            http_get=self._registry_http_get,
            required_source=canonical_source,
        )
        plugin = select_registry_plugin(fetched.manifest, plugin_id, requested_ref)
        if plugin.subdirectory != subdirectory:
            raise PluginRegistryError(
                f"Registry Plugin 子目录与安装请求不一致: {plugin_id}"
            )
        payload = download_registry_package(
            plugin,
            endpoints=registry.endpoints,
            preferred_endpoint=fetched.endpoint,
            http_get=self._registry_http_get,
        )
        prepared = stage_root / "package"
        extract_plugin_zip(payload, prepared)
        self._validate_package_root(plugin_id, prepared, prepared)
        return self._place_checkout(
            plugin_id,
            plugin.commit,
            prepared,
            requested_ref,
            expected_content_sha256=plugin.content_sha256,
            preflight=preflight,
        )
