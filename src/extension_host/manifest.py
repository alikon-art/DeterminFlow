"""Parsing and validation for Extension and Plugin Package manifests."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from src.extension_api.models import (
    EXTENSION_API_VERSION,
    ExtensionHeaderStatus,
    ExtensionManifest,
    ExtensionPage,
    ExtensionRightPane,
)
from src.plugin_system.models import (
    validate_plugin_id,
    validate_resource_prefix,
)

from .lifecycle import parse_extension_lifecycle

SUPPORTED_RESOURCE_TYPES = frozenset({
    "agents",
    "prompts",
    "skills",
    "skill_bundles",
    "rules",
    "rule_bundles",
    "preset_phrases",
    "workflows",
    "script_libraries",
})
RIGHT_PANE_LABEL_MAX_LENGTH = 20


def _string(
    table: dict[str, Any],
    field_name: str,
    *,
    default: str = "",
    required: bool = False,
    context: str,
) -> str:
    value = table.get(field_name, default)
    if not isinstance(value, str):
        raise ValueError(f"{context}.{field_name} 必须是字符串")
    value = value.strip()
    if required and not value:
        raise ValueError(f"缺少非空 {context}.{field_name}")
    return value


def _optional_int(
    table: dict[str, Any],
    field_name: str,
    *,
    context: str,
    minimum: int,
    maximum: int,
) -> int | None:
    if field_name not in table:
        return None
    value = table[field_name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context}.{field_name} 必须是整数")
    if not minimum <= value <= maximum:
        raise ValueError(
            f"{context}.{field_name} 必须在 {minimum} 到 {maximum} 之间"
        )
    return value


def _validate_relative_path(value: str, *, field_name: str) -> str:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field_name} 必须是 Plugin 根目录内的相对路径")
    return path.as_posix()


def _validate_api_endpoint(value: str, *, field_name: str) -> str:
    if (
        not value.startswith("/api/")
        or value.startswith("//")
        or "?" in value
        or "#" in value
        or "\\" in value
        or ".." in value.split("/")
    ):
        raise ValueError(f"{field_name} 必须是无查询参数的同源 /api/ 路径")
    return value


def parse_extension_manifest(manifest_path: Path) -> ExtensionManifest:
    """Parse one extension.toml into the stable runtime contract."""
    manifest_path = Path(manifest_path).resolve()
    with manifest_path.open("rb") as handle:
        data = tomllib.load(handle)

    if data.get("processes"):
        raise ValueError("社区版不提供这项扩展面：插件后台进程（[[processes]]）")

    extension_data = data.get("extension", {})
    if not isinstance(extension_data, dict):
        raise ValueError("[extension] 必须是 TOML table")

    try:
        extension_id = validate_plugin_id(
            _string(
                extension_data,
                "id",
                required=True,
                context="extension",
            )
        )
    except ValueError as exc:
        raise ValueError(
            "extension.id 必须是小写 kebab-case，且不超过 128 个字符"
        ) from exc
    string_values = {
        "name": _string(
            extension_data,
            "name",
            default=extension_id,
            context="extension",
        ),
        "version": _string(
            extension_data,
            "version",
            default="0.0.0",
            context="extension",
        ),
        "api_version": _string(
            extension_data,
            "api_version",
            default=EXTENSION_API_VERSION,
            context="extension",
        ),
        "description": _string(
            extension_data,
            "description",
            context="extension",
        ),
        "backend": _string(extension_data, "backend", context="extension"),
        "frontend": _string(extension_data, "frontend", context="extension"),
    }
    resource_namespace = data.get("resource_namespace", {})
    if not isinstance(resource_namespace, dict):
        raise ValueError("[resource_namespace] 必须是 TOML table")
    unknown_namespace_fields = sorted(set(resource_namespace) - {"prefix"})
    if unknown_namespace_fields:
        raise ValueError(
            "resource_namespace 包含不支持的字段: "
            + ", ".join(unknown_namespace_fields)
        )
    try:
        resource_prefix = validate_resource_prefix(
            _string(
                resource_namespace,
                "prefix",
                context="resource_namespace",
            )
        )
    except ValueError as exc:
        raise ValueError(
            "resource_namespace.prefix 必须是小写 kebab-case，"
            "且不超过 128 个字符"
        ) from exc

    sequence_values: dict[str, tuple[str, ...]] = {}
    for field_name in ("dependencies", "capabilities"):
        value = extension_data.get(field_name, [])
        if not isinstance(value, list) or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            raise ValueError(f"extension.{field_name} 必须是非空字符串数组")
        normalized = tuple(item.strip() for item in value)
        if field_name == "dependencies":
            try:
                normalized = tuple(
                    validate_plugin_id(item) for item in normalized
                )
            except ValueError as exc:
                raise ValueError(
                    "extension.dependencies 必须是小写 kebab-case Plugin ID"
                ) from exc
            if len(set(normalized)) != len(normalized):
                raise ValueError("extension.dependencies 不能重复")
        sequence_values[field_name] = normalized

    resources = data.get("resources", {})
    if not isinstance(resources, dict):
        raise ValueError("[resources] 必须是 TOML table")
    unknown_resources = sorted(set(resources) - SUPPORTED_RESOURCE_TYPES)
    if unknown_resources:
        raise ValueError("未知资源类型: " + ", ".join(unknown_resources))
    for resource_type, configured in resources.items():
        paths = configured if isinstance(configured, list) else [configured]
        if not paths or any(
            not isinstance(path, str) or not path.strip() for path in paths
        ):
            raise ValueError(
                f"resources.{resource_type} 必须是非空路径或路径数组"
            )

    installation = data.get("installation", {})
    if not isinstance(installation, dict):
        raise ValueError("[installation] 必须是 TOML table")
    requirements = _string(
        installation,
        "requirements",
        context="installation",
    )
    if requirements:
        requirements = _validate_relative_path(
            requirements,
            field_name="installation.requirements",
        )

    settings = data.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("[settings] 必须是 TOML table")
    settings_schema = _string(settings, "schema", context="settings")
    if settings_schema:
        settings_schema = _validate_relative_path(
            settings_schema,
            field_name="settings.schema",
        )
    settings_title = _string(settings, "title", context="settings")
    settings_description = _string(settings, "description", context="settings")
    settings_order = _optional_int(
        settings,
        "order",
        context="settings",
        minimum=0,
        maximum=10000,
    )
    settings_section_id = _string(settings, "section_id", context="settings")
    if settings_section_id:
        try:
            settings_section_id = validate_plugin_id(settings_section_id)
        except ValueError as exc:
            raise ValueError(
                "settings.section_id 必须是小写 kebab-case，且不超过 128 个字符"
            ) from exc

    parse_extension_lifecycle(data.get("lifecycle"))

    page_data = data.get("page")
    page = None
    if page_data is not None:
        if not isinstance(page_data, dict):
            raise ValueError("[page] 必须是 TOML table")
        static_dir = _validate_relative_path(
            _string(page_data, "static_dir", required=True, context="page"),
            field_name="page.static_dir",
        )
        entrypoint = _validate_relative_path(
            _string(
                page_data,
                "entrypoint",
                default="index.html",
                context="page",
            ),
            field_name="page.entrypoint",
        )
        show_in_details = page_data.get("show_in_details", True)
        if not isinstance(show_in_details, bool):
            raise ValueError("page.show_in_details 必须是布尔值")
        page = ExtensionPage(
            label=_string(
                page_data,
                "label",
                default=string_values["name"],
                context="page",
            ),
            static_dir=static_dir,
            entrypoint=entrypoint,
            show_in_details=show_in_details,
        )

    header_status_data = data.get("header_status")
    header_status = None
    if header_status_data is not None:
        if not isinstance(header_status_data, dict):
            raise ValueError("[header_status] 必须是 TOML table")
        unknown_header_fields = sorted(
            set(header_status_data) - {"endpoint", "refresh_endpoint"}
        )
        if unknown_header_fields:
            raise ValueError(
                "header_status 包含不支持的字段: "
                + ", ".join(unknown_header_fields)
            )
        endpoint = _validate_api_endpoint(
            _string(
                header_status_data,
                "endpoint",
                required=True,
                context="header_status",
            ),
            field_name="header_status.endpoint",
        )
        refresh_endpoint = _string(
            header_status_data,
            "refresh_endpoint",
            context="header_status",
        )
        if refresh_endpoint:
            refresh_endpoint = _validate_api_endpoint(
                refresh_endpoint,
                field_name="header_status.refresh_endpoint",
            )
        header_status = ExtensionHeaderStatus(
            endpoint=endpoint,
            refresh_endpoint=refresh_endpoint,
        )

    right_pane_data = data.get("right_pane")
    right_pane = None
    if right_pane_data is not None:
        if not isinstance(right_pane_data, dict):
            raise ValueError("[right_pane] 必须是 TOML table")
        unknown_right_pane_fields = sorted(
            set(right_pane_data) - {"label", "icon"}
        )
        if unknown_right_pane_fields:
            raise ValueError(
                "right_pane 包含不支持的字段: "
                + ", ".join(unknown_right_pane_fields)
            )
        right_pane_label = _string(
            right_pane_data,
            "label",
            required=True,
            context="right_pane",
        )
        if len(right_pane_label) > RIGHT_PANE_LABEL_MAX_LENGTH:
            raise ValueError(
                f"right_pane.label 不能超过 {RIGHT_PANE_LABEL_MAX_LENGTH} 个字符"
            )
        if page is None:
            raise ValueError("声明 [right_pane] 时缺少 [page]")
        # An icon name this Core does not know is passed on; the UI shows its default.
        right_pane = ExtensionRightPane(
            label=right_pane_label,
            icon=_string(right_pane_data, "icon", context="right_pane"),
        )

    return ExtensionManifest(
        extension_id=extension_id,
        name=string_values["name"],
        version=string_values["version"],
        api_version=string_values["api_version"],
        description=string_values["description"],
        resource_prefix=resource_prefix,
        dependencies=sequence_values["dependencies"],
        backend=string_values["backend"],
        frontend=string_values["frontend"],
        capabilities=sequence_values["capabilities"],
        base_path=manifest_path.parent,
        resources=dict(resources),
        requirements=requirements,
        settings_schema=settings_schema,
        page=page,
        header_status=header_status,
        settings_title=settings_title,
        settings_description=settings_description,
        settings_order=settings_order,
        settings_section_id=settings_section_id,
        right_pane=right_pane,
    )
