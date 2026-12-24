"""会话运行时描述的兼容入口。"""
from __future__ import annotations

from src.session_runtime.features import (
    CAPABILITY_FLAGS,
    FEATURE_REQUIREMENTS,
    CliRuntimeNotEligible,
    assert_cli_runtime_eligible,
    cli_runtime_ineligibility_reason,
    derive_runtime_features,
)
from src.session_runtime.model_resolution import RUNTIME_NATIVE
from src.session_runtime.registry import SessionRuntimeRegistry, get_session_runtime_registry


def normalize_runtime_kind(kind: str | None) -> str:
    """旧原生会话没有此字段，已有类型字符串按会话文件保留。"""
    return kind if isinstance(kind, str) and kind.strip() else RUNTIME_NATIVE


def runtime_capabilities(kind: str | None, **kwargs) -> dict[str, bool]:
    return describe_runtime(kind, **kwargs)["capabilities"]


def runtime_supports(kind: str | None, capability: str, **kwargs) -> bool:
    if capability not in FEATURE_REQUIREMENTS:
        raise ValueError(f"未知运行时功能: {capability}")
    return runtime_capabilities(kind, **kwargs)[capability]


def describe_runtime(
    kind: str | None,
    *,
    registry: SessionRuntimeRegistry | None = None,
    unavailable_reason: str | None = None,
    ineligible_reason: str | None = None,
) -> dict:
    kind = RUNTIME_NATIVE if kind is None else kind
    registry = registry or get_session_runtime_registry()
    entry = registry.get(kind)
    declaration = entry.declaration if entry is not None else None
    unavailable_reason = unavailable_reason or registry.unavailable_reason(kind)
    capabilities, reasons = derive_runtime_features(
        entry, unavailable_reason=unavailable_reason, ineligible_reason=ineligible_reason,
    )
    return {
        "kind": kind,
        "label": declaration.label if declaration else kind,
        "usage_accounting": declaration.usage_accounting if declaration else None,
        "capabilities": capabilities,
        "unsupported_reasons": reasons,
        "provider": (entry.plugin_id or "core") if entry else None,
        "available": unavailable_reason is None,
        "unavailable_reason": unavailable_reason,
        "declared_capabilities": sorted(declaration.capabilities) if declaration else [],
    }


def describe_runtimes(*, registry: SessionRuntimeRegistry | None = None) -> list[dict]:
    registry = registry or get_session_runtime_registry()
    runtimes = []
    for kind in registry.kinds():
        declaration = registry.get(kind).declaration
        runtimes.append({
            **describe_runtime(kind, registry=registry),
            "cli": declaration.cli,
            "model_discovery": getattr(declaration, "model_discovery", False),
        })
    return runtimes
