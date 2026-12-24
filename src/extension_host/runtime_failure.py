"""Runtime cleanup helpers for failed trusted Plugins."""

from __future__ import annotations

import logging
from typing import Any
from typing import Protocol

from src.extension_api.models import CoreRuntime

logger = logging.getLogger(__name__)

_RESOURCE_MANAGER_SERVICES = (
    "agent_config_manager",
    "prompt_manager",
    "skill_manager",
    "rule_manager",
)


class RuntimeFailureHost(Protocol):
    _states: dict[str, dict[str, Any]]

    def _dependency_error(self, owner: str, *, required_status: str) -> str: ...
    def _set_state(self, owner: str, status: str, error: str = "") -> None: ...
    async def _deactivate_owner(
        self,
        owner: str,
        runtime: CoreRuntime,
    ) -> str: ...


class RuntimeStartBlocked(RuntimeError):
    """Raised when a dependency fails while an Extension is starting."""


def reload_runtime_resource_managers(runtime: CoreRuntime) -> None:
    """Refresh available Core resource caches after owner state changes."""
    for service_name in _RESOURCE_MANAGER_SERVICES:
        service = runtime.services.get(service_name)
        if service is None:
            continue
        try:
            if service.reload() is False:
                raise RuntimeError("reload returned false")
        except Exception as exc:
            logger.warning(
                "扩展资源缓存刷新失败: %s: %s",
                service_name,
                exc,
                exc_info=True,
            )


def ensure_runtime_start_allowed(
    host: RuntimeFailureHost,
    owner: str,
    running_status: str,
    blocked_status: str,
) -> None:
    """Fail one startup checkpoint without overwriting an existing block."""
    state = host._states[owner]
    if state["status"] == blocked_status:
        raise RuntimeStartBlocked(state["error"])
    error = host._dependency_error(owner, required_status=running_status)
    if error:
        host._set_state(owner, blocked_status, error)
        raise RuntimeStartBlocked(error)


async def cleanup_blocked_start(
    host: RuntimeFailureHost,
    owner: str,
    runtime: CoreRuntime,
    blocked_status: str,
) -> None:
    """Clean resources after startup returns without changing blocked state."""
    cleanup_error = await host._deactivate_owner(owner, runtime)
    if cleanup_error:
        error = host._states[owner]["error"]
        host._set_state(owner, blocked_status, f"{error}{cleanup_error}")
