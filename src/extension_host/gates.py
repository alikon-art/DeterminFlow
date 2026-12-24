"""Runtime gates for extension-owned HTTP contributions."""

from __future__ import annotations

from typing import Awaitable, Callable, TYPE_CHECKING

from fastapi import HTTPException

if TYPE_CHECKING:
    from .manager import ExtensionManager


def extension_route_guard(
    manager: "ExtensionManager",
    owner: str,
) -> Callable[[], Awaitable[None]]:
    """Return a FastAPI dependency that opens only for a running extension."""

    async def require_running() -> None:
        if manager.is_running(owner):
            return
        state = manager.get_state(owner)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "extension_unavailable",
                "extension_id": owner,
                "status": state["status"],
                "error": state["error"],
            },
        )

    return require_running
