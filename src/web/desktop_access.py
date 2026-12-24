"""Shared access check of the desktop-only route groups (account, resource marketplace)."""
from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlsplit

from fastapi import HTTPException, Request


def require_desktop_local(request: Request, *, detail: str) -> None:
    """Allow only a local browser or shell on a desktop install; ``detail`` is the 403 text."""
    if os.getenv("DETERMINFLOW_DESKTOP") != "1":
        raise HTTPException(status_code=404, detail="Not found")
    try:
        allowed = (
            request.client is not None
            and ipaddress.ip_address(request.client.host).is_loopback
            and _loopback_host(request.url.hostname)
            and _origin_allowed(request)
        )
    except ValueError:
        allowed = False
    if not allowed:
        raise HTTPException(status_code=403, detail=detail)


def _origin_allowed(request: Request) -> bool:
    origin = request.headers.get("origin")
    if not origin:
        return True
    # The list create_app uses for CORS. A wildcard names no origin, so it adds nothing here.
    listed = getattr(request.app.state, "cors_origins", ())
    if "*" not in listed and origin in listed:
        return True
    parts = urlsplit(origin)
    return parts.scheme in {"http", "https"} and _loopback_host(parts.hostname)


def _loopback_host(host: str | None) -> bool:
    if host == "localhost":
        return True
    if host is None:
        return False
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
