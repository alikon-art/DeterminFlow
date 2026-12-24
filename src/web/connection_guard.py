"""Outermost check of who may reach the backend from a browser.

Browsers do not apply CORS to WebSockets, so any page the user has open could
connect to a local backend. The Origin check closes that path for every
WebSocket route, including routes added by plugins.

The optional local host check applies when the backend listens on a loopback
address. It rejects foreign Host names, which stops DNS rebinding for HTTP as
well, and HTTP requests that carry an Origin which is not allowed: CORS only
hides the response, so a cross-origin POST without a body would still run.
Requests without an Origin header (command line tools, scripts) pass.
"""
from __future__ import annotations

import ipaddress
import logging
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocketClose

logger = logging.getLogger(__name__)

_DEFAULT_PORTS = {"http": 80, "https": 443}


def _parse_host(value: str) -> tuple[str, int | None]:
    """Split a Host value into lower-case name and port; an unusable value has an empty name."""
    try:
        parts = urlsplit(f"//{value.strip()}")
        return parts.hostname or "", parts.port
    except ValueError:
        return "", None


def is_loopback_bind(host: str) -> bool:
    name = host.strip().strip("[]").lower()
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def is_same_origin(origin: str, host: str) -> bool:
    """Compare host and port only: a TLS proxy in front changes the scheme the backend sees."""
    scheme, separator, authority = origin.partition("://")
    if not separator:
        return False
    default_port = _DEFAULT_PORTS.get(scheme.lower())
    origin_name, origin_port = _parse_host(authority)
    host_name, host_port = _parse_host(host)
    return bool(origin_name) and (origin_name, origin_port or default_port) == (
        host_name, host_port or default_port,
    )


class ConnectionGuard:
    def __init__(
        self,
        app: ASGIApp,
        *,
        allowed_origins: Iterable[str],
        bind_host: str,
        local_host_check: bool,
        extra_host_names: Iterable[str] = (),
    ) -> None:
        self._app = app
        self._allowed_origins = frozenset(allowed_origins)
        self._local_names: frozenset[str] | None = None
        if local_host_check and is_loopback_bind(bind_host):
            self._local_names = frozenset(
                {"127.0.0.1", "localhost", "::1", bind_host.strip().strip("[]").lower()}
                | {_parse_host(name)[0] for name in extra_host_names if name.strip()}
            ) - {""}

    def _host_allowed(self, headers: Headers) -> bool:
        if self._local_names is None:
            return True
        name, _ = _parse_host(headers.get("host", ""))
        return name in self._local_names or name.endswith(".localhost")

    def _origin_allowed(self, headers: Headers) -> bool:
        origin = headers.get("origin")
        if origin is None or "*" in self._allowed_origins or origin in self._allowed_origins:
            return True
        # Page scripts cannot set X-Forwarded-Host on a WebSocket handshake. On a cross-origin
        # HTTP request it needs a preflight, which arrives without it and is refused in local
        # mode. The first entry is the name the browser used.
        forwarded = headers.get("x-forwarded-host", "").split(",")[0]
        return any(is_same_origin(origin, host) for host in (headers.get("host", ""), forwarded))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self._app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        websocket = scope["type"] == "websocket"
        if not self._host_allowed(headers):
            reason = "Host"
        elif (websocket or self._local_names is not None) and not self._origin_allowed(headers):
            reason = "Origin"
        else:
            await self._app(scope, receive, send)
            return
        logger.warning(
            "拒绝 %s 连接：%s 不在允许范围内（path=%r origin=%r host=%r）",
            scope["type"], reason, scope["path"], headers.get("origin"), headers.get("host"),
        )
        if websocket:
            # Closing before accept makes the server answer the handshake with 403.
            await WebSocketClose(code=1008, reason=f"{reason} not allowed")(scope, receive, send)
        else:
            content = (
                {"code": "host_not_allowed", "message": "请求的主机名不在允许范围内。"}
                if reason == "Host"
                else {"code": "origin_not_allowed", "message": "请求的来源不在允许范围内。"}
            )
            await JSONResponse(content, status_code=403)(scope, receive, send)
