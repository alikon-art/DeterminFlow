"""Access check shared by the desktop account and resource marketplace routes, on the real application."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src import web_server
from src.extension_host import ExtensionManager

MAC_SHELL = "dfui://localhost"
WINDOWS_SHELL = "http://dfui.localhost"
SHELLS = (MAC_SHELL, WINDOWS_SHELL)
LOOPBACK = ("http://127.0.0.1:8030", "http://localhost:8030")
FOREIGN = "https://example.com"

pytestmark = pytest.mark.parametrize("path, denied", [
    ("/api/account/status", "账号桌面接口仅允许本机访问"),
    ("/api/resource-marketplace/status", "资源广场桌面接口仅允许本机访问"),
])


@pytest.fixture
def request_status(monkeypatch, tmp_path, path, denied):
    monkeypatch.setenv("DETERMINFLOW_DESKTOP", "1")

    def request(origin=None, *, listed=(), host="127.0.0.1", peer="127.0.0.1"):
        monkeypatch.setattr(web_server, "_cors_origins", list(listed))
        app = web_server.create_app(ExtensionManager(
            tmp_path, config_file=tmp_path / "extensions.json", workflows_dir=tmp_path / "workflows",
            plugins_dir=tmp_path / "plugins",
        ))
        client = TestClient(app, base_url=f"http://{host}", client=(peer, 50000))
        response = client.get(path, headers={} if origin is None else {"Origin": origin})
        if response.status_code == 403:
            assert response.json()["detail"] == denied
        return response.status_code

    return request


# The lifespan does not run here, so a request that passes the check finds no service: 503.
PASSED = 503


@pytest.mark.parametrize("listed", [(), SHELLS, ("*",)])
def test_requests_without_origin_or_from_loopback_pass(request_status, listed):
    for origin in (None, *LOOPBACK):
        assert request_status(origin, listed=listed) == PASSED, origin


@pytest.mark.parametrize("shell", SHELLS)
def test_shell_origin_passes_only_when_listed(request_status, shell):
    other = next(origin for origin in SHELLS if origin != shell)
    assert request_status(shell, listed=[shell]) == PASSED
    for listed in ((), (other,), ("*",), ("*", shell)):
        assert request_status(shell, listed=listed) == 403, listed
    # The comparison is literal, like the WebSocket Origin check.
    assert request_status(f"{shell}:1", listed=[shell]) == 403


@pytest.mark.parametrize("listed", [(), SHELLS, ("*",)])
def test_unlisted_foreign_origin_is_rejected(request_status, listed):
    for origin in (FOREIGN, "null", "http://[broken"):
        assert request_status(origin, listed=listed) == 403, origin


@pytest.mark.parametrize("shell", SHELLS)
def test_listed_origin_does_not_replace_the_peer_and_host_checks(request_status, shell):
    assert request_status(shell, listed=[shell], peer="192.168.1.2") == 403
    assert request_status(shell, listed=[shell], host="rebind.example") == 403


def test_routes_stay_hidden_outside_desktop_mode(request_status, monkeypatch):
    monkeypatch.delenv("DETERMINFLOW_DESKTOP")
    for origin in (None, *LOOPBACK, *SHELLS):
        assert request_status(origin, listed=SHELLS) == 404
