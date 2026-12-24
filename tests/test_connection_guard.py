"""WebSocket Origin check and the optional local Host and HTTP Origin checks on the real application."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.middleware import Middleware
from starlette.websockets import WebSocketDisconnect

from src import config, web_server
from src.extension_host import ExtensionManager

ROOT = Path(__file__).resolve().parents[1]
SOCKETS = ("/ws/chat", "/ws/events", "/ws/terminal/t_missing?session_id=none")
every_socket = pytest.mark.parametrize("path", SOCKETS)


@pytest.fixture
def make_client(monkeypatch, tmp_path):
    async def accept(ws, _state):
        await ws.accept()

    monkeypatch.setattr(web_server, "handle_chat_ws", accept)
    monkeypatch.setattr(web_server, "handle_events_ws", accept)
    monkeypatch.setattr(web_server, "_cors_origins", ["https://listed.example.test"])
    # The HTTP cases probe /openapi.json, so it must exist whatever the configured default is.
    monkeypatch.setattr(config, "DETERMINFLOW_API_DOCS", True)

    def make(**settings):
        for key, value in settings.items():
            monkeypatch.setattr(config, key, value)
        manager = ExtensionManager(
            tmp_path, config_file=tmp_path / "extensions.json", workflows_dir=tmp_path / "workflows",
            plugins_dir=tmp_path / "plugins",
        )
        app = web_server.create_app(manager)
        app.state.session_manager = SimpleNamespace(sessions={}, get_session=lambda _id: None)
        return TestClient(app)

    return make


def connects(client, path, **headers):
    """Whether the handshake was accepted, regardless of what the handler does next."""
    try:
        with client.websocket_connect(path, headers={k.replace("_", "-"): v for k, v in headers.items()}):
            return True
    except WebSocketDisconnect as error:
        assert error.code == 1008
        return False


@every_socket
def test_origin_rules(make_client, path):
    client = make_client()

    assert connects(client, path)
    assert connects(client, path, host="127.0.0.1:8030", origin="http://127.0.0.1:8030")
    assert connects(client, path, host="[::1]:8030", origin="http://[::1]:8030")
    assert connects(client, path, host="core.example.test", origin="https://core.example.test")
    assert connects(client, path, host="app", x_forwarded_host="core.example.test, app",
                    origin="https://core.example.test")
    assert connects(client, path, host="127.0.0.1:8030", origin="https://listed.example.test")

    for origin in ("https://evil.example.test", "http://127.0.0.1:9999", "http://localhost:8030",
                   "http://127.0.0.1:8030.evil.example.test", "null", "", "http://[broken"):
        assert not connects(client, path, host="127.0.0.1:8030", origin=origin), origin
    assert not connects(client, path, host="", origin="null")


@every_socket
def test_allowing_every_origin_turns_the_check_off(make_client, monkeypatch, path):
    monkeypatch.setattr(web_server, "_cors_origins", ["*"])
    assert connects(make_client(), path, host="127.0.0.1:8030", origin="https://evil.example.test")


def test_guard_runs_before_every_other_middleware(make_client):
    app = make_client().app
    assert app.user_middleware[0].cls is web_server.ConnectionGuard
    assert len(app.user_middleware) > 1


def make_recorded(make_client, **settings):
    """A client and the list of request types that got past the guard."""
    seen = []

    class Recorder:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            seen.append(scope["type"])
            await self.app(scope, receive, send)

    client = make_client(**settings)
    # The first entry is the outermost one, and the stack is only built on the first request.
    stack = client.app.user_middleware
    assert stack[0].cls is web_server.ConnectionGuard
    stack.insert(1, Middleware(Recorder))
    return client, seen


def test_recorder_sees_only_what_passes_the_guard(make_client):
    client, seen = make_recorded(make_client)
    assert not connects(client, "/ws/events", host="127.0.0.1:8030", origin="https://evil.example.test")
    assert seen == []
    assert connects(client, "/ws/events")
    assert seen == ["websocket"]


REBOUND = {"host": "rebound.example.test:8030", "origin": "http://rebound.example.test:8030"}


@pytest.mark.parametrize("enabled, bind_host", [
    (False, "127.0.0.1"), (True, "0.0.0.0"), (True, "192.0.2.20"),
])
def test_host_check_is_inactive_when_off_or_not_bound_locally(make_client, enabled, bind_host):
    client = make_client(DETERMINFLOW_LOCAL_HOST_CHECK=enabled, WEB_HOST=bind_host)
    assert client.get("/openapi.json", headers=REBOUND).status_code == 200
    for path in SOCKETS:
        assert connects(client, path, **REBOUND)


@pytest.mark.parametrize("bind_host", ["127.0.0.1", "localhost", "::1"])
def test_host_check_accepts_only_local_and_listed_names(make_client, bind_host):
    client = make_client(DETERMINFLOW_LOCAL_HOST_CHECK=True, WEB_HOST=bind_host,
                         DETERMINFLOW_LOCAL_HOST_CHECK_NAMES=["my-mac.example.test"])
    for name in ("127.0.0.1", "localhost", "LOCALHOST", "df.localhost", "[::1]", "my-mac.example.test"):
        for host in (name, f"{name}:8030"):
            assert client.get("/openapi.json", headers={"host": host}).status_code == 200, host
            for path in SOCKETS:
                assert connects(client, path, host=host, origin=f"http://{host}")

    for host in (REBOUND["host"], "127.0.0.1.example.test", "localhost.example.test", ""):
        response = client.get("/openapi.json", headers={"host": host})
        assert (response.status_code, response.json()["code"]) == (403, "host_not_allowed"), host
        for path in SOCKETS:
            assert not connects(client, path, host=host)
    # X-Forwarded-Host counts for the Origin check only.
    assert client.get("/openapi.json", headers={**REBOUND, "x-forwarded-host": "localhost"}).status_code == 403


LOCAL = {"DETERMINFLOW_LOCAL_HOST_CHECK": True, "WEB_HOST": "127.0.0.1"}
EVIL = "https://evil.example.test"
PREFLIGHT = {"access-control-request-method": "POST"}
every_method = pytest.mark.parametrize("method, extra", [("POST", {}), ("GET", {}), ("OPTIONS", PREFLIGHT)])


def send(client, method, extra, **headers):
    headers = {"host": "127.0.0.1:8030", **{k.replace("_", "-"): v for k, v in headers.items()}}
    return client.request(method, "/openapi.json", headers={**headers, **extra})


@every_method
def test_local_mode_refuses_http_from_other_origins(make_client, method, extra):
    client, seen = make_recorded(make_client, **LOCAL)
    for origin in (EVIL, "http://127.0.0.1:9999", "http://localhost:8030",
                   "http://127.0.0.1:8030.evil.example.test", "null", "", "http://[broken"):
        response = send(client, method, extra, origin=origin)
        assert (response.status_code, response.json()["code"]) == (403, "origin_not_allowed"), origin
    assert seen == []


@every_method
def test_local_mode_passes_http_from_allowed_origins(make_client, method, extra):
    client, seen = make_recorded(make_client, **LOCAL)
    passed = [
        {},
        {"origin": "https://listed.example.test"},
        {"origin": "http://127.0.0.1:8030"},
        {"origin": "https://core.example.test", "x_forwarded_host": "core.example.test, app"},
    ]
    for headers in passed:
        assert send(client, method, extra, **headers).status_code != 403, headers
    assert seen == ["http"] * len(passed)
    # Only the first X-Forwarded-Host entry is the name the browser used.
    assert send(client, method, extra, origin="https://core.example.test",
                x_forwarded_host="app, core.example.test").status_code == 403


@every_method
def test_allowing_every_origin_turns_the_http_check_off(make_client, monkeypatch, method, extra):
    monkeypatch.setattr(web_server, "_cors_origins", ["*"])
    client, seen = make_recorded(make_client, **LOCAL)
    assert send(client, method, extra, origin=EVIL).status_code != 403
    assert seen == ["http"]


@every_method
@pytest.mark.parametrize("enabled, bind_host", [
    (False, "127.0.0.1"), (True, "0.0.0.0"), (True, "192.0.2.20"),
])
def test_http_origin_is_not_checked_outside_local_mode(make_client, method, extra, enabled, bind_host):
    client, seen = make_recorded(make_client, DETERMINFLOW_LOCAL_HOST_CHECK=enabled, WEB_HOST=bind_host)
    assert send(client, method, extra, origin=EVIL).status_code != 403
    assert seen == ["http"]


def test_host_check_is_on_by_default(tmp_path):
    # tests/conftest.py turns the check off for this process, so read the product
    # default from a child process that starts without the setting.
    env = {key: value for key, value in os.environ.items()
           if key not in {"WEB_HOST", "DETERMINFLOW_LOCAL_HOST_CHECK", "DETERMINFLOW_LOCAL_HOST_CHECK_NAMES",
                          "CORS_ORIGINS", "CORS_ALLOW_ALL"}}
    env.update(PYTHONPATH=str(ROOT), PYTHON_DOTENV_DISABLED="1", DETERMINFLOW_DATA_DIR=str(tmp_path / "data"),
               DETERMINFLOW_LOGS_DIR=str(tmp_path / "logs"), DETERMINFLOW_CONFIG_DIR=str(tmp_path / "config"),
               # The probe address below is served only when the API debug pages are on.
               DETERMINFLOW_API_DOCS="true")
    result = subprocess.run([sys.executable, "-B", "-c", """
from fastapi.testclient import TestClient
from src import config
from src.web_server import app

assert config.WEB_HOST == "127.0.0.1"
assert config.DETERMINFLOW_LOCAL_HOST_CHECK is True
assert config.DETERMINFLOW_LOCAL_HOST_CHECK_NAMES == []
client = TestClient(app)
assert client.get("/openapi.json").status_code == 403
assert client.get("/openapi.json", headers={"host": "127.0.0.1:8020"}).status_code == 200
response = client.get("/openapi.json", headers={"host": "127.0.0.1:8020", "origin": "https://evil.example.test"})
assert (response.status_code, response.json()["code"]) == (403, "origin_not_allowed")
"""], cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
