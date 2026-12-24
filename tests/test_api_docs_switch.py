"""DETERMINFLOW_API_DOCS：接口调试页的开关。"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src import config, web_server

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("/docs", "/redoc", "/openapi.json")


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    # 带上首页构建产物：根路径的静态挂载会接住没有路由的地址，关闭后同样要回 404。
    dist = tmp_path / "web" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<title>app</title>", encoding="utf-8")
    monkeypatch.setattr(web_server, "BASE_DIR", tmp_path)

    def make(enabled):
        monkeypatch.setattr(config, "DETERMINFLOW_API_DOCS", enabled)
        return TestClient(web_server.create_app())

    return make


def test_pages_are_served_when_on(make_client):
    client = make_client(True)
    for path in PAGES:
        assert client.get(path).status_code == 200, path
    assert "/api/settings/about" in client.get("/openapi.json").json()["paths"]


def test_only_the_pages_disappear_when_off(make_client):
    client = make_client(False)
    for path in (*PAGES, "/docs/oauth2-redirect"):
        assert client.get(path).status_code == 404, path

    assert client.get("/api/settings/about").status_code == 200
    assert client.get("/").text == "<title>app</title>"
    # 程序内部仍可生成接口描述。
    assert "/api/settings/about" in client.app.openapi()["paths"]


def test_pages_are_off_by_default(tmp_path):
    # 社区版默认关闭。在没有这个设置的子进程里读产品默认值，直接用启动时建好的应用。
    env = {key: value for key, value in os.environ.items() if key != "DETERMINFLOW_API_DOCS"}
    env.update(PYTHONPATH=str(ROOT), PYTHON_DOTENV_DISABLED="1", DETERMINFLOW_DATA_DIR=str(tmp_path / "data"),
               DETERMINFLOW_LOGS_DIR=str(tmp_path / "logs"), DETERMINFLOW_CONFIG_DIR=str(tmp_path / "config"))
    result = subprocess.run([sys.executable, "-B", "-c", """
from fastapi.testclient import TestClient
from src import config
from src.web_server import app

assert config.DETERMINFLOW_API_DOCS is False
client = TestClient(app, base_url="http://127.0.0.1:8020")
for path in ("/docs", "/redoc", "/openapi.json"):
    assert client.get(path).status_code == 404, path
assert client.get("/api/settings/about").status_code == 200
"""], cwd=ROOT, env=env, text=True, capture_output=True, check=False)
    assert result.returncode == 0, result.stderr
