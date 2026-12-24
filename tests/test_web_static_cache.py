"""构建产物的缓存约定：更新后重新打开页面必须拿到新首页。"""

import pytest
from fastapi.testclient import TestClient

from src import web_server


@pytest.fixture
def client(tmp_path, monkeypatch):
    dist = tmp_path / "web" / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "brand").mkdir()
    (dist / "index.html").write_text("<title>old</title>", encoding="utf-8")
    (dist / "assets" / "index-AbCd1234.js").write_text("export {}", encoding="utf-8")
    (dist / "brand" / "mark.svg").write_text("<svg/>", encoding="utf-8")
    monkeypatch.setattr(web_server, "BASE_DIR", tmp_path)
    return TestClient(web_server.create_app())


@pytest.mark.parametrize("path", ["/", "/index.html", "/brand/mark.svg"])
def test_files_with_stable_names_are_revalidated_on_every_visit(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"

    # 未变化时只回 304，不重新下载；304 也要带同样的约定，否则浏览器会按旧规则继续缓存。
    unchanged = client.get(path, headers={"If-None-Match": response.headers["etag"]})
    assert unchanged.status_code == 304
    assert unchanged.headers["cache-control"] == "no-cache"


def test_updated_index_is_served_to_a_browser_holding_the_old_one(client, tmp_path):
    etag = client.get("/").headers["etag"]
    (tmp_path / "web" / "dist" / "index.html").write_text("<title>new release</title>", encoding="utf-8")

    response = client.get("/", headers={"If-None-Match": etag})
    assert response.status_code == 200
    assert "new release" in response.text


def test_hashed_assets_stay_cacheable(client):
    response = client.get("/assets/index-AbCd1234.js")
    assert response.status_code == 200
    assert "cache-control" not in response.headers
