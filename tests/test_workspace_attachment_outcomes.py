"""Characterization of workspace attachment upload HTTP results.

These tests record the route's current status codes and bodies. Cases already
asserted by tests/test_workspace_attachments.py are not repeated here.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.config as config
from src.web.attachment_routes import router


def _client(
    workspace: Path,
    *,
    session_id: str = "session-1",
    create_workspace: bool = True,
) -> TestClient:
    if create_workspace:
        workspace.mkdir(parents=True, exist_ok=True)
    session = SimpleNamespace(workspace_path=str(workspace))
    session_manager = SimpleNamespace(
        get_session=lambda requested: session if requested == session_id else None,
    )
    app = FastAPI()
    app.state.session_manager = session_manager
    app.include_router(router)
    return TestClient(app)


def test_upload_success_returns_every_response_field(tmp_path):
    workspace = tmp_path / "workspace"
    body = b"attachment body"
    response = _client(workspace).post(
        "/api/workspace/session-1/attachments",
        params={"filename": "report.txt"},
        content=body,
    )

    stored = (workspace / "attachments" / "report.txt").resolve()
    assert response.status_code == 200
    assert response.json() == {
        "name": "report.txt",
        "relative_path": "attachments/report.txt",
        "absolute_path": str(stored),
        "size": len(body),
    }
    assert stored.read_bytes() == body


def test_upload_rejects_when_workspace_directory_is_unavailable(tmp_path):
    workspace = tmp_path / "missing"
    response = _client(workspace, create_workspace=False).post(
        "/api/workspace/session-1/attachments",
        params={"filename": "report.txt"},
        content=b"hello",
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "会话 session-1 的 workspace 不可用"}
    assert not workspace.exists()


def test_upload_rejects_attachment_directory_that_leaves_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "attachments").symlink_to(outside)

    response = _client(workspace).post(
        "/api/workspace/session-1/attachments",
        params={"filename": "report.txt"},
        content=b"hello",
    )

    assert response.status_code == 403
    assert response.json() == {"detail": "附件目录超出会话 workspace"}
    assert list(outside.iterdir()) == []


def test_upload_rejects_declared_content_length_over_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CODING_WORKSPACE_MAX_SIZE", 4)
    workspace = tmp_path / "workspace"
    # Body itself is under the limit. Only the declared Content-Length is over,
    # so a passing response would mean the preflight check did not run.
    response = _client(workspace).post(
        "/api/workspace/session-1/attachments",
        params={"filename": "report.txt"},
        content=b"hi",
        headers={"content-length": "11"},
    )

    attachments = workspace / "attachments"
    assert response.status_code == 413
    assert response.json() == {"detail": "文件超过 workspace 单文件大小限制"}
    assert attachments.is_dir()
    assert list(attachments.iterdir()) == []


def test_upload_deletes_partial_when_body_exceeds_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CODING_WORKSPACE_MAX_SIZE", 4)
    workspace = tmp_path / "workspace"
    destination = workspace / "attachments" / "report.txt"
    seen: dict[str, bool] = {}

    def chunks():
        yield b"abc"
        seen["reserved"] = destination.is_file()
        yield b"defg"

    response = _client(workspace).post(
        "/api/workspace/session-1/attachments",
        params={"filename": "report.txt"},
        content=chunks(),
    )

    assert seen["reserved"] is True
    assert response.status_code == 413
    assert response.json() == {"detail": "文件超过 workspace 单文件大小限制"}
    assert not destination.exists()


def test_upload_rejects_when_every_attachment_name_is_taken(tmp_path):
    workspace = tmp_path / "workspace"
    client = _client(workspace)
    attachments = workspace / "attachments"
    attachments.mkdir()
    filename = "report.txt"
    source = Path(filename)
    stem = source.stem
    suffix = source.suffix
    for index in range(1000):
        name = filename if index == 0 else f"{stem} ({index}){suffix}"
        (attachments / name).write_bytes(b"kept")

    response = client.post(
        "/api/workspace/session-1/attachments",
        params={"filename": filename},
        content=b"new",
    )

    assert response.status_code == 409
    assert response.json() == {"detail": "同名附件过多"}
    assert (attachments / "report.txt").read_bytes() == b"kept"
    assert (attachments / "report (999).txt").read_bytes() == b"kept"
    assert not (attachments / "report (1000).txt").exists()


def test_upload_returns_retry_message_when_writing_fails(tmp_path):
    workspace = tmp_path / "workspace"
    destination = workspace / "attachments" / "report.txt"
    seen: dict[str, bool] = {}

    def chunks():
        yield b"abc"
        seen["reserved"] = destination.is_file()
        raise RuntimeError("boom")

    response = _client(workspace).post(
        "/api/workspace/session-1/attachments",
        params={"filename": "report.txt"},
        content=chunks(),
    )

    assert seen["reserved"] is True
    assert response.status_code == 500
    assert response.json() == {"detail": "保存附件失败，请重试"}
    assert not destination.exists()


def test_upload_propagates_when_attachments_path_is_a_file(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    attachments = workspace / "attachments"
    attachments.write_text("not-a-directory")

    with pytest.raises(FileExistsError):
        _client(workspace).post(
            "/api/workspace/session-1/attachments",
            params={"filename": "report.txt"},
            content=b"hi",
        )

    assert attachments.read_text() == "not-a-directory"
