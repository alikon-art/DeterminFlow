from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.projects.git_changes as git_changes
from src.projects.git_changes import file_diff, list_changes
from src.web.workspace_changes_routes import router


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "init.defaultBranch=main", *args],
                   cwd=cwd, check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init")
    (tmp_path / ".gitignore").write_text("ignored.log\n")
    (tmp_path / "kept.py").write_text("a = 1\nb = 2\n")
    (tmp_path / "gone.py").write_text("x = 1\n")
    (tmp_path / "logo.bin").write_bytes(b"\0\1\2")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "base")
    return tmp_path


def by_path(result: dict) -> dict[str, dict]:
    return {item["path"]: item for item in result["files"]}


def test_a_plain_folder_is_not_a_repository(tmp_path: Path):
    (tmp_path / "notes.md").write_text("hi\n")
    assert list_changes(str(tmp_path)) == {"repository": False, "files": [], "truncated": False}


def test_changes_list_modified_added_deleted_and_binary_but_not_ignored(repo: Path):
    (repo / "kept.py").write_text("a = 1\nb = 3\nc = 4\n")
    (repo / "gone.py").unlink()
    (repo / "new.md").write_text("one\ntwo\n")
    (repo / "logo.bin").write_bytes(b"\0\x09\x09")
    (repo / "ignored.log").write_text("noise\n")

    files = by_path(list_changes(str(repo)))

    assert set(files) == {"kept.py", "gone.py", "new.md", "logo.bin"}
    assert files["kept.py"] | {} == {"path": "kept.py", "status": "M", "additions": 2, "deletions": 1, "binary": False}
    assert (files["gone.py"]["status"], files["gone.py"]["deletions"]) == ("D", 1)
    assert (files["new.md"]["status"], files["new.md"]["additions"]) == ("A", 2)
    assert files["logo.bin"]["binary"] is True


def test_a_workspace_inside_a_repository_sees_only_its_subtree(repo: Path):
    (repo / "book").mkdir()
    (repo / "book" / "ch1.md").write_text("start\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "book")
    (repo / "book" / "ch1.md").write_text("start\nmore\n")
    (repo / "kept.py").write_text("changed\n")

    assert [item["path"] for item in list_changes(str(repo / "book"))["files"]] == ["ch1.md"]
    assert "+more" in file_diff(str(repo / "book"), "ch1.md")["diff"]


def test_a_repository_without_commits_lists_its_files_as_added(tmp_path: Path):
    git(tmp_path, "init")
    (tmp_path / "draft.md").write_text("x\n")
    files = by_path(list_changes(str(tmp_path)))
    assert files["draft.md"]["status"] == "A"
    assert "+x" in file_diff(str(tmp_path), "draft.md")["diff"]


def test_file_diff_for_modified_untracked_and_binary_files(repo: Path):
    (repo / "kept.py").write_text("a = 1\nb = 3\n")
    (repo / "new.md").write_text("hello\n")
    (repo / "logo.bin").write_bytes(b"\0\7")

    modified = file_diff(str(repo), "kept.py")
    assert "-b = 2" in modified["diff"] and "+b = 3" in modified["diff"]
    assert modified["binary"] is False and modified["truncated"] is False
    assert "+hello" in file_diff(str(repo), "new.md")["diff"]
    assert file_diff(str(repo), "logo.bin") == {"path": "logo.bin", "binary": True, "truncated": False, "total_lines": 0, "diff": ""}


def test_a_long_diff_is_cut(repo: Path, monkeypatch):
    monkeypatch.setattr(git_changes, "MAX_DIFF_LINES", 5)
    (repo / "kept.py").write_text("".join(f"line {n}\n" for n in range(40)))
    result = file_diff(str(repo), "kept.py")
    assert result["truncated"] is True
    assert len(result["diff"].splitlines()) == 5
    assert result["total_lines"] > 5


def test_routes_resolve_the_session_workspace_and_refuse_paths_outside_it(repo: Path):
    (repo / "kept.py").write_text("a = 1\n")
    sessions = {"s1": SimpleNamespace(workspace_path=str(repo)), "bare": SimpleNamespace(workspace_path=None)}
    app = FastAPI()
    app.include_router(router)
    app.state.session_manager = SimpleNamespace(get_session=sessions.get)
    client = TestClient(app)

    listed = client.get("/api/workspace/s1/changes").json()
    assert [item["path"] for item in listed["files"]] == ["kept.py"]
    assert "-b = 2" in client.get("/api/workspace/s1/changes/diff", params={"path": "kept.py"}).json()["diff"]
    assert client.get("/api/workspace/s1/changes/diff", params={"path": "../outside.txt"}).status_code == 403
    assert client.get("/api/workspace/missing/changes").status_code == 404
    assert client.get("/api/workspace/bare/changes").status_code == 400
