from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.projects.store as store_module
from src.core.workspace_manager import WorkspaceManager
from src.projects.files import LocalFileError, list_local_dir, search_workspace_files
from src.projects.store import ProjectError, ProjectStore, read_git_branch
from src.web import mention_routes, project_routes


@pytest.fixture
def store(tmp_path, monkeypatch):
    instance = ProjectStore(tmp_path / "data")
    monkeypatch.setattr(store_module, "_store", instance)
    return instance


def test_a_folder_is_registered_once_named_after_it_and_removal_leaves_it(store, tmp_path):
    folder = tmp_path / "my-app"
    folder.mkdir()
    first = store.add(str(folder))
    assert first.name == "my-app" and first.path == str(folder.resolve())
    assert store.add(str(folder) + "/", name="other").id == first.id
    assert store.rename(first.id, "  App  ").name == "App"
    assert store.remove(first.id) is True
    assert store.list() == [] and folder.is_dir()
    assert store.remove(first.id) is False


def test_paths_must_be_existing_absolute_folders(store, tmp_path):
    (tmp_path / "file.txt").write_text("x")
    for raw, message in (("", "请填写"), ("relative/dir", "完整路径"), (str(tmp_path / "missing"), "找不到"),
                         (str(tmp_path / "file.txt"), "不是文件夹")):
        with pytest.raises(ProjectError, match=message):
            store.add(raw)


def test_recently_used_projects_sort_first(store, tmp_path, monkeypatch):
    stamps = iter(["2026-11-10T00:00:01+00:00", "2026-11-10T00:00:02+00:00", "2026-11-10T00:00:03+00:00"])
    monkeypatch.setattr(store_module, "_now", lambda: next(stamps))
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    a = store.add(str(tmp_path / "a"))
    store.add(str(tmp_path / "b"))
    store.touch(a.id)
    assert [item.name for item in store.list()] == ["a", "b"]


def test_the_branch_is_read_from_git_metadata_without_running_git(tmp_path):
    checkout = tmp_path / "repo"
    (checkout / ".git").mkdir(parents=True)
    (checkout / ".git" / "HEAD").write_text("ref: refs/heads/feat/projects\n")
    assert read_git_branch(str(checkout)) == "feat/projects"
    (checkout / ".git" / "HEAD").write_text("2922e8fb5952277793e0915b6adbceb58ebef1b0\n")
    assert read_git_branch(str(checkout)) is None
    worktree = tmp_path / "wt"
    worktree.mkdir()
    (tmp_path / "gitdir").mkdir()
    (tmp_path / "gitdir" / "HEAD").write_text("ref: refs/heads/main\n")
    (worktree / ".git").write_text(f"gitdir: {tmp_path / 'gitdir'}\n")
    assert read_git_branch(str(worktree)) == "main"
    assert read_git_branch(str(tmp_path / "plain")) is None


def test_project_routes_create_list_rename_and_forget(store, tmp_path):
    folder = tmp_path / "site"
    folder.mkdir()
    app = FastAPI()
    app.include_router(project_routes.router)
    client = TestClient(app)
    created = client.post("/api/projects", json={"path": str(folder)}).json()
    assert created["name"] == "site" and created["exists"] is True and created["branch"] is None
    assert client.post("/api/projects", json={"path": str(tmp_path / "nope")}).status_code == 400
    assert client.patch(f"/api/projects/{created['id']}", json={"name": "Site"}).json()["name"] == "Site"
    assert [item["name"] for item in client.get("/api/projects").json()["projects"]] == ["Site"]
    assert client.delete(f"/api/projects/{created['id']}").json() == {"success": True}
    assert client.delete(f"/api/projects/{created['id']}").status_code == 404
    assert folder.is_dir()


def test_local_listing_puts_folders_first_and_hides_dot_entries(tmp_path):
    (tmp_path / "b.txt").write_text("hello")
    (tmp_path / "A").mkdir()
    (tmp_path / ".secret").write_text("x")
    listing = list_local_dir(str(tmp_path))
    assert [(item["name"], item["kind"]) for item in listing["entries"]] == [("A", "directory"), ("b.txt", "file")]
    assert listing["entries"][1]["size"] == 5 and listing["parent"] == str(tmp_path.resolve().parent)
    assert ".secret" in [item["name"] for item in list_local_dir(str(tmp_path), show_hidden=True)["entries"]]
    assert list_local_dir("")["path"] == str(Path.home().resolve())
    with pytest.raises(LocalFileError):
        list_local_dir(str(tmp_path / "b.txt"))


def test_workspace_file_search_matches_every_term_skips_dependencies_and_pages(tmp_path):
    (tmp_path / "src" / "chat").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "chat" / "composer.tsx").write_text("")
    (tmp_path / "src" / "app.tsx").write_text("")
    (tmp_path / "node_modules" / "pkg" / "composer.tsx").write_text("")
    found = search_workspace_files(str(tmp_path), "chat composer")
    assert [item["description"] for item in found["items"]] == ["src/chat/composer.tsx"]
    assert found["items"][0]["resource_id"] == str((tmp_path / "src/chat/composer.tsx").resolve())
    everything = search_workspace_files(str(tmp_path), "", limit=1)
    assert everything["total"] == 2 and everything["has_more"] is True
    assert [item["description"] for item in everything["items"]] == ["src/app.tsx"]
    assert search_workspace_files(None, "x") == {"items": [], "total": 0, "has_more": False}


def test_file_mentions_search_the_session_working_directory(tmp_path):
    (tmp_path / "notes.md").write_text("")
    session = SimpleNamespace(workspace_path=str(tmp_path), checkpoint_branch=None)
    app = FastAPI()
    app.state.session_manager = SimpleNamespace(get_session=lambda requested: session if requested == "s1" else None)
    app.include_router(mention_routes.router)
    page = TestClient(app).get("/api/sessions/s1/mention-resources", params={"resource_type": "file", "q": "notes"}).json()
    assert [item["name"] for item in page["items"]] == ["notes.md"]


def test_sub_sessions_inherit_a_project_folder_but_not_a_managed_session_folder(tmp_path):
    from src.agent.session_manager import SessionManager
    workspaces = WorkspaceManager(str(tmp_path / "workspaces"))
    project = tmp_path / "project"
    project.mkdir()
    managed = workspaces.create_workspace("main-1")
    sessions = {"in-project": SimpleNamespace(workspace_path=str(project)),
                "plain": SimpleNamespace(workspace_path=str(managed))}
    manager = SimpleNamespace(_workspace_manager=workspaces, get_session=sessions.get)
    assert SessionManager._project_workspace_of(manager, "in-project") == str(project.resolve())
    assert SessionManager._project_workspace_of(manager, "plain") is None
    assert SessionManager._project_workspace_of(manager, None) is None


def test_session_cleanup_never_touches_a_project_folder(tmp_path):
    workspaces = WorkspaceManager(str(tmp_path / "workspaces"))
    project = tmp_path / "project"
    project.mkdir()
    (project / "keep.txt").write_text("keep")
    workspaces.create_workspace("main-1")
    assert workspaces.cleanup_workspace("main-1") is True
    assert (project / "keep.txt").read_text() == "keep"


def test_a_new_main_session_in_a_project_works_in_its_folder(store, tmp_path):
    from src.web import api_routes
    folder = tmp_path / "proj"
    folder.mkdir()
    project = store.add(str(folder))
    calls = []

    async def create_main_session(**kwargs):
        calls.append(kwargs)
        return {"success": True}

    app = FastAPI()
    app.state.session_manager = SimpleNamespace(create_main_session=create_main_session, get_session=lambda _id: None)
    app.include_router(api_routes.router)
    client = TestClient(app)
    assert client.post("/api/sessions/main/new", json={"project_id": project.id}).json() == {"success": True}
    assert calls[-1]["workspace_path"] == str(folder.resolve())
    client.post("/api/sessions/main/new", json={})
    assert calls[-1]["workspace_path"] is None
    assert client.post("/api/sessions/main/new", json={"project_id": "missing"}).status_code == 404
    folder.rmdir()
    assert client.post("/api/sessions/main/new", json={"project_id": project.id}).status_code == 400


def test_registering_a_main_session_keeps_its_project_folder(tmp_path):
    from src.agent.session import AgentSession
    from src.agent.session_manager import SessionManager
    from src.core.workspace_manager import WorkspaceManager

    managed = tmp_path / "managed"
    project = tmp_path / "novel"
    project.mkdir()
    manager = SessionManager()
    manager._workspace_manager = WorkspaceManager(base_dir=str(managed))

    in_project = AgentSession(session_type="main")
    in_project.workspace_path = str(project)
    manager.register_main(in_project)
    plain = AgentSession(session_type="main")
    manager.register_main(plain)

    assert in_project.workspace_path == str(project)
    assert not (managed / in_project.session_id).exists()
    assert plain.workspace_path == str(managed / plain.session_id)


def test_a_draft_reads_its_projects_files_through_the_workspace_routes(store, tmp_path):
    from src.web import api_routes, workspace_changes_routes
    folder = tmp_path / "proj"
    folder.mkdir()
    (folder / "a.txt").write_text("hello\n")
    base = f"/api/workspace/project:{store.add(str(folder)).id}"
    app = FastAPI()
    app.state.session_manager = SimpleNamespace(get_session=lambda _id: None)
    app.include_router(api_routes.router)
    app.include_router(workspace_changes_routes.router)
    client = TestClient(app)
    assert client.get(f"{base}/tree").json()["entries"] == [{"path": "a.txt", "type": "file"}]
    assert client.get(f"{base}/file", params={"path": "a.txt"}).json()["content"] == "hello\n"
    assert client.get(f"{base}/changes").json()["repository"] is False
    assert client.get(f"{base}/changes/diff", params={"path": "../outside.txt"}).status_code == 403
    assert client.get("/api/workspace/project:missing/tree").status_code == 404
    folder.rename(tmp_path / "moved")
    assert client.get(f"{base}/tree").status_code == 400
