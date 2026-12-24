"""Git worktree registration for one session directory."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from src.projects.worktree import (
    WorktreeError,
    WorktreeInfo,
    create_worktree,
    load_worktree_info,
    main_repository,
    remove_worktree,
)


@pytest.fixture(autouse=True)
def git_identity(monkeypatch, tmp_path):
    config = tmp_path / "empty-gitconfig"
    config.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Worktree Test")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "worktree-test@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Worktree Test")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "worktree-test@example.com")


def run_git(repo: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repo), "-c", "commit.gpgsign=false", *args],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    return completed.stdout.strip()


def init_repo(path: Path) -> str:
    path.mkdir()
    run_git(path, "init", "-b", "main")
    (path / "README").write_text("hello\n", encoding="utf-8")
    run_git(path, "add", "README")
    run_git(path, "commit", "-m", "init")
    return run_git(path, "rev-parse", "HEAD")


def branch_exists(repo: Path, branch: str) -> bool:
    completed = subprocess.run(
        ["git", "-C", str(repo), "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
        capture_output=True,
    )
    return completed.returncode == 0


def commit_file(repo: Path, name: str, text: str) -> None:
    (repo / name).write_text(text, encoding="utf-8")
    run_git(repo, "add", "--", name)
    run_git(repo, "commit", "-m", name)


def test_create_writes_record_and_checks_out_branch(tmp_path):
    repo = tmp_path / "repo"
    base = init_repo(repo)
    root = tmp_path / "sessions"
    info = create_worktree(str(repo), root, "sess-001", "HEAD", "Feature")
    assert isinstance(info, WorktreeInfo)
    assert info.path == str((root / "sess-001").resolve())
    assert info.branch == "df/Feature-sess-001"
    assert info.base_commit == base
    assert info.repo_path == main_repository(str(repo))
    assert os.path.samefile(info.repo_path, repo)
    assert os.path.samefile(info.path, root / "sess-001")
    assert run_git(Path(info.path), "rev-parse", "--abbrev-ref", "HEAD") == info.branch
    assert run_git(Path(info.path), "rev-parse", "HEAD") == base
    raw = json.loads((root / "sess-001.json").read_text(encoding="utf-8"))
    assert list(raw) == ["path", "branch", "base_commit", "repo_path"]
    assert raw == {
        "path": info.path, "branch": info.branch, "base_commit": info.base_commit, "repo_path": info.repo_path,
    }
    assert load_worktree_info(root, "sess-001") == info


def test_second_worktree_uses_main_repository_and_worktree_head(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    root = tmp_path / "sessions"
    first = create_worktree(str(repo), root, "firstses", "HEAD", "one")
    main = main_repository(first.path)
    head = run_git(Path(first.path), "rev-parse", "HEAD")
    assert main is not None and os.path.samefile(main, repo)
    second = create_worktree(main, root, "secondse", head, "two")
    assert second.repo_path == first.repo_path == main
    assert second.base_commit == head == first.base_commit
    assert second.branch == "df/two-secondse"
    assert second.path == str((root / "secondse").resolve())
    assert load_worktree_info(root, "secondse") == second
    assert run_git(Path(second.path), "rev-parse", "HEAD") == head


def test_main_repository_for_repo_worktree_and_non_repo(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    info = create_worktree(str(repo), tmp_path / "sessions", "mainsess", "HEAD", None)
    assert main_repository(str(repo)) is not None
    assert os.path.samefile(main_repository(str(repo)), repo)
    assert os.path.samefile(main_repository(info.path), repo)
    plain = tmp_path / "plain"
    plain.mkdir()
    assert main_repository(str(plain)) is None
    assert main_repository(str(tmp_path / "missing")) is None
    assert main_repository(str(repo / "README")) is None
    bare = tmp_path / "bare.git"
    run_git(tmp_path, "init", "--bare", str(bare))
    assert main_repository(str(bare)) is None


def test_empty_repository_is_rejected(tmp_path):
    repo = tmp_path / "empty"
    repo.mkdir()
    run_git(repo, "init", "-b", "main")
    root = tmp_path / "sessions"
    with pytest.raises(WorktreeError, match="还没有提交"):
        create_worktree(str(repo), root, "emptyses", "HEAD", None)
    assert not (root / "emptyses").exists()
    assert not (root / "emptyses.json").exists()
    assert run_git(repo, "branch", "--list") == ""


def test_branch_hint_is_sanitized(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    root = tmp_path / "sessions"
    cases = (
        (None, "session"),
        ("Hello World!", "HelloWorld"),
        ("foo..bar", "foobar"),
        ("../.-secret", "secret"),
        ("a" * 80, "a" * 40),
        ("!!!中文", "session"),
    )
    assert len(cases) <= 6
    for index, (hint, label) in enumerate(cases):
        session = f"hint{index:04d}"
        info = create_worktree(str(repo), root, session, "HEAD", hint)
        assert info.branch == f"df/{label}-{session}", hint
        assert ".." not in info.branch


@pytest.mark.parametrize("session_id", ["../evil", "..", "a/b", "foo bar", "", "a\\b"])
def test_unsafe_session_id_is_rejected(tmp_path, session_id):
    root = tmp_path / "sessions"
    with pytest.raises(WorktreeError, match="会话编号"):
        create_worktree(str(tmp_path), root, session_id, "HEAD", "hint")
    with pytest.raises(WorktreeError, match="会话编号"):
        load_worktree_info(root, session_id)
    with pytest.raises(WorktreeError, match="会话编号"):
        remove_worktree(root, session_id)
    assert not root.exists()


def test_remove_deletes_unused_branch(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    root = tmp_path / "sessions"
    info = create_worktree(str(repo), root, "plainrem", "HEAD", None)
    assert remove_worktree(root, "plainrem") is False
    assert not Path(info.path).exists()
    assert not branch_exists(repo, info.branch)
    assert not (root / "plainrem.json").exists()
    assert load_worktree_info(root, "plainrem") is None


def test_remove_keeps_branch_with_new_commits(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    root = tmp_path / "sessions"
    info = create_worktree(str(repo), root, "keepbran", "HEAD", "keep")
    commit_file(Path(info.path), "note.txt", "note\n")
    assert remove_worktree(root, "keepbran") is True
    assert not Path(info.path).exists()
    assert branch_exists(repo, info.branch)
    assert not (root / "keepbran.json").exists()


def test_remove_prunes_deleted_worktree_directory(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    root = tmp_path / "sessions"
    info = create_worktree(str(repo), root, "prunedok", "HEAD", None)
    shutil.rmtree(info.path)
    assert remove_worktree(root, "prunedok") is False
    assert not branch_exists(repo, info.branch)
    assert not (root / "prunedok.json").exists()
    assert info.path not in run_git(repo, "worktree", "list")


def test_remove_keeps_committed_branch_when_directory_is_gone(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    root = tmp_path / "sessions"
    info = create_worktree(str(repo), root, "gonekeep", "HEAD", "gone")
    commit_file(Path(info.path), "note.txt", "note\n")
    shutil.rmtree(info.path)
    assert remove_worktree(root, "gonekeep") is True
    assert branch_exists(repo, info.branch)
    assert not (root / "gonekeep.json").exists()
    assert info.path not in run_git(repo, "worktree", "list")


def test_missing_record_returns_none(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    assert load_worktree_info(root, "missing1") is None
    assert remove_worktree(root, "missing1") is None


def test_corrupt_record_raises(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    broken = root / "badsess1.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(WorktreeError, match="损坏"):
        load_worktree_info(root, "badsess1")
    with pytest.raises(WorktreeError, match="损坏"):
        remove_worktree(root, "badsess1")
    assert broken.is_file()
    (root / "badsess2.json").write_text(json.dumps({"path": 1}), encoding="utf-8")
    with pytest.raises(WorktreeError, match="损坏"):
        load_worktree_info(root, "badsess2")


def test_unknown_base_ref_is_rejected(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    with pytest.raises(WorktreeError, match="基线"):
        create_worktree(str(repo), tmp_path / "sessions", "badbase1", "no-such-ref", None)
    assert not branch_exists(repo, "df/session-badbase1")
    assert not (tmp_path / "sessions" / "badbase1").exists()


def test_existing_branch_is_rejected_without_deleting_it(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    run_git(repo, "branch", "df/session-dupesess")
    with pytest.raises(WorktreeError, match="已经存在"):
        create_worktree(str(repo), tmp_path / "sessions", "dupesess", "HEAD", None)
    assert branch_exists(repo, "df/session-dupesess")
    assert not (tmp_path / "sessions" / "dupesess").exists()


def test_existing_directory_is_rejected(tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    root = tmp_path / "sessions"
    target = root / "dirtaken"
    target.mkdir(parents=True)
    (target / "keep.txt").write_text("keep\n", encoding="utf-8")
    with pytest.raises(WorktreeError, match="目录已经存在"):
        create_worktree(str(repo), root, "dirtaken", "HEAD", None)
    assert (target / "keep.txt").read_text(encoding="utf-8") == "keep\n"
    assert not branch_exists(repo, "df/session-dirtaken")
    assert not (root / "dirtaken.json").exists()


def test_non_repository_is_rejected(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    with pytest.raises(WorktreeError, match="不是可用的 Git 仓库"):
        create_worktree(str(plain), tmp_path / "sessions", "notrepo1", "HEAD", None)


def test_create_failure_rolls_back_worktree_and_branch(monkeypatch, tmp_path):
    repo = tmp_path / "repo"
    init_repo(repo)
    root = tmp_path / "sessions"

    def fail_replace(src, dst):
        raise OSError("simulated write failure")

    monkeypatch.setattr("src.projects.worktree.os.replace", fail_replace)
    with pytest.raises(WorktreeError, match="无法写入 worktree 记录"):
        create_worktree(str(repo), root, "sessfail", "HEAD", "demo")
    assert list(root.iterdir()) == []
    assert not branch_exists(repo, "df/demo-sessfail")


def test_failed_add_removes_branch_git_left_behind(monkeypatch, tmp_path):
    # ``git worktree add -b`` creates the branch before post-checkout. A hook that
    # exits 1 then leaves the branch and worktree directory. Directory mode cannot
    # force that failure when the test runs as root.
    repo = tmp_path / "repo"
    init_repo(repo)
    root = tmp_path / "sessions"
    marker = tmp_path / "branch-at-failure"
    monkeypatch.setenv("WORKTREE_FAIL_MARKER", str(marker))
    hook = repo / ".git" / "hooks" / "post-checkout"
    hook.write_text(
        "#!/bin/sh\n"
        'git rev-parse --abbrev-ref HEAD > "$WORKTREE_FAIL_MARKER"\n'
        "exit 1\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)
    with pytest.raises(WorktreeError, match="建立 worktree 失败"):
        create_worktree(str(repo), root, "locked01", "HEAD", "lock")
    assert marker.read_text(encoding="utf-8").strip() == "df/lock-locked01"
    assert not branch_exists(repo, "df/lock-locked01")
    assert not (root / "locked01").exists()
    assert not (root / "locked01.json").exists()


def test_remove_when_repository_is_missing_drops_record(tmp_path):
    root = tmp_path / "sessions"
    root.mkdir()
    record = root / "gonerepo.json"
    record.write_text(json.dumps({
        "path": str(tmp_path / "wt"),
        "branch": "df/session-gonerepo",
        "base_commit": "a" * 40,
        "repo_path": str(tmp_path / "missing-repo"),
    }), encoding="utf-8")
    assert remove_worktree(root, "gonerepo") is True
    assert not record.exists()
    assert not (tmp_path / "missing-repo").exists()
