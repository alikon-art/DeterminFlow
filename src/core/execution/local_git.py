"""Host-local Git and worktree operations for LocalExecutionEnvironment.

Each method runs the existing project helper on a worker thread via
asyncio.to_thread. Arguments, return values, and exceptions pass through
unchanged. The injected run_io executor is not used.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.projects.worktree import WorktreeInfo


class LocalGitMixin:
    """Host-local Git and worktree operations for LocalExecutionEnvironment.

    Ownership: S2.
    """

    async def git_is_repository(self, workspace: str) -> bool:
        from src.projects.git_changes import is_repository

        return await asyncio.to_thread(is_repository, workspace)

    async def git_changes(self, workspace: str) -> dict:
        from src.projects.git_changes import list_changes

        return await asyncio.to_thread(list_changes, workspace)

    async def git_file_diff(self, workspace: str, relative: str) -> dict:
        from src.projects.git_changes import file_diff

        return await asyncio.to_thread(file_diff, workspace, relative)

    async def git_main_repository(self, path: str) -> str | None:
        from src.projects.worktree import main_repository

        return await asyncio.to_thread(main_repository, path)

    async def git_head_commit(self, folder: str) -> str:
        from src.projects.worktree import git_head_commit

        return await asyncio.to_thread(git_head_commit, folder)

    async def create_worktree(
        self,
        repo_path: str,
        root: Path,
        session_id: str,
        base_ref: str,
        branch_hint: str | None,
    ) -> WorktreeInfo:
        from src.projects.worktree import create_worktree

        return await asyncio.to_thread(
            create_worktree, repo_path, root, session_id, base_ref, branch_hint,
        )

    async def remove_worktree(self, root: Path, session_id: str) -> bool | None:
        from src.projects.worktree import remove_worktree

        return await asyncio.to_thread(remove_worktree, root, session_id)
