"""Host-local attachment upload storage for LocalExecutionEnvironment."""
from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import aiofiles

from src.core.execution.contracts import UploadResult, UploadWriteError

_ATTACHMENTS_DIR = "attachments"


def _reserve_attachment_path(directory: Path, filename: str) -> Path:
    """Atomically reserve a non-overwriting path for a new attachment."""
    source = Path(filename)
    stem = source.stem or "file"
    suffix = source.suffix

    for index in range(1000):
        candidate_name = filename if index == 0 else f"{stem} ({index}){suffix}"
        candidate = directory / candidate_name
        try:
            descriptor = os.open(
                candidate,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError:
            continue
        os.close(descriptor)
        return candidate

    raise RuntimeError("同名附件过多")


class LocalUploadMixin:
    """Host-local attachment upload storage for LocalExecutionEnvironment.

    Ownership: S4.
    """

    async def save_upload(
        self,
        workspace: str,
        filename: str,
        chunks: AsyncIterator[bytes],
        *,
        max_bytes: int,
        declared_size: int | None,
    ) -> UploadResult:
        """Store one upload under ``<workspace>/attachments``.

        Check order matches the previous route: the workspace directory, creating
        the attachments directory, a resolved path that leaves the workspace, the
        declared size, a unique name, then the streamed bytes.
        """
        workspace_dir = Path(workspace).resolve()
        if not workspace_dir.is_dir():
            return UploadResult(status="workspace_unavailable")

        attachments_dir = workspace_dir / _ATTACHMENTS_DIR
        attachments_dir.mkdir(parents=True, exist_ok=True)
        attachments_dir = attachments_dir.resolve()
        if not attachments_dir.is_relative_to(workspace_dir):
            return UploadResult(status="outside_workspace")

        if declared_size is not None and declared_size > max_bytes:
            return UploadResult(status="too_large")

        try:
            destination = _reserve_attachment_path(attachments_dir, filename)
        except RuntimeError:
            return UploadResult(status="name_exhausted")

        total_size = 0
        too_large = False
        try:
            async with aiofiles.open(destination, "wb") as output:
                async for chunk in chunks:
                    total_size += len(chunk)
                    if total_size > max_bytes:
                        too_large = True
                        break
                    await output.write(chunk)
        except Exception as error:
            destination.unlink(missing_ok=True)
            raise UploadWriteError("上传内容写入过程失败") from error
        if too_large:
            destination.unlink(missing_ok=True)
            return UploadResult(status="too_large")

        return UploadResult(
            status="saved",
            name=destination.name,
            relative_path=destination.relative_to(workspace_dir).as_posix(),
            absolute_path=str(destination.resolve()),
            size=total_size,
        )
