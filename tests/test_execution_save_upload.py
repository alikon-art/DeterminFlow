"""Direct results of LocalExecutionEnvironment.save_upload."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from src.core.execution.contracts import LocalExecutionSettings, UploadResult, UploadWriteError
from src.core.execution.local import LocalExecutionEnvironment

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _environment(tmp_path: Path) -> LocalExecutionEnvironment:
    settings = LocalExecutionSettings(
        workspace_path=str(tmp_path),
        path_sandbox_enabled=True,
        max_file_size=1024,
    )
    return LocalExecutionEnvironment(settings, run_io=asyncio.to_thread)


async def _chunks(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


async def _unread_chunks() -> AsyncIterator[bytes]:
    raise AssertionError("should not read chunks")
    yield b""


def _take_every_name(directory: Path, filename: str) -> None:
    source = Path(filename)
    stem = source.stem or "file"
    suffix = source.suffix
    for index in range(1000):
        name = filename if index == 0 else f"{stem} ({index}){suffix}"
        (directory / name).write_bytes(b"kept")


async def test_save_upload_saved(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    result = await _environment(tmp_path).save_upload(
        str(workspace),
        "note.txt",
        _chunks(b"hello", b" world"),
        max_bytes=100,
        declared_size=None,
    )

    stored = (workspace / "attachments" / "note.txt").resolve()
    assert result == UploadResult(
        status="saved",
        name="note.txt",
        relative_path="attachments/note.txt",
        absolute_path=str(stored),
        size=11,
    )
    assert stored.read_bytes() == b"hello world"


async def test_save_upload_too_large_when_declared_size_exceeds_limit(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    result = await _environment(tmp_path).save_upload(
        str(workspace),
        "note.txt",
        _unread_chunks(),
        max_bytes=4,
        declared_size=11,
    )

    attachments = workspace / "attachments"
    assert result == UploadResult(status="too_large")
    assert attachments.is_dir()
    assert list(attachments.iterdir()) == []


async def test_save_upload_too_large_deletes_partial(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    destination = workspace / "attachments" / "note.txt"
    seen: dict[str, bool] = {}

    async def chunks():
        yield b"hello"
        seen["continued"] = destination.is_file()
        yield b"!!"

    result = await _environment(tmp_path).save_upload(
        str(workspace),
        "note.txt",
        chunks(),
        max_bytes=6,
        declared_size=5,
    )

    assert seen["continued"] is True
    assert result == UploadResult(status="too_large")
    assert not destination.exists()


async def test_save_upload_name_exhausted(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    attachments = workspace / "attachments"
    attachments.mkdir()
    _take_every_name(attachments, "note.txt")

    result = await _environment(tmp_path).save_upload(
        str(workspace),
        "note.txt",
        _chunks(b"new"),
        max_bytes=100,
        declared_size=None,
    )

    assert result == UploadResult(status="name_exhausted")
    assert (attachments / "note.txt").read_bytes() == b"kept"
    assert (attachments / "note (999).txt").read_bytes() == b"kept"
    assert not (attachments / "note (1000).txt").exists()


async def test_save_upload_workspace_unavailable(tmp_path):
    workspace = tmp_path / "not-a-directory"
    workspace.write_bytes(b"x")
    result = await _environment(tmp_path).save_upload(
        str(workspace),
        "note.txt",
        _unread_chunks(),
        max_bytes=10,
        declared_size=None,
    )

    assert result == UploadResult(status="workspace_unavailable")
    assert workspace.read_bytes() == b"x"
    assert not (tmp_path / "attachments").exists()


async def test_save_upload_outside_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "attachments").symlink_to(outside)

    result = await _environment(tmp_path).save_upload(
        str(workspace),
        "note.txt",
        _unread_chunks(),
        max_bytes=100,
        declared_size=None,
    )

    assert result == UploadResult(status="outside_workspace")
    assert list(outside.iterdir()) == []


async def test_save_upload_reraises_after_deleting_partial(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    destination = workspace / "attachments" / "note.txt"
    seen: dict[str, bool] = {}

    async def chunks():
        yield b"partial"
        seen["continued"] = destination.is_file()
        raise RuntimeError("disk failed")

    with pytest.raises(UploadWriteError) as captured:
        await _environment(tmp_path).save_upload(
            str(workspace),
            "note.txt",
            chunks(),
            max_bytes=100,
            declared_size=None,
        )

    assert isinstance(captured.value.__cause__, RuntimeError)
    assert str(captured.value.__cause__) == "disk failed"
    assert seen["continued"] is True
    assert not destination.exists()
