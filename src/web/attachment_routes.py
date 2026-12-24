"""Chat composer attachment uploads.

Browser file drops cannot expose a client-side absolute path. This endpoint
copies the dropped file into the selected session workspace and returns the
absolute server-side path that can be inserted into the LLM message.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query, Request, Depends
from src.agent.session_access import access_session
from src.core.execution.contracts import UploadWriteError
from src.core.execution.resolver import execution_environment_for_session
from src.web.checkpoint_branch_routes import guard_generic_session_entry
from src.web.principals import web_principal

import src.config as config


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["attachments"], dependencies=[Depends(guard_generic_session_entry)])


def _safe_attachment_name(filename: str) -> str:
    """Return a basename safe to create inside the attachments directory."""
    basename = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    basename = "".join(character for character in basename if ord(character) >= 32)
    if basename in {"", ".", ".."}:
        raise ValueError("文件名无效")

    # Keep common filesystems below their 255-byte component limit without
    # discarding the extension that helps tools identify the file type.
    encoded = basename.encode("utf-8")
    if len(encoded) <= 240:
        return basename

    suffix = Path(basename).suffix
    suffix_bytes = suffix.encode("utf-8")
    available = max(1, 240 - len(suffix_bytes))
    stem_bytes = Path(basename).stem.encode("utf-8")[:available]
    stem = stem_bytes.decode("utf-8", errors="ignore") or "file"
    return f"{stem}{suffix}"


def _declared_upload_size(request: Request) -> int | None:
    """Return Content-Length when it is a non-empty digit string, else None."""
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit():
        return int(content_length)
    return None


@router.post("/workspace/{session_id}/attachments")
async def upload_workspace_attachment(
    session_id: str,
    request: Request,
    filename: str = Query(min_length=1),
):
    """Store one raw request body in the selected session workspace."""
    session_manager = request.app.state.session_manager
    session = access_session(session_manager, session_id, principal=web_principal(request), check_entry=False)
    if not session:
        raise HTTPException(status_code=404, detail=f"未找到会话 {session_id}")
    if not session.workspace_path:
        raise HTTPException(status_code=400, detail=f"会话 {session_id} 没有 workspace")

    try:
        safe_name = _safe_attachment_name(filename)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    environment = execution_environment_for_session(session)
    try:
        result = await environment.save_upload(
            str(session.workspace_path),
            safe_name,
            request.stream(),
            max_bytes=config.CODING_WORKSPACE_MAX_SIZE,
            declared_size=_declared_upload_size(request),
        )
    except UploadWriteError as error:
        logger.exception("保存会话附件失败")
        raise HTTPException(status_code=500, detail="保存附件失败，请重试") from error

    if result.status == "workspace_unavailable":
        raise HTTPException(status_code=400, detail=f"会话 {session_id} 的 workspace 不可用")
    if result.status == "outside_workspace":
        raise HTTPException(status_code=403, detail="附件目录超出会话 workspace")
    if result.status == "too_large":
        raise HTTPException(status_code=413, detail="文件超过 workspace 单文件大小限制")
    if result.status == "name_exhausted":
        raise HTTPException(status_code=409, detail="同名附件过多")

    return {
        "name": result.name,
        "relative_path": result.relative_path,
        "absolute_path": result.absolute_path,
        "size": result.size,
    }
