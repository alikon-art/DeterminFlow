"""Images returned by plugin tools: per-session files plus byte-free references.

``<data dir>/tool-images/<session id>/<sha256>`` holds the bytes. Tool results,
checkpoints and compression only ever carry ``tool_image_ref``.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

from src import config
from src.core.image_content import (
    MAX_IMAGE_BYTES,
    MAX_MODEL_IMAGE_BYTES,
    MAX_MODEL_IMAGE_SIDE,
    convert_for_model,
    image_fields,
    inspect_image_bytes,
    result_data,
)
from src.core.tool_envelope import tool_failure

logger = logging.getLogger(__name__)

TOOL_IMAGE_REF_KEY = "tool_image_ref"
MAX_SESSION_IMAGES = 200
# tool_end events cut results at 2000 characters; a cut reference can no longer be parsed.
MAX_RESULT_TEXT_CHARS = 1500
_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REF_FIELDS = {"sha256", "content_type", "width", "height", "size"}
_INLINE_BASE64 = re.compile(r"base64,[^\s\"'<>()]*", re.IGNORECASE)


class StoredToolImage(NamedTuple):
    content: bytes
    content_type: str
    width: int
    height: int


def _session_directory(session_id: str, data_dir: Path | None = None) -> Path:
    if not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id):
        raise ValueError("invalid session id for tool images")
    return Path(data_dir or config.DATA_DIR) / "tool-images" / session_id


def _verified_bytes(path: Path) -> bytes | None:
    """The file's bytes when they still match its name; None when missing or damaged."""
    try:
        if path.is_symlink() or path.parent.is_symlink() or path.stat().st_size > MAX_IMAGE_BYTES:
            return None
        content = path.read_bytes()
    except OSError:
        return None
    return content if hashlib.sha256(content).hexdigest() == path.name else None


def _store(directory: Path, digest: str, content: bytes) -> None:
    for path in (directory.parent, directory):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.is_symlink():
            raise OSError("tool image directory must not be a symlink")
        path.chmod(0o700)
    target = directory / digest
    if _verified_bytes(target) is None:
        descriptor, temporary = tempfile.mkstemp(prefix=".tmp-", dir=directory)  # created as 0600
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
            os.replace(temporary, target)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
    # Explicit, because the file clock is too coarse to order images saved back to back.
    now = time.time_ns()
    os.utime(target, ns=(now, now))
    _drop_oldest(directory, keep=digest)


def _drop_oldest(directory: Path, *, keep: str) -> None:
    others = []
    for path in directory.iterdir():
        if path.name != keep and _DIGEST.fullmatch(path.name):
            try:
                others.append((path.stat().st_mtime_ns, path.name))
            except FileNotFoundError:
                continue
    for _modified, name in sorted(others)[:max(0, len(others) + 1 - MAX_SESSION_IMAGES)]:
        (directory / name).unlink(missing_ok=True)


def save_tool_image(session_id: str, content: bytes, inspected: dict) -> dict[str, Any]:
    """Store an image that passed ``inspect_image_bytes`` and return its reference."""
    digest = hashlib.sha256(content).hexdigest()
    _store(_session_directory(session_id), digest, content)
    return {
        "sha256": digest,
        "content_type": inspected["content_type"],
        "width": inspected["width"],
        "height": inspected["height"],
        "size": len(content),
    }


def read_tool_image(session_id: str, sha256: str) -> StoredToolImage | None:
    """One session's image by digest. None when it is missing, damaged or not this session's."""
    if not isinstance(sha256, str) or not _DIGEST.fullmatch(sha256):
        return None
    try:
        content = _verified_bytes(_session_directory(session_id) / sha256)
    except ValueError:
        return None
    if content is None:
        return None
    inspected = inspect_image_bytes(content)
    if "error" in inspected:
        return None
    return StoredToolImage(content, inspected["content_type"], inspected["width"], inspected["height"])


def remove_session_images(session_id: str, *, data_dir: Path | None = None) -> None:
    """Best effort: a failed cleanup never blocks deleting or archiving the session."""
    try:
        shutil.rmtree(_session_directory(session_id, data_dir))
    except FileNotFoundError:
        pass
    except (OSError, ValueError):
        logger.warning("清理会话 %s 的工具图片失败", session_id, exc_info=True)


def copy_session_images(refs: Iterable[dict], source_session_id: str, target_session_id: str) -> None:
    """Best effort: give a forked session its own copy of the images its history refers to."""
    # Oldest first, so the copies keep the order in which the cap drops them.
    digests = list(dict.fromkeys(ref["sha256"] for ref in reversed(list(refs))))[:MAX_SESSION_IMAGES]
    for digest in reversed(digests):
        try:
            content = _verified_bytes(_session_directory(source_session_id) / digest)
            if content is not None:
                _store(_session_directory(target_session_id), digest, content)
        except (OSError, ValueError):
            logger.warning("分叉会话 %s 的工具图片复制失败", target_session_id, exc_info=True)


async def copy_record_images(record: list[dict], source_session_id: str, target_session_id: str) -> None:
    """``copy_session_images`` for every reference in a forked session's record."""
    refs = [ref for entry in record if (ref := parse_tool_image_ref(entry.get("content"))) is not None]
    if not refs:
        return
    try:
        await asyncio.to_thread(copy_session_images, refs, source_session_id, target_session_id)
    except Exception:
        logger.warning("分叉会话 %s 的工具图片复制失败", target_session_id, exc_info=True)


def parse_tool_image_ref(content: object) -> dict | None:
    """The reference of an exact ``tool_image_result`` success; anything else is None."""
    data = result_data(content, {"text", TOOL_IMAGE_REF_KEY})
    if data is None or not isinstance(data["text"], str):
        return None
    ref = data[TOOL_IMAGE_REF_KEY]
    if not isinstance(ref, dict) or set(ref) != _REF_FIELDS:
        return None
    return image_fields(ref)


def tool_image_text(content: object) -> str:
    data = result_data(content, {"text", TOOL_IMAGE_REF_KEY})
    return data["text"] if data is not None else ""


def _model_bytes(session_id: str, ref: dict) -> tuple[bytes, str] | dict:
    image = read_tool_image(session_id, ref["sha256"])
    if image is None or (image.content_type, image.width, image.height, len(image.content)) != (
        ref["content_type"], ref["width"], ref["height"], ref["size"],
    ):
        return tool_failure("not_found", "tool_image_missing", "截图已不在，请重新截图", "refresh_first")
    if (image.content_type in {"image/jpeg", "image/png"}
            and max(image.width, image.height) <= MAX_MODEL_IMAGE_SIDE
            and len(image.content) <= MAX_MODEL_IMAGE_BYTES):
        # Small enough already: re-encoding a JPEG screenshot as PNG only makes it bigger.
        return image.content, image.content_type
    return convert_for_model(image.content)


async def load_tool_image_for_model(ref: dict) -> tuple[bytes, str] | dict:
    """Only ever read the calling session's own directory, whatever the reference claims."""
    from src.core.tool_execution import run_managed_sync
    from src.session.context import get_session_context

    session_id = get_session_context().get("session_id")
    return await run_managed_sync(_model_bytes, session_id, ref, operation="workspace_image")


def _bounded_text(text: str) -> str:
    """Cut the text so that its JSON form, escapes included, stays within the limit."""
    used = 0
    for index, char in enumerate(text):
        used += len(json.dumps(char, ensure_ascii=False)) - 2
        if used > MAX_RESULT_TEXT_CHARS:
            return text[:index] + "…"
    return text


def _refusal(context: dict) -> dict | None:
    """Why the calling session cannot receive images, or None when it can."""
    from src.core.image_delivery import model_supports_image_input, unsupported_model_error
    from src.extension_api import TOOLS_IMAGES
    from src.session_runtime.model_resolution import RUNTIME_NATIVE

    session = context.get("session")
    if getattr(session, "runtime_kind", RUNTIME_NATIVE) == RUNTIME_NATIVE:
        model = context.get("model_id")
        return None if model_supports_image_input(model) else unsupported_model_error(model)
    host = getattr(session, "_delegate_host", None)
    if host is not None and host.declares(TOOLS_IMAGES):
        return None
    return tool_failure(
        "failed_precondition", "tool_image_unsupported_runtime",
        "当前会话的 CLI 运行时没有声明能接收工具返回的图片，图片未保存。", "ask_user",
    )


async def create_tool_image_result(image: bytes, *, text: str = "") -> dict:
    from src.core.tool_execution import ToolExecutionTimeout, run_managed_sync
    from src.session.context import get_session_context

    context = get_session_context()
    session_id = context.get("session_id")
    if not isinstance(session_id, str) or not _SESSION_ID.fullmatch(session_id):
        return tool_failure(
            "failed_precondition", "tool_image_session_missing", "当前调用没有可用的会话，图片未保存。", "stop",
        )
    refusal = _refusal(context)
    if refusal is not None:
        return refusal
    inspected = await run_managed_sync(inspect_image_bytes, image, operation="tool_image")
    if "error" in inspected:
        return inspected
    try:
        ref = await run_managed_sync(save_tool_image, session_id, bytes(image), inspected, operation="tool_image")
    except ToolExecutionTimeout:
        raise
    except OSError:
        logger.warning("会话 %s 的工具图片保存失败", session_id, exc_info=True)
        return tool_failure("unavailable", "tool_image_storage_failed", "图片保存失败，可以稍后重试。", "retry_later")
    # A page address may itself be a data URL; results never carry encoded bytes.
    text = _bounded_text(_INLINE_BASE64.sub("（内嵌数据已省略）", text))
    return {"ok": True, "status": "done", "data": {"text": text, TOOL_IMAGE_REF_KEY: ref}}
