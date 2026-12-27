"""Bounded image checks, conversion and byte-free result parsing, shared by every image tool."""
from __future__ import annotations

import io
import json
import warnings
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from src.core.tool_envelope import tool_failure

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 20_000_000
MAX_MODEL_IMAGE_SIDE = 1600
MAX_MODEL_IMAGE_BYTES = 2 * 1024 * 1024
_CONTENT_TYPES = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif"}


def image_error(message: str, *, code: str) -> dict:
    """The ``workspace_image_*`` reasons predate plugin images and stay stable for both."""
    return tool_failure("failed_precondition", code, message[:200], "ask_user")


def _bounded(width: int, height: int) -> dict | None:
    if width <= 0 or height <= 0:
        return image_error("图片尺寸无效", code="workspace_image_corrupt")
    if width > MAX_IMAGE_SIDE or height > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
        return image_error("图片尺寸超过限制", code="workspace_image_too_large")
    return None


def inspect_image_bytes(data: object) -> dict:
    """Verify file structure AND decode the first frame, with limits before allocation."""
    if not isinstance(data, (bytes, bytearray)) or not data:
        return image_error("图片内容为空或不是字节", code="workspace_image_unsupported")
    if len(data) > MAX_IMAGE_BYTES:
        return image_error("图片超过 8 MiB", code="workspace_image_too_large")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                kind = (image.format or "").lower()
                if kind not in _CONTENT_TYPES:
                    return image_error("支持 PNG、JPEG、WebP 和 GIF 图片", code="workspace_image_unsupported")
                width, height = image.size
                error = _bounded(width, height)
                if error:
                    return error
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.seek(0)
                image.load()
        return {"kind": kind, "width": width, "height": height, "content_type": _CONTENT_TYPES[kind]}
    except (Image.DecompressionBombWarning, Image.DecompressionBombError):
        return image_error("图片像素数超过限制", code="workspace_image_too_large")
    except UnidentifiedImageError:
        return image_error("无法识别图片内容", code="workspace_image_unsupported")
    except (OSError, ValueError, SyntaxError, EOFError):
        return image_error("图片数据损坏或不完整", code="workspace_image_corrupt")


def model_image_bytes(data: bytes) -> tuple[bytes, str]:
    """Create a request-only first frame; strip metadata and preserve stored original bytes."""
    with Image.open(io.BytesIO(data)) as original:
        original.seek(0)
        image = ImageOps.exif_transpose(original).convert("RGBA")
        image.thumbnail((MAX_MODEL_IMAGE_SIDE, MAX_MODEL_IMAGE_SIDE), Image.Resampling.LANCZOS)
        flattened = Image.new("RGB", image.size, "white")
        flattened.paste(image, mask=image.getchannel("A"))
        result = io.BytesIO()
        flattened.save(result, format="PNG")
        if result.tell() <= MAX_MODEL_IMAGE_BYTES:
            return result.getvalue(), "image/png"
        result = io.BytesIO()
        flattened.save(result, format="JPEG", quality=85)
        if result.tell() > MAX_MODEL_IMAGE_BYTES:
            raise ValueError("图片转换结果超过限制")
        return result.getvalue(), "image/jpeg"


def convert_for_model(data: bytes) -> tuple[bytes, str] | dict:
    try:
        return model_image_bytes(data)
    except (OSError, ValueError):
        return image_error("图片转换失败", code="workspace_image_corrupt")


def result_data(content: object, keys: set[str]) -> dict | None:
    """``data`` of a plain success envelope that carries exactly these keys."""
    payload = content
    if isinstance(content, str):
        try:
            payload = json.loads(content)
        except (TypeError, ValueError, json.JSONDecodeError):
            return None
    if (not isinstance(payload, dict) or set(payload) != {"ok", "status", "data"}
            or payload["ok"] is not True or payload["status"] != "done"):
        return None
    data = payload["data"]
    return data if isinstance(data, dict) and set(data) == keys else None


def image_fields(ref: dict) -> dict | None:
    """The validated image facts shared by every reference kind."""
    content_type = ref.get("content_type")
    width = ref.get("width")
    height = ref.get("height")
    size = ref.get("size")
    digest = ref.get("sha256")
    if not isinstance(content_type, str) or content_type not in _CONTENT_TYPES.values():
        return None
    if type(width) is not int or type(height) is not int or type(size) is not int:
        return None
    if _bounded(width, height) is not None:
        return None
    if not 1 <= size <= MAX_IMAGE_BYTES:
        return None
    if not isinstance(digest, str) or len(digest) != 64 or any(
        char not in "0123456789abcdef" for char in digest
    ):
        return None
    return {"content_type": content_type, "width": width, "height": height, "size": size, "sha256": digest}


def encode_image_data_url(content_type: str, content: bytes) -> str:
    import base64

    encoded = base64.b64encode(content).decode("ascii")
    return f"data:{content_type};base64,{encoded}"


def image_url_block(content_type: str, content: bytes) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": encode_image_data_url(content_type, content)}}


def payload_contains_bytes(value: object) -> bool:
    if isinstance(value, (bytes, bytearray)):
        return True
    if isinstance(value, dict):
        return any(payload_contains_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(payload_contains_bytes(item) for item in value)
    if isinstance(value, str) and "base64," in value:
        return True
    return False
