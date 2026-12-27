"""Let a plugin tool return an image."""
from __future__ import annotations

from typing import Any


async def tool_image_result(image: bytes, *, text: str = "") -> dict[str, Any]:
    """保存图片并返回可直接作为工具结果的外壳，结果只含说明文字和图片引用。

    会话和模型取自当前工具调用。当前会话不能接收图片、图片不合规或保存失败时返回失败外壳。
    """
    from src.core.tool_images import create_tool_image_result

    return await create_tool_image_result(image, text=text)
