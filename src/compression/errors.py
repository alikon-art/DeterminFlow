"""压缩相关的公开错误。"""
from __future__ import annotations

CONTEXT_WINDOW_EXCEEDED = "context_window_exceeded"


class ContextWindowExceededError(RuntimeError):
    """禁用压缩的会话上下文超过模型窗口：直接失败，不摘要、不截断。"""

    code = CONTEXT_WINDOW_EXCEEDED

    def __init__(self, estimated_tokens: int, max_context_tokens: int):
        self.estimated_tokens = int(estimated_tokens)
        self.max_context_tokens = int(max_context_tokens)
        super().__init__(
            f"{CONTEXT_WINDOW_EXCEEDED}: 上下文超过模型窗口"
            f"（估算 {self.estimated_tokens} tokens，窗口 {self.max_context_tokens} tokens）；"
            "该节点已关闭压缩，不做摘要或截断"
        )

    def error_info(self) -> dict[str, object]:
        return {
            "code": self.code,
            "estimated_tokens": self.estimated_tokens,
            "max_context_tokens": self.max_context_tokens,
        }
