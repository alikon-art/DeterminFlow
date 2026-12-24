"""从 session.py 移出的收件箱消息。session 继续按原名导出。"""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

class _InboxDeferred(Exception):
    """内部控制信号：会话当前不能接收新消息，把消息放回队列等待恢复。"""



@dataclass(order=True)

class SessionMessage:

    """Session inbox 中的消息单元。



    priority: 数字越小优先级越高

        0 = 人类消息（最高）

        1 = Agent 间通信消息

        2 = 系统通知

    """

    priority: int

    content: str = field(compare=False)

    source: str = field(compare=False, default="human")           # "human" | "agent:<session_id>" | "system"

    source_name: str = field(compare=False, default="")           # OpenAI name 字段值

    event_callback: Callable[[dict], Awaitable[None]] | None = field(compare=False, default=None)

    max_rounds: int | None = field(compare=False, default=None)

    timestamp: float = field(compare=False, default_factory=time.time)

    # 用于回传结果给调用方的 Future

    result_future: asyncio.Future | None = field(compare=False, default=None, repr=False)
    checkpoint_recipient: dict | None = field(compare=False, default=None)
