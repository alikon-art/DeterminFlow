"""从 session.py 移出的收件箱消息。session 继续按原名导出。"""
import asyncio
import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

_next_seq = itertools.count(1).__next__


def next_message_seq() -> int:
    """进程内单调递增的到达序号。"""
    return _next_seq()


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
    # 会话间消息的来源。旧消息没有这个字段，读取时保持为空。
    agent_source: dict | None = field(compare=False, default=None)
    # 同优先级按到达顺序出队。放回队列时沿用原序号。
    seq: int = field(default_factory=next_message_seq)
    # 可以并入对方当前回合，只由 route_message 设置。
    mergeable: bool = field(compare=False, default=False)
    # 消费者等锁期间已被并入，拿到锁后跳过。
    merged: bool = field(compare=False, default=False)
