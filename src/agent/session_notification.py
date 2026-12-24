"""把会话通知分发给每个订阅连接。"""
import asyncio
import logging

logger = logging.getLogger("src.agent.session_manager")


class NotificationBroadcaster:
    """通知广播器：将通知 fan-out 到所有订阅者。

    每个 Events WS 各自消费通知，避免多个连接竞争同一队列。
    """

    def __init__(self):
        self._subscribers: set[asyncio.Queue] = set()

    def subscribe(self) -> asyncio.Queue:
        """注册一个新订阅者，返回其专属队列。"""
        q: asyncio.Queue = asyncio.Queue()
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        """取消订阅。"""
        self._subscribers.discard(q)

    async def put(self, notification: dict):
        """广播通知到所有订阅者。"""
        for q in self._subscribers:
            try:
                q.put_nowait(notification)
            except asyncio.QueueFull:
                logger.warning("通知队列已满，丢弃通知")
