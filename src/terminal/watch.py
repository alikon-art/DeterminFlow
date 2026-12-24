"""Bounded output delivery for one WebSocket viewer."""
from __future__ import annotations

import asyncio
from base64 import b64encode
from collections import deque
from collections.abc import Callable, Iterator

from src.terminal.protocol import OutputRing, snapshot

_FRAME_SIZE = 48 * 1024
_QUEUE_BYTES = 1024 * 1024
_QUEUE_FRAMES = 256


def _frame(kind: str, data: bytes, offset: int, **extra) -> dict:
    return {"type": kind, "data": b64encode(data).decode("ascii"), "offset": offset, **extra}


def _replay(kind: str, data: bytes, cutoff: int) -> Iterator[dict]:
    start = cutoff - len(data)
    for offset in range(0, len(data) or (kind == "snapshot"), _FRAME_SIZE):
        chunk = data[offset:offset + _FRAME_SIZE]
        extra = {"reset": offset == 0} if kind == "snapshot" else {}
        yield _frame(kind, chunk, start + offset + len(chunk), **extra)


class Watcher:
    def __init__(self, ring: OutputRing[bytes], since: int | None,
                 status: Callable[[], dict], redraw: Callable[[], None]):
        self._ring = ring
        self._status = status
        self._redraw = redraw
        self._queue: deque[tuple[dict | bytes, int]] = deque()
        self._size = 0
        self._changed = asyncio.Event()
        self._resync = False
        self._latest: dict[str, dict] = {}
        self._replaying_snapshot = since is None or not ring.start <= since <= ring.end
        self._replay = self._capture(None if self._replaying_snapshot else since)
        self.notify(status())

    def _capture(self, since: int | None) -> Iterator[dict]:
        cutoff = self._ring.end
        if since is None:
            return _replay("snapshot", snapshot(self._ring), cutoff)
        return _replay("output", self._ring.read(since), cutoff)

    def _enqueue(self, data: dict | bytes, offset: int = 0) -> None:
        size = len(data) if isinstance(data, bytes) else 0
        if not self._resync and (
            self._size + size > _QUEUE_BYTES or len(self._queue) >= _QUEUE_FRAMES
        ):
            self._resync = True
            self._latest = {item["type"]: item for item, _ in self._queue if isinstance(item, dict)}
            self._queue.clear()
            self._size = 0
        if not self._resync:
            self._queue.append((data, offset))
            self._size += size
        elif isinstance(data, dict):
            self._latest[data["type"]] = data
        self._changed.set()

    def output(self, data: bytes, offset: int) -> None:
        self._enqueue(data, offset)

    def notify(self, frame: dict) -> None:
        self._enqueue(frame)

    async def next(self) -> dict:
        while True:
            if (frame := next(self._replay, None)) is not None:
                return frame
            if self._replaying_snapshot:
                self._replaying_snapshot = False
                self._redraw()
            if self._resync:
                self._resync = False
                self._replaying_snapshot = True
                self._replay = self._capture(None)
                status = self._status()
                generation = status["terminal"]["generation"]
                self._queue.extend(
                    (frame, 0) for frame in self._latest.values()
                    if frame["type"] != "status" and frame.get("generation", generation) == generation
                )
                self._latest.clear()
                return status
            if self._queue:
                item, offset = self._queue.popleft()
                if isinstance(item, bytes):
                    self._size -= len(item)
                    return _frame("output", item, offset)
                return item
            self._changed.clear()
            await self._changed.wait()
