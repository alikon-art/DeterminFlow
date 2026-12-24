"""Incremental VT control framing and bounded terminal output."""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Generic, TypeVar
from urllib.parse import unquote, urlsplit

_ESCAPE = b"\x1b"
_TEXT_END = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_STRING_END = re.compile(rb"[\x07\x1b\x18\x1a]")
_CSI_END = re.compile(rb"[\x18\x1a\x40-\x7e]")
_ESCAPE_END = re.compile(rb"[\x18\x1a\x30-\x7e]")
_CONTROL_LIMIT = 4096


@dataclass(frozen=True)
class Control:
    kind: str
    value: str = ""


def _osc(data: bytes) -> Control | None:
    body = data[2:-1] if data.endswith(b"\x07") else data[2:-2]
    code, _, value = body.decode("utf-8", "replace").partition(";")
    if code == "133":
        marker, _, argument = value.partition(";")
        if marker in {"A", "B", "C"}:
            return Control(marker)
        if marker == "D" and re.fullmatch(r"[0-9]{1,3}", argument):
            return Control("D", argument)
    if code == "7" and value.startswith("file://"):
        try:
            uri = urlsplit(value)
        except ValueError:
            return None
        if uri.path.startswith("/"):
            return Control("cwd", unquote(uri.path))
    if code == "633":
        if value == "DF;ready":
            return Control("ready")
        if value.startswith("DF;command;"):
            return Control("command", value.removeprefix("DF;command;"))
    if code in {"0", "2"}:
        return Control("title", value)
    return None


class OutputParser:
    """Recognize OSC across reads, passing other controls through byte-for-byte.

    Long or unterminated controls are streamed without retaining their contents.
    Tokens also identify safe newline positions for recovery after ring overflow.
    """

    def __init__(self) -> None:
        self._kind = ""
        self._pending = bytearray()
        self._overflow = False
        self._string_escape = False

    def feed(self, data: bytes):
        offset = 0
        while offset < len(data):
            if not self._kind:
                special = _TEXT_END.search(data, offset)
                end = special.start() if special else len(data)
                if end > offset:
                    yield "text", data[offset:end], None
                offset = end
                if special is None:
                    break
                if data[offset:offset + 1] != _ESCAPE:
                    yield "c0", data[offset:offset + 1], None
                    offset += 1
                    continue
                self._pending.extend(_ESCAPE)
                self._kind = "prefix"
                offset += 1
                continue

            if self._kind == "prefix":
                prefix = data[offset:offset + 1]
                self._kind = {
                    b"]": "osc", b"P": "string", b"X": "string",
                    b"^": "string", b"_": "string", b"[": "csi",
                }.get(prefix, "escape")
                if self._kind != "escape":
                    self._pending.extend(prefix)
                    offset += 1
                    continue

            end, complete = self._control_end(data, offset)
            chunk = data[offset:end]
            offset = end
            if self._overflow:
                yield "opaque", chunk, None
            elif len(self._pending) + len(chunk) > _CONTROL_LIMIT:
                yield "opaque", bytes(self._pending) + chunk, None
                self._pending.clear()
                self._overflow = True
            else:
                self._pending.extend(chunk)
                if complete:
                    token = bytes(self._pending)
                    mark = _osc(token) if self._kind == "osc" and token.endswith((b"\x07", b"\x1b\\")) else None
                    yield self._kind, token, mark
            if complete:
                self._reset()

    def _control_end(self, data: bytes, offset: int) -> tuple[int, bool]:
        if self._kind not in {"osc", "string"}:
            pattern = _CSI_END if self._kind == "csi" else _ESCAPE_END
            match = pattern.search(data, offset)
            return (match.end(), True) if match else (len(data), False)
        while offset < len(data):
            if self._string_escape:
                self._string_escape = False
                if data[offset] == ord("\\"):
                    return offset + 1, True
            match = _STRING_END.search(data, offset)
            if not match:
                break
            offset = match.end()
            char = data[offset - 1]
            if char in (0x18, 0x1A) or (char == 0x07 and self._kind == "osc"):
                return offset, True
            self._string_escape = char == 0x1B
        return len(data), False

    def flush(self) -> bytes:
        data = bytes(self._pending)
        self._reset()
        return data

    def _reset(self) -> None:
        self._kind = ""
        self._pending.clear()
        self._overflow = self._string_escape = False


T = TypeVar("T", str, bytes)


class OutputRing(Generic[T]):
    def __init__(self, limit: int, empty: T):
        self.limit = limit
        self.end = 0
        self.start = 0
        self._pieces: deque[tuple[T, bool]] = deque()
        self._empty = empty

    def append(self, data: T, *, plain: bool = True) -> None:
        if not data:
            return
        self.end += len(data)
        self._pieces.append((data, plain))
        trim = max(0, self.end - self.limit - self.start)
        self.start += trim
        while trim:
            head, plain = self._pieces.popleft()
            if len(head) > trim:
                self._pieces.appendleft((head[trim:], plain))
                break
            trim -= len(head)

    def read(self, offset: int) -> T:
        if not self.start <= offset <= self.end:
            raise ValueError("Offset outside output window")
        skip = offset - self.start
        pieces = []
        for data, _ in self._pieces:
            if skip < len(data):
                pieces.append(data[skip:])
                skip = 0
            else:
                skip -= len(data)
        return self._empty.join(pieces)


def snapshot(ring: OutputRing[bytes]) -> bytes:
    if not ring.start:
        return ring.read(0)
    offset = ring.start
    first_plain = None
    for data, plain in ring._pieces:
        if plain:
            if first_plain is None:
                first_plain = offset
            newline = data.find(b"\n")
            if newline >= 0:
                return ring.read(offset + newline + 1)
        offset += len(data)
    if first_plain is None:
        return b""
    data = ring.read(first_plain)
    start = 0
    while start < len(data) and 0x80 <= data[start] <= 0xBF:
        start += 1
    return data[start:]
