"""In-repo loopback fake model server for the invocation-timeout tests.

The harness loads this file by default. It binds 127.0.0.1 only, speaks the
fixed chat-completions and messages shapes those tests already assert, and
does not read a credential, store a prompt, or call an upstream.
"""

from __future__ import annotations

import json
import select
import socket
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

HOST = "127.0.0.1"
DENIED_PORTS = frozenset({5432, 18020, 18220})
MAX_BODY_BYTES = 1024 * 1024
MAX_RECENT = 200
MAX_DELAY_SECONDS = 120.0
FIXED_TEXT = "本地假模型测试正文"
TOOL_NAME = "lookup_note"
TOOL_ARGUMENTS = '{"name":"demo"}'
MODES = frozenset({
    "normal",
    "tools",
    "silent",
    "first-delay",
    "stall",
    "half-cut",
    "500",
})


class RequestRejected(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def validate_listen(host: str, port: int) -> None:
    if host != HOST:
        raise ValueError("fake model server only listens on 127.0.0.1")
    if isinstance(port, bool) or not isinstance(port, int):
        raise ValueError("port must be an integer")
    if port < 0 or port > 65535:
        raise ValueError("port is outside 0..65535")
    if port in DENIED_PORTS:
        raise ValueError(f"port {port} is reserved")


def _seconds(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestRejected(400, f"{name} must be a number")
    number = float(value)
    if number < 0 or number > MAX_DELAY_SECONDS:
        raise RequestRejected(400, f"{name} must be between 0 and {MAX_DELAY_SECONDS:g}")
    return number


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self._serial = 0
        self.default_mode = "normal"
        self.first_chunk_delay_s = 0.0
        self.inter_chunk_stall_s = 0.0
        self.silent_hold_s = 0.0
        self.recent: deque[dict[str, Any]] = deque(maxlen=MAX_RECENT)

    def settings(self) -> dict[str, Any]:
        with self.lock:
            return {
                "default_mode": self.default_mode,
                "first_chunk_delay_s": self.first_chunk_delay_s,
                "inter_chunk_stall_s": self.inter_chunk_stall_s,
                "silent_hold_s": self.silent_hold_s,
            }

    def apply_control(self, document: dict[str, Any]) -> dict[str, Any]:
        default_mode = document.get("default_mode", None)
        if "default_mode" in document and default_mode not in MODES:
            raise RequestRejected(400, "unknown default_mode")
        delays = {
            name: _seconds(document[name], name)
            for name in ("first_chunk_delay_s", "inter_chunk_stall_s", "silent_hold_s")
            if name in document
        }
        with self.lock:
            if "default_mode" in document:
                self.default_mode = default_mode
            for name, value in delays.items():
                setattr(self, name, value)
            mode = self.default_mode
            timing = (
                self.first_chunk_delay_s,
                self.inter_chunk_stall_s,
                self.silent_hold_s,
            )
            self._serial += 1
            local_id = f"{self._serial:08d}"
        return {
            "default_mode": mode,
            "first_chunk_delay_s": timing[0],
            "inter_chunk_stall_s": timing[1],
            "silent_hold_s": timing[2],
            "local_id": local_id,
        }

    def next_ids(self) -> tuple[str, str, str, str, float, float, float]:
        with self.lock:
            self._serial += 1
            local_id = f"{self._serial:08d}"
            return (
                self.default_mode,
                local_id,
                f"chatcmpl-local-{local_id}",
                f"msg_local_{local_id}",
                self.first_chunk_delay_s,
                self.inter_chunk_stall_s,
                self.silent_hold_s,
            )

    def record(self, item: dict[str, Any]) -> None:
        with self.lock:
            self.recent.append(item)

    def stats(self) -> dict[str, Any]:
        with self.lock:
            recent = list(self.recent)
        return {
            "bind": HOST,
            "upstream": False,
            "stores_prompt": False,
            "stores_authorization": False,
            "recent": recent,
        }


def _dumps(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def hold_connection(conn: socket.socket, seconds: float) -> None:
    """Wait without writing. Return early when the client closes."""
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        try:
            readable, _, _ = select.select([conn], [], [], min(0.05, remaining))
        except (OSError, ValueError):
            return
        if not readable:
            continue
        try:
            peeked = conn.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        except BlockingIOError:
            continue
        except OSError:
            return
        if peeked == b"":
            return
        time.sleep(min(0.05, remaining))


def _sleep_unless_closed(conn: socket.socket, seconds: float) -> bool:
    if seconds <= 0:
        return True
    before = time.monotonic()
    hold_connection(conn, seconds)
    return time.monotonic() - before >= seconds - 0.02


def _protocol(path: str) -> str | None:
    if path in {"/v1/chat/completions", "/chat/completions"}:
        return "openai"
    if path in {"/v1/messages", "/messages"}:
        return "anthropic"
    return None


def _error_document(protocol: str) -> dict[str, Any]:
    if protocol == "anthropic":
        return {
            "type": "error",
            "error": {"type": "api_error", "message": "local fake test response"},
        }
    return {
        "error": {
            "message": "local fake test response",
            "type": "server_error",
            "code": "fake_500",
        },
    }


def _openai_chunk(completion_id: str, choices: list[dict[str, Any]], usage: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "local-test",
        "choices": choices,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def _usage() -> dict[str, int]:
    return {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16}


def _openai_events(mode: str, completion_id: str) -> list[bytes]:
    if mode == "tools":
        frames = [
            _openai_chunk(completion_id, [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "tool_calls": [{
                        "index": 0,
                        "id": "call_fake_1",
                        "type": "function",
                        "function": {"name": TOOL_NAME, "arguments": ""},
                    }],
                },
                "finish_reason": None,
            }]),
            _openai_chunk(completion_id, [{
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": TOOL_ARGUMENTS}}]},
                "finish_reason": None,
            }]),
            _openai_chunk(completion_id, [{
                "index": 0, "delta": {}, "finish_reason": "tool_calls",
            }]),
        ]
    else:
        frames = [
            _openai_chunk(completion_id, [{
                "index": 0,
                "delta": {"role": "assistant", "content": FIXED_TEXT},
                "finish_reason": None,
            }]),
            _openai_chunk(completion_id, [{
                "index": 0, "delta": {}, "finish_reason": "stop",
            }]),
        ]
    frames.append(_openai_chunk(completion_id, [], _usage()))
    return [_sse(frame) for frame in frames] + [_sse("[DONE]")]


def _anthropic_events(message_id: str) -> list[bytes]:
    frames = [
        ("message_start", {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": "local-test",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 0},
            },
        }),
        ("content_block_start", {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        }),
        ("content_block_delta", {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": FIXED_TEXT},
        }),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 4},
        }),
        ("message_stop", {"type": "message_stop"}),
    ]
    return [_sse(payload, name) for name, payload in frames]


def _openai_document(mode: str, completion_id: str) -> dict[str, Any]:
    if mode == "tools":
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_fake_1",
                "type": "function",
                "function": {"name": TOOL_NAME, "arguments": TOOL_ARGUMENTS},
            }],
        }
        finish = "tool_calls"
    else:
        message = {"role": "assistant", "content": FIXED_TEXT}
        finish = "stop"
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": 1700000000,
        "model": "local-test",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": _usage(),
    }


def _anthropic_document(message_id: str) -> dict[str, Any]:
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": "local-test",
        "content": [{"type": "text", "text": FIXED_TEXT}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 4},
    }


def _sse(payload: dict[str, Any] | str, event_name: str | None = None) -> bytes:
    if payload == "[DONE]":
        data = b"data: [DONE]\n\n"
    else:
        data = b"data: " + _dumps(payload) + b"\n\n"
    if event_name:
        return f"event: {event_name}\n".encode("ascii") + data
    return data


class ChunkWriter:
    def __init__(self, handler: BaseHTTPRequestHandler) -> None:
        self.handler = handler

    def headers(self, status: int, content_type: str, *, chunked: bool, length: int | None = None) -> None:
        handler = self.handler
        handler.send_response(status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Content-Encoding", "identity")
        handler.send_header("Connection", "close")
        if chunked:
            handler.send_header("Transfer-Encoding", "chunked")
        elif length is not None:
            handler.send_header("Content-Length", str(length))
        handler.end_headers()
        handler.wfile.flush()

    def chunk(self, data: bytes) -> None:
        if not data:
            return
        self.handler.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
        self.handler.wfile.write(data)
        self.handler.wfile.write(b"\r\n")
        self.handler.wfile.flush()

    def finish(self) -> None:
        self.handler.wfile.write(b"0\r\n\r\n")
        self.handler.wfile.flush()

    def abort(self) -> None:
        try:
            self.handler.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "fake-model-http/1"
    sys_version = ""

    def version_string(self) -> str:
        return self.server_version

    def log_message(self, format: str, *args: Any) -> None:
        return

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            return

    @property
    def state(self) -> State:
        return self.server.state  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        self.close_connection = True
        started = time.monotonic()
        path = urlsplit(self.path).path.rstrip("/") or "/"
        try:
            if self.client_address[0] != HOST:
                self._send_json(403, {"error": {"message": "loopback only"}})
                return
            if method == "GET" and path == "/__fake/stats":
                self._send_json(200, self.state.stats())
                return
            if method == "POST" and path == "/__fake/control":
                document = self._read_json()
                self._send_json(200, self.state.apply_control(document))
                return
            protocol = _protocol(path)
            if protocol is None or method != "POST":
                self._send_json(404, {"error": {"message": "not found"}})
                return
            self._model(protocol, started)
        except RequestRejected as rejected:
            self._send_json(rejected.status, {"error": {"message": rejected.message}})

    def _model(self, protocol: str, started: float) -> None:
        mode, local_id, completion_id, message_id, delay_s, stall_s, silent_s = self.state.next_ids()
        raw = self._read_body()
        try:
            document = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise RequestRejected(400, "invalid json") from exc
        finally:
            del raw
        stream = isinstance(document, dict) and document.get("stream") is True
        del document
        kind = "openai_chat" if protocol == "openai" else "anthropic_messages"
        http_status = 0
        try:
            http_status = self._emit(
                protocol,
                mode,
                stream,
                completion_id,
                message_id,
                delay_s,
                stall_s,
                silent_s,
            )
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            http_status = http_status or 0
        finally:
            self.state.record({
                "type": kind,
                "mode": mode,
                "stream": stream,
                "http_status": http_status,
                "request_id": None if mode == "silent" else f"fakereq-{local_id}",
                "duration_ms": int(max(0.0, (time.monotonic() - started) * 1000)),
            })

    def _emit(
        self,
        protocol: str,
        mode: str,
        stream: bool,
        completion_id: str,
        message_id: str,
        delay_s: float,
        stall_s: float,
        silent_s: float,
    ) -> int:
        if mode == "silent":
            hold_connection(self.connection, silent_s)
            return 0
        if mode == "500":
            self._send_json(500, _error_document(protocol))
            return 500
        delay = delay_s if mode == "first-delay" else 0.0
        stall = stall_s if mode == "stall" else 0.0
        cut = mode == "half-cut"
        if stream:
            pieces = (
                _openai_events(mode, completion_id)
                if protocol == "openai"
                else _anthropic_events(message_id)
            )
            self._write_stream(pieces, delay, stall, cut, protocol)
            return 200
        document = (
            _openai_document(mode, completion_id)
            if protocol == "openai"
            else _anthropic_document(message_id)
        )
        body = _dumps(document)
        writer = ChunkWriter(self)
        writer.headers(200, "application/json; charset=utf-8", chunked=True)
        if not _sleep_unless_closed(self.connection, delay):
            return 200
        if cut or stall:
            split = max(1, len(body) // 2)
            writer.chunk(body[:split])
            if cut:
                writer.abort()
                return 200
            if not _sleep_unless_closed(self.connection, stall):
                return 200
            writer.chunk(body[split:])
            writer.finish()
            return 200
        writer.chunk(body)
        writer.finish()
        return 200

    def _write_stream(
        self,
        pieces: list[bytes],
        delay: float,
        stall: float,
        cut: bool,
        protocol: str,
    ) -> None:
        writer = ChunkWriter(self)
        writer.headers(200, "text/event-stream; charset=utf-8", chunked=True)
        if not _sleep_unless_closed(self.connection, delay):
            return
        # OpenAI's first event already carries the text or tool name.
        # Anthropic carries the text delta on the third event.
        cut_after = 1 if protocol == "openai" else 3
        for index, piece in enumerate(pieces):
            if index == 1 and stall and not _sleep_unless_closed(self.connection, stall):
                return
            writer.chunk(piece)
            if cut and index + 1 >= cut_after:
                writer.abort()
                return
        writer.finish()

    def _read_json(self) -> dict[str, Any]:
        raw = self._read_body()
        try:
            document = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise RequestRejected(400, "invalid json") from exc
        finally:
            del raw
        if not isinstance(document, dict):
            raise RequestRejected(400, "invalid json")
        return document

    def _read_body(self) -> bytes:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise RequestRejected(411, "content length required")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise RequestRejected(400, "invalid content length") from exc
        if length < 0 or length > MAX_BODY_BYTES:
            raise RequestRejected(400, "invalid content length")
        if length == 0:
            return b""
        body = self.rfile.read(length)
        if len(body) != length:
            raise RequestRejected(400, "truncated body")
        return body

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = _dumps(payload)
        writer = ChunkWriter(self)
        writer.headers(
            status,
            "application/json; charset=utf-8",
            chunked=False,
            length=len(body),
        )
        self.wfile.write(body)
        self.wfile.flush()


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False
    state: State

    def server_bind(self) -> None:
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        super().server_bind()

    def process_request(self, request: socket.socket, client_address: Any) -> None:
        try:
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        super().process_request(request, client_address)


def bind_server(state: State, host: str = HOST, port: int = 0) -> LocalServer:
    validate_listen(host, port)
    if port == 0:
        last_error: OSError | None = None
        for _ in range(8):
            try:
                server = LocalServer((host, 0), FakeHandler)
            except OSError as exc:
                last_error = exc
                continue
            actual = server.server_address[1]
            if actual not in DENIED_PORTS and server.server_address[0] == HOST:
                server.state = state
                return server
            server.server_close()
        if last_error is not None:
            raise last_error
        raise RuntimeError("could not obtain a non-reserved loopback port")
    server = LocalServer((host, port), FakeHandler)
    if server.server_address[0] != HOST or server.server_address[1] in DENIED_PORTS:
        server.server_close()
        raise RuntimeError("server did not bind an allowed loopback port")
    server.state = state
    return server
