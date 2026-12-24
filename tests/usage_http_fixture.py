"""Loopback OpenAI-compatible fixture for usage attempts.

The server listens on 127.0.0.1 only. It reads the model name and stream flag,
then discards the body. It does not log prompts, keys, or raw input.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_RESERVED_PORTS = {18020, 18220}
_MAX_BODY = 1024 * 1024
_DELAY_S = 1.0


def _usage(prompt: int, completion: int, cached: int | None = None, reasoning: int | None = None) -> dict:
    payload = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    if cached is not None:
        payload["prompt_tokens_details"] = {"cached_tokens": cached}
    if reasoning is not None:
        payload["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return payload


def _sse(events: list) -> bytes:
    parts = []
    for event in events:
        if event == "[DONE]":
            parts.append("data: [DONE]\n\n")
        else:
            parts.append("data: " + json.dumps(event, separators=(",", ":")) + "\n\n")
    return "".join(parts).encode()


def _chunk(text=None, finish=None, usage=None, tool_calls=None, reasoning=None, empty_choices=False) -> dict:
    usage_only = (
        usage is not None
        and text is None
        and finish is None
        and tool_calls is None
        and reasoning is None
    )
    if empty_choices or usage_only:
        choices = []
    else:
        delta = {}
        if text is not None:
            delta["role"] = "assistant"
            delta["content"] = text
        if reasoning is not None:
            delta["reasoning_content"] = reasoning
        if tool_calls is not None:
            delta["tool_calls"] = tool_calls
        choices = [{"index": 0, "delta": delta, "finish_reason": finish}]
    payload = {
        "id": "chatcmpl-local",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "local-fixture",
        "choices": choices,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def _completion(text: str, usage: dict) -> bytes:
    return json.dumps({
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "created": 1,
        "model": "local-fixture",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
        }],
        "usage": usage,
    }).encode()


def _error(status: int) -> tuple[int, bytes, str]:
    kind = "invalid_request_error" if status == 400 else "server_error"
    body = json.dumps({"error": {"message": "local fixture", "type": kind}}).encode()
    return status, body, "application/json"


def _text_stream(text: str, usage: dict) -> tuple[int, bytes, str]:
    body = _sse([
        _chunk(text=text),
        _chunk(finish="stop"),
        _chunk(usage=usage),
        "[DONE]",
    ])
    return 200, body, "text/event-stream"


def _body_for(mode: str, stream: bool, index: int) -> tuple[int, bytes, str]:
    if mode == "bad-sse":
        return 200, b"data: {not-json\n\n", "text/event-stream"
    if mode == "done":
        return 200, _sse(["[DONE]"]), "text/event-stream"
    if mode == "dup":
        usage = _usage(16956, 71, 4)
        body = _sse([
            _chunk(text="usage"),
            _chunk(usage=usage),
            _chunk(usage=usage),
            "[DONE]",
        ])
        return 200, body, "text/event-stream"
    if mode == "zero":
        return _text_stream("zero", _usage(0, 0, 0))
    if mode == "retry":
        if index == 0:
            return _error(500)
        return _text_stream("retried", _usage(5, 2))
    if mode == "compress-retry":
        # Requests in order: failed summary, streamed summary, main model.
        if index == 0:
            return _error(400)
        if index == 1:
            return _text_stream("<summary>local summary</summary>", _usage(11, 4))
        return _text_stream("after-summary", _usage(3, 1))
    if mode == "tools":
        if index == 0:
            body = _sse([
                _chunk(tool_calls=[{
                    "index": 0,
                    "id": "call_lookup",
                    "type": "function",
                    "function": {"name": "lookup_note", "arguments": ""},
                }]),
                _chunk(tool_calls=[{
                    "index": 0,
                    "function": {"arguments": "{\"name\":\"demo\"}"},
                }]),
                _chunk(finish="tool_calls"),
                _chunk(usage=_usage(7, 2)),
                "[DONE]",
            ])
            return 200, body, "text/event-stream"
        return _text_stream("after-tool", _usage(3, 1))
    if mode == "delay":
        if stream:
            return _text_stream("delayed", _usage(2, 1))
        return 200, _completion("delayed", _usage(2, 1)), "application/json"
    beta = _beta_body(mode, stream, index)
    if beta is not None:
        return beta
    return _text_stream("local-fixture", _usage(120, 30))


def _beta_body(mode: str, stream: bool, index: int):
    """Synthetic JSON/beta SSE. Token counts are local fixtures, not captured traffic."""
    if mode == "beta-tools" and index > 0:
        return _text_stream("after-tool", _usage(3, 1)) if stream else (
            200, _completion("after-tool", _usage(3, 1)), "application/json",
        )
    snapshot = _usage(11, 4, 1, reasoning=2)
    if mode == "beta-snapshot":
        events = [
            _chunk(reasoning="local-note"),
            _chunk(text='{"ok":true}'),
            _chunk(finish="stop", usage=snapshot),
            _chunk(usage=snapshot),
            _chunk(empty_choices=True),
            "[DONE]",
        ]
    elif mode == "beta-zero":
        events = [
            _chunk(text='{"ok":true}'),
            _chunk(finish="stop", usage=_usage(0, 0, 0, reasoning=0)),
            _chunk(empty_choices=True),
            "[DONE]",
        ]
    elif mode == "beta-blank":
        events = [
            _chunk(text='{"ok":true}'),
            _chunk(finish="stop"),
            _chunk(empty_choices=True),
            "[DONE]",
        ]
    elif mode == "beta-empty":
        events = [
            _chunk(text='{"ok":true}'),
            _chunk(finish="stop", usage={}),
            _chunk(empty_choices=True),
            "[DONE]",
        ]
    elif mode == "beta-partial":
        events = [
            _chunk(text='{"ok":true}'),
            _chunk(finish="stop", usage={"prompt_tokens": 9}),
            _chunk(empty_choices=True),
            "[DONE]",
        ]
    elif mode == "beta-illegal":
        events = [
            _chunk(text='{"ok":true}'),
            _chunk(finish="stop", usage={"prompt_tokens": "bad", "completion_tokens": 4}),
            _chunk(empty_choices=True),
            "[DONE]",
        ]
    elif mode == "beta-zero-after":
        events = [
            _chunk(reasoning="local-note"),
            _chunk(text='{"ok":true}'),
            _chunk(finish="stop", usage=snapshot),
            _chunk(usage=_usage(0, 0, 0, reasoning=0)),
            _chunk(empty_choices=True),
            "[DONE]",
        ]
    elif mode == "beta-tools":
        events = [
            _chunk(reasoning="local-note"),
            _chunk(tool_calls=[{
                "index": 0,
                "id": "call_lookup",
                "type": "function",
                "function": {"name": "lookup_note", "arguments": ""},
            }]),
            _chunk(tool_calls=[{
                "index": 0,
                "function": {"arguments": "{\"name\":\"demo\"}"},
            }]),
            _chunk(finish="tool_calls", usage=snapshot),
            _chunk(usage=snapshot),
            _chunk(empty_choices=True),
            "[DONE]",
        ]
    else:
        return None
    # Beta SDK snapshots concatenate repeated string fields, including role.
    # Real streaming fixtures must introduce the role once, not on every delta.
    first_delta = True
    for event in events:
        if not isinstance(event, dict):
            continue
        for choice in event.get("choices", []):
            delta = choice["delta"]
            if first_delta:
                delta["role"] = "assistant"
                first_delta = False
            else:
                delta.pop("role", None)
    return 200, _sse(events), "text/event-stream"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 5
    server_version = "local-usage-fixture"
    state = None

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length < 0 or length > _MAX_BODY:
            self._send(413, b"", "text/plain")
            return
        raw = self.rfile.read(length) if length else b""
        model = ""
        stream = False
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict):
            model = str(payload.get("model") or "")
            stream = bool(payload.get("stream"))
        del raw, payload
        mode = model[5:] if model.startswith("fake-") else "normal"
        state = self.state
        with state.lock:
            index = sum(1 for item in state.requests if item["mode"] == mode)
            state.requests.append({"mode": mode, "stream": stream})
        if mode == "delay":
            state.started.set()
            time.sleep(_DELAY_S)
        status, body, content_type = _body_for(mode, stream, index)
        self._send(status, body, content_type)

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return


class LocalUsageServer:
    """One loopback server shared by a test module."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.started = threading.Event()
        self.clients: list = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url = ""

    def start(self) -> None:
        handler = type("LocalUsageHandler", (_Handler,), {"state": self})
        httpd = None
        for _ in range(8):
            candidate = ThreadingHTTPServer(("127.0.0.1", 0), handler)
            port = candidate.server_address[1]
            if port not in _RESERVED_PORTS:
                httpd = candidate
                break
            candidate.server_close()
        if httpd is None:
            raise RuntimeError("loopback port stayed on a reserved audit port")
        httpd.timeout = 5
        self._httpd = httpd
        self.base_url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
        self._thread = threading.Thread(
            target=httpd.serve_forever,
            kwargs={"poll_interval": 0.02},
            name="local-usage-fixture",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        httpd = self._httpd
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2)
        self._httpd = None
        self._thread = None

    def reset(self) -> None:
        with self.lock:
            self.requests.clear()
        self.started.clear()

    def track(self, llm) -> None:
        self.clients.append(llm)

    async def close_clients(self) -> None:
        async_clients = {}
        sync_clients = {}
        for llm in self.clients:
            async_client = getattr(llm, "root_async_client", None)
            sync_client = getattr(llm, "root_client", None)
            raw_async = getattr(async_client, "_client", None)
            raw_sync = getattr(sync_client, "_client", None)
            if raw_async is not None:
                async_clients[id(raw_async)] = raw_async
            if raw_sync is not None:
                sync_clients[id(raw_sync)] = raw_sync
        for client in async_clients.values():
            await client.aclose()
        for client in sync_clients.values():
            client.close()
        self.clients.clear()

    def snapshot(self) -> list[dict]:
        with self.lock:
            return [dict(item) for item in self.requests]
