"""Responses parameter filtering against the installed SDK and a local server.

The HTTP listener binds 127.0.0.1 on a dynamic port and returns fixed
synthetic JSON or SSE. Retry sleeps in these tests use the harness interval
of 0.05 seconds, not the product schedule of 5/15/30 seconds.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import pytest
from langchain_core.messages import HumanMessage

from src.core.model_timeout import ModelInvocationTimeout
from src.core.provider_errors import (
    is_permanent_provider_error,
    present_session_error,
)
from tests.model_timeout_harness import (
    FIXED_TEXT,
    RESERVED_PORTS,
    RecordingMeter,
    aclose_model,
    assert_no_pending_tasks,
    bind_meter,
    build_llm,
    drive,
    exception_names,
    local_echo,
    visible_text,
)

OMITTED = ("presence_penalty", "frequency_penalty", "logit_bias")
SECRET_MARKERS = ("1.25", "0.37", "4242", "test-key", "http://", "127.0.0.1")


@pytest.fixture(autouse=True)
def isolated_meters():
    bind_meter()
    try:
        yield
    finally:
        bind_meter()


def _request_kwargs(*, converted: bool, completion_count: int | None) -> dict:
    params = {
        "thinking_enabled": False,
        "presence_penalty": 1.25,
        "temperature": 0.2,
        "top_p": 0.5,
    }
    kwargs = {
        "model_params": params,
        "frequency_penalty": 0.37,
        "extra_body": {
            "presence_penalty": 1.25,
            "vendor_extension": {"keep": True},
        },
        "model_kwargs": {"logit_bias": {4242: -3}},
    }
    if converted:
        params["reasoning_effort"] = "low"
        params["response_format"] = {"type": "json_object"}
        kwargs["max_tokens"] = 64
        kwargs["verbosity"] = "low"
    if completion_count is not None:
        kwargs["n"] = completion_count
    return kwargs


def _omission_records(caplog):
    return [
        record
        for record in caplog.records
        if record.name == "src.core.llm_client"
        and record.levelno >= logging.WARNING
        and record.getMessage().startswith("Responses API 忽略不支持的参数 ")
    ]


def _assert_omission_warnings(caplog, expected_names: list[str]) -> None:
    records = _omission_records(caplog)
    assert [record.args[0] for record in records] == expected_names
    for record in records:
        assert record.args == (
            record.args[0],
            "local:local-test",
        )
        message = record.getMessage()
        assert message == (
            f"Responses API 忽略不支持的参数 {record.args[0]}，model=local:local-test"
        )
        for marker in SECRET_MARKERS:
            assert marker not in message
        assert "vendor_extension" not in message


def _contains_key(value, name: str) -> bool:
    if isinstance(value, dict):
        return name in value or any(
            _contains_key(item, name) for item in value.values()
        )
    if isinstance(value, list):
        return any(_contains_key(item, name) for item in value)
    return False


def _assert_body_omits_unsupported(body: dict) -> None:
    encoded = json.dumps(body, ensure_ascii=False)
    for name in OMITTED:
        assert not _contains_key(body, name)
        assert name not in encoded
    for marker in ("1.25", "0.37", "4242", "test-key"):
        assert marker not in encoded
    assert body["model"] == "local-test"
    assert body["vendor_extension"] == {"keep": True}


def _message_output() -> dict:
    return {
        "id": "msg_local_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [
            {
                "type": "output_text",
                "text": FIXED_TEXT,
                "annotations": [],
            }
        ],
    }


def _response_document(output: list[dict], *, tools: list[dict] | None = None) -> dict:
    return {
        "id": "resp_local_1",
        "created_at": 1,
        "model": "local-test",
        "object": "response",
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto" if tools else "none",
        "tools": tools or [],
        "status": "completed",
        "usage": {
            "input_tokens": 3,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 4,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 7,
        },
    }


def _function_call(*, arguments: str, status: str) -> dict:
    return {
        "type": "function_call",
        "id": "fc_local",
        "call_id": "call_local_echo",
        "name": "local_echo",
        "arguments": arguments,
        "status": status,
    }


def _events(mode: str) -> list[dict]:
    if mode == "text-delta":
        return [
            {
                "type": "response.output_text.delta",
                "content_index": 0,
                "delta": FIXED_TEXT,
                "item_id": "msg_local_1",
                "logprobs": [],
                "output_index": 0,
                "sequence_number": 1,
            }
        ]
    if mode == "sse":
        events = _events("text-delta")
        events.append(
            {
                "type": "response.completed",
                "sequence_number": 2,
                "response": _response_document([_message_output()]),
            }
        )
        return events
    arguments = json.dumps({"text": FIXED_TEXT}, ensure_ascii=False)
    tool = {
        "type": "function",
        "name": "local_echo",
        "description": "Return the supplied local test text.",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
        },
    }
    return [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "sequence_number": 1,
            "item": _function_call(arguments="", status="in_progress"),
        },
        {
            "type": "response.function_call_arguments.delta",
            "delta": arguments,
            "item_id": "fc_local",
            "output_index": 0,
            "sequence_number": 2,
        },
        {
            "type": "response.completed",
            "sequence_number": 3,
            "response": _response_document(
                [_function_call(arguments=arguments, status="completed")],
                tools=[tool],
            ),
        },
    ]


def _encode_sse(events: list[dict]) -> bytes:
    parts = []
    for event in events:
        data = json.dumps(event, ensure_ascii=False)
        parts.append(f"event: {event['type']}\ndata: {data}\n\n")
    return "".join(parts).encode("utf-8")


class ResponsesHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        raw = self.rfile.read(length) if length else b""
        body = json.loads(raw.decode("utf-8")) if raw else {}
        self.server.paths.append(urlsplit(self.path).path)
        self.server.bodies.append(body)
        mode = self.server.mode
        if mode == "hang":
            self._hold()
            return
        if mode == "500":
            self._send_bytes(
                500,
                "application/json",
                b'{"error":{"message":"synthetic local failure","type":"server_error"}}',
            )
            return
        if mode == "json":
            self._send_bytes(
                200,
                "application/json",
                json.dumps(
                    _response_document([_message_output()]),
                    ensure_ascii=False,
                ).encode("utf-8"),
            )
            return
        if mode == "stall":
            self._start_chunked("text/event-stream")
            payload = _encode_sse(_events("text-delta"))
            self.wfile.write(f"{len(payload):X}\r\n".encode("ascii"))
            self.wfile.write(payload)
            self.wfile.write(b"\r\n")
            self.wfile.flush()
            self._hold()
            return
        event_mode = "tool" if mode == "tool" else "sse"
        self._send_bytes(200, "text/event-stream", _encode_sse(_events(event_mode)))

    def _send_bytes(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()

    def _start_chunked(self, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.wfile.flush()

    def _hold(self) -> None:
        deadline = time.monotonic() + 8
        self.connection.settimeout(0.2)
        try:
            while time.monotonic() < deadline:
                try:
                    data = self.connection.recv(1)
                except socket.timeout:
                    continue
                if not data:
                    self.server.closed_early += 1
                    return
        except OSError:
            self.server.closed_early += 1

    def log_message(self, _format, *_args):
        return


class LocalResponses:
    def __init__(self, mode: str):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), ResponsesHandler)
        self.httpd.daemon_threads = True
        self.httpd.mode = mode
        self.httpd.paths = []
        self.httpd.bodies = []
        self.httpd.closed_early = 0
        host, port = self.httpd.server_address[:2]
        if host != "127.0.0.1" or port in RESERVED_PORTS:
            self.httpd.server_close()
            raise AssertionError(f"{host}:{port}")
        self.base = f"http://127.0.0.1:{port}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)

    @property
    def paths(self) -> list[str]:
        return self.httpd.paths

    @property
    def bodies(self) -> list[dict]:
        return self.httpd.bodies

    @property
    def closed_early(self) -> int:
        return self.httpd.closed_early


def _assert_responses_routes(server: LocalResponses, count: int) -> None:
    assert len(server.paths) == count
    assert all(path.rstrip("/").endswith("/responses") for path in server.paths)
    assert len(server.bodies) == count
    for body in server.bodies:
        _assert_body_omits_unsupported(body)


def test_responses_payload_drops_unsupported_fields_and_keeps_conversions(
    tmp_path, monkeypatch, caplog
):
    with caplog.at_level(logging.WARNING, logger="src.core.llm_client"):
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind="responses",
            base_url="http://127.0.0.1:9/v1",
            streaming=False,
            provider_retries_enabled=False,
            **_request_kwargs(converted=True, completion_count=2),
        )
    try:
        assert llm.use_responses_api is True
        assert llm.presence_penalty is None
        assert llm.frequency_penalty is None
        assert llm.logit_bias is None
        assert llm.n == 2
        assert llm.extra_body == {"vendor_extension": {"keep": True}}
        assert "logit_bias" not in llm.model_kwargs
        assert llm.model_kwargs["response_format"] == {"type": "json_object"}
        payload = llm._get_request_payload(
            [HumanMessage(content="local payload check")]
        )
    finally:
        asyncio.run(aclose_model(llm))

    _assert_omission_warnings(
        caplog,
        [
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "presence_penalty",
        ],
    )
    for name in OMITTED:
        assert name not in payload
        assert name not in payload.get("extra_body", {})
    assert payload["model"] == "local-test"
    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 0.5
    assert payload["reasoning"] == {"effort": "low"}
    assert payload["max_output_tokens"] == 64
    assert payload["text"] == {
        "format": {"type": "json_object"},
        "verbosity": "low",
    }
    assert payload["n"] == 2
    assert payload["extra_body"] == {"vendor_extension": {"keep": True}}
    assert "reasoning_effort" not in payload
    assert "response_format" not in payload
    assert "max_tokens" not in payload


def test_chat_completions_keeps_presence_frequency_and_logit_bias(
    tmp_path, monkeypatch, caplog
):
    with caplog.at_level(logging.WARNING, logger="src.core.llm_client"):
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind="openai",
            base_url="http://127.0.0.1:9/v1",
            streaming=False,
            provider_retries_enabled=False,
            **_request_kwargs(converted=True, completion_count=2),
        )
    try:
        assert llm.use_responses_api is not True
        assert llm.presence_penalty == 1.25
        assert llm.frequency_penalty == 0.37
        assert llm.extra_body["presence_penalty"] == 1.25
        assert llm.extra_body["vendor_extension"] == {"keep": True}
        payload = llm._get_request_payload(
            [HumanMessage(content="local payload check")]
        )
    finally:
        asyncio.run(aclose_model(llm))

    assert _omission_records(caplog) == []
    assert payload["presence_penalty"] == 1.25
    assert payload["frequency_penalty"] == 0.37
    assert payload["logit_bias"] == {4242: -3}
    assert payload["extra_body"]["presence_penalty"] == 1.25
    assert payload["n"] == 2
    assert payload["max_completion_tokens"] == 64
    assert "max_tokens" not in payload


def test_shared_nested_dicts_stay_intact_for_later_chat_completions(
    tmp_path, monkeypatch, caplog
):
    """The same nested dicts build Responses first and Chat Completions second.

    ChatOpenAI moves explicit fields such as logit_bias out of model_kwargs
    while it is constructed. The equality check for that dict therefore happens
    after Responses and before Chat Completions. extra_body is not rewritten by
    that constructor, so it must still match after both creates.
    """
    extra_body = {
        "presence_penalty": 1.25,
        "frequency_penalty": 0.37,
        "logit_bias": {4242: -3},
        "vendor_extension": {"keep": True},
    }
    model_kwargs = {
        "logit_bias": {4242: -3},
        "vendor_note": "keep",
    }
    original_extra = copy.deepcopy(extra_body)
    original_model_kwargs = copy.deepcopy(model_kwargs)
    shared = {
        "frequency_penalty": 0.37,
        "extra_body": extra_body,
        "model_kwargs": model_kwargs,
        "model_params": {
            "thinking_enabled": False,
            "presence_penalty": 1.25,
            "temperature": 0.2,
            "top_p": 0.5,
        },
    }

    with caplog.at_level(logging.WARNING, logger="src.core.llm_client"):
        responses = build_llm(
            tmp_path,
            monkeypatch,
            kind="responses",
            base_url="http://127.0.0.1:9/v1",
            streaming=False,
            provider_retries_enabled=False,
            **shared,
        )
    try:
        assert responses.use_responses_api is True
        assert responses.presence_penalty is None
        assert responses.frequency_penalty is None
        assert responses.extra_body == {"vendor_extension": {"keep": True}}
        assert responses.extra_body is not extra_body
        assert responses.model_kwargs == {"vendor_note": "keep"}
        assert responses.model_kwargs is not model_kwargs
        assert extra_body == original_extra
        assert model_kwargs == original_model_kwargs
    finally:
        asyncio.run(aclose_model(responses))

    _assert_omission_warnings(
        caplog,
        [
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
        ],
    )
    caplog.clear()

    with caplog.at_level(logging.WARNING, logger="src.core.llm_client"):
        chat = build_llm(
            tmp_path,
            monkeypatch,
            kind="openai",
            base_url="http://127.0.0.1:9/v1",
            streaming=False,
            provider_retries_enabled=False,
            **shared,
        )
    try:
        assert chat.use_responses_api is not True
        assert extra_body == original_extra
        assert model_kwargs["vendor_note"] == "keep"
        payload = chat._get_request_payload(
            [HumanMessage(content="local payload check")]
        )
    finally:
        asyncio.run(aclose_model(chat))

    assert _omission_records(caplog) == []
    assert extra_body == original_extra
    assert payload["presence_penalty"] == 1.25
    assert payload["frequency_penalty"] == 0.37
    assert payload["logit_bias"] == {4242: -3}
    assert payload["extra_body"]["presence_penalty"] == 1.25
    assert payload["extra_body"]["frequency_penalty"] == 0.37
    assert payload["extra_body"]["logit_bias"] == {4242: -3}
    assert payload["extra_body"]["vendor_extension"] == {"keep": True}


@pytest.mark.parametrize(
    ("mode", "method"),
    [("json", "ainvoke"), ("sse", "astream")],
)
def test_responses_success_omits_unsupported_fields(
    tmp_path, monkeypatch, caplog, mode, method
):
    async def scenario(server: LocalResponses):
        meter = RecordingMeter()
        bind_meter(meter)
        with caplog.at_level(logging.WARNING, logger="src.core.llm_client"):
            llm = build_llm(
                tmp_path,
                monkeypatch,
                kind="responses",
                base_url=server.base,
                streaming=method == "astream",
                **_request_kwargs(converted=True, completion_count=None),
            )
        assert llm.presence_penalty is None
        assert llm.frequency_penalty is None
        assert llm.logit_bias is None
        try:
            chunks = await drive(llm, method)
        finally:
            await aclose_model(llm)
        assert FIXED_TEXT in visible_text(chunks)
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "completed"
        assert_no_pending_tasks()

    with LocalResponses(mode) as server:
        asyncio.run(scenario(server))
    _assert_responses_routes(server, 1)
    body = server.bodies[0]
    assert body["stream"] is (method == "astream")
    assert body["max_output_tokens"] == 64
    assert body["reasoning"] == {"effort": "low"}
    assert body["temperature"] == 0.2
    assert body["top_p"] == 0.5
    assert body["text"] == {
        "format": {"type": "json_object"},
        "verbosity": "low",
    }
    assert "n" not in body
    _assert_omission_warnings(
        caplog,
        [
            "presence_penalty",
            "frequency_penalty",
            "logit_bias",
            "presence_penalty",
        ],
    )


def test_responses_tool_sse_returns_local_echo(tmp_path, monkeypatch):
    async def scenario(server: LocalResponses):
        meter = RecordingMeter()
        bind_meter(meter)
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind="responses",
            base_url=server.base,
            streaming=True,
            **_request_kwargs(converted=False, completion_count=None),
        )
        bound = llm.bind_tools([local_echo])
        chunks = []
        try:
            stream = bound.astream("local tool check")
            try:
                async for chunk in stream:
                    chunks.append(chunk)
            finally:
                await stream.aclose()
        finally:
            await aclose_model(bound)
        names = []
        arguments = []
        for chunk in chunks:
            for call in getattr(chunk, "tool_call_chunks", None) or []:
                name = call["name"] if isinstance(call, dict) else call.name
                args = call["args"] if isinstance(call, dict) else call.args
                if name:
                    names.append(name)
                if args:
                    arguments.append(args)
        assert names == ["local_echo"]
        assert FIXED_TEXT in "".join(arguments)
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "completed"
        assert_no_pending_tasks()

    with LocalResponses("tool") as server:
        asyncio.run(scenario(server))
    _assert_responses_routes(server, 1)
    assert server.bodies[0]["stream"] is True
    encoded = json.dumps(server.bodies[0], ensure_ascii=False)
    assert "local_echo" in encoded


@pytest.mark.parametrize("method", ["ainvoke", "astream"])
def test_responses_http_500_retries_without_overall_timeout(
    tmp_path, monkeypatch, method
):
    async def scenario(server: LocalResponses):
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "5")
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "20")
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind="responses",
            base_url=server.base,
            streaming=method == "astream",
            **_request_kwargs(converted=False, completion_count=None),
        )
        started = time.monotonic()
        try:
            with pytest.raises(Exception) as caught:
                await drive(llm, method)
        finally:
            await aclose_model(llm)
        elapsed = time.monotonic() - started
        assert "ModelInvocationTimeout" not in exception_names(caught.value)
        assert len(meter.reports) == 4
        assert {item.status for item in meter.reports} == {"failed"}
        assert_no_pending_tasks()
        return elapsed

    with LocalResponses("500") as server:
        elapsed = asyncio.run(scenario(server))
    _assert_responses_routes(server, 4)
    assert elapsed < 3


def test_responses_overall_hang_aborts_once(tmp_path, monkeypatch):
    async def scenario(server: LocalResponses):
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_CONNECT_TIMEOUT_SECONDS", "2")
        monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "8")
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "0.45")
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind="responses",
            base_url=server.base,
            streaming=False,
            **_request_kwargs(converted=False, completion_count=None),
        )
        assert llm.presence_penalty is None
        started = time.monotonic()
        try:
            with pytest.raises(ModelInvocationTimeout) as caught:
                await drive(llm, "ainvoke")
        finally:
            await aclose_model(llm)
        elapsed = time.monotonic() - started
        assert caught.value.llm_retry_suppressed is True
        assert is_permanent_provider_error(caught.value) is False
        assert present_session_error(caught.value).code == "service_unavailable"
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "failed"
        assert_no_pending_tasks()
        return elapsed

    with LocalResponses("hang") as server:
        elapsed = asyncio.run(scenario(server))
    _assert_responses_routes(server, 1)
    assert server.closed_early == 1
    # Proves the 0.45 s overall limit ended the call, not the 8 s no-data limit or server hold.
    assert elapsed < 4


def test_responses_stall_after_text_does_not_retry(tmp_path, monkeypatch):
    async def scenario(server: LocalResponses):
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "0.4")
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "15")
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind="responses",
            base_url=server.base,
            streaming=True,
            **_request_kwargs(converted=False, completion_count=None),
        )
        chunks = []
        started = time.monotonic()
        try:
            with pytest.raises(Exception) as caught:
                stream = llm.astream("local stall check")
                try:
                    async for chunk in stream:
                        chunks.append(chunk)
                finally:
                    await stream.aclose()
        finally:
            await aclose_model(llm)
        elapsed = time.monotonic() - started
        assert FIXED_TEXT in visible_text(chunks)
        assert caught.value.llm_retry_suppressed is True
        assert "ModelInvocationTimeout" not in exception_names(caught.value)
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "failed"
        assert_no_pending_tasks()
        return elapsed

    with LocalResponses("stall") as server:
        elapsed = asyncio.run(scenario(server))
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and server.closed_early < 1:
        time.sleep(0.05)
    _assert_responses_routes(server, 1)
    assert server.bodies[0]["stream"] is True
    assert server.closed_early == 1
    assert elapsed < 3
