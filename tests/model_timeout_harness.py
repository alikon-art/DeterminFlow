"""Shared local fixtures for model invocation timeout tests.

The default fake HTTP server is tests/fake_model_http.py beside this file.
C04_FAKE_MODEL_SERVER may point at another local server file. Constructed
clients stay on 127.0.0.1. These helpers do not read a real models config, a
provider secret, or an external network.
"""


from __future__ import annotations

import asyncio
import gc
import importlib.util
import io
import json
import os
import sys
import threading
import time
import traceback
from types import AsyncGeneratorType, SimpleNamespace
import urllib.request

# macOS system proxy settings otherwise send loopback calls through a local
# proxy, which keeps the upstream socket open after the client aborts.
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import httpcore
from langchain_core.tools import tool

from src.core import model_call_metering as metering
from src.core.llm_client import (
    _wrap_llm_with_retry,
    create_llm,
)
from src.core.model_manager import ModelManager
from src.core.model_timeout import (
    MODEL_TIMEOUT_ATTR,
    ModelTimeoutBounds,
    wrap_llm_with_invocation_deadline,
)
from src.core.task_execution_budget import wrap_llm_with_execution_budget


@tool
def local_echo(text: str) -> str:
    """Return the supplied local test text."""
    return text


_DEFAULT_FAKE_SERVER = str(Path(__file__).resolve().with_name("fake_model_http.py"))
_FAKE_SERVER_OVERRIDE = os.environ.get("C04_FAKE_MODEL_SERVER")
FAKE_SERVER = _FAKE_SERVER_OVERRIDE if _FAKE_SERVER_OVERRIDE else _DEFAULT_FAKE_SERVER
FIXED_TEXT = "本地假模型测试正文"
RESERVED_PORTS = {5432, 18020, 18220}
MODEL_TYPES = {"openai_chat", "anthropic_messages"}
RESPONSE_BODY_FINALIZATION_TIMEOUT_SECONDS = 1.0


def record_timing(name: str, elapsed: float, limit: float) -> None:
    path = os.environ.get("C04_TIMEOUT_TIMING_FILE")
    if not path:
        return
    line = json.dumps(
        {
            "name": name,
            "elapsed_s": round(elapsed, 4),
            "configured_limit_s": limit,
        },
        ensure_ascii=False,
    )
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def assert_no_pending_tasks() -> None:
    current = asyncio.current_task()
    pending = [
        task for task in asyncio.all_tasks()
        if task is not current and not task.done()
    ]
    if not pending:
        return
    details = io.StringIO()
    for task in pending:
        task.print_stack(limit=8, file=details)
        # CPython's async-generator finalizer tasks otherwise show only
        # "async_generator_athrow without __name__" and have no Task stack.
        # Inspect the coroutine's direct referents, without scanning the heap
        # or changing task/async-generator scheduling or ownership.
        for referent in gc.get_referents(task.get_coro()):
            if isinstance(referent, AsyncGeneratorType):
                details.write(f"Async generator: {referent!r}\n")
                if referent.ag_frame is not None:
                    traceback.print_stack(referent.ag_frame, limit=8, file=details)
                if referent.ag_await is not None:
                    details.write(f"Async generator awaiting: {referent.ag_await!r}\n")
    assert pending == [], f"Pending asyncio tasks after model cleanup:\n{details.getvalue()}"


def exception_names(error: BaseException) -> list[str]:
    names = []
    current: BaseException | None = error
    seen: list[BaseException] = []
    while current is not None and current not in seen:
        seen.append(current)
        names.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    return names


def load_fake_server():
    cached = sys.modules.get("c04_readonly_fake_model_server")
    if cached is not None:
        return cached
    directory = os.path.dirname(FAKE_SERVER)
    if not os.path.isfile(FAKE_SERVER):
        pytest.fail(f"只读假模型不存在: {FAKE_SERVER}")
    sys_path = list(sys.path)
    sys.path.insert(0, directory)
    try:
        spec = importlib.util.spec_from_file_location(
            "c04_readonly_fake_model_server",
            FAKE_SERVER,
        )
        if spec is None or spec.loader is None:
            pytest.fail(f"无法加载只读假模型: {FAKE_SERVER}")
        module = importlib.util.module_from_spec(spec)
        # dataclasses consults sys.modules while the class body executes.
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(spec.name, None)
            raise
        return module
    finally:
        sys.path[:] = sys_path


class FakeServer:
    def __init__(self):
        module = load_fake_server()
        self.state = module.State()
        self.server = module.bind_server(self.state)
        host, port = self.server.server_address[:2]
        if host != "127.0.0.1" or port in RESERVED_PORTS:
            self.server.server_close()
            pytest.fail(f"假模型监听地址不正确: {host}:{port}")
        self.base = f"http://127.0.0.1:{port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        # Drain cyclic async generators left over by earlier test files on the
        # same xdist worker before asyncio.run installs its finalizer hook.
        for _ in range(3):
            gc.collect()
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.server.shutdown()
        self.server.server_close()

    def control(self, payload: dict) -> None:
        self._json("POST", "/__fake/control", payload)

    def stats(self) -> dict:
        return self._json("GET", "/__fake/stats", None)

    def model_requests(self) -> list[dict]:
        return [
            item for item in self.stats()["recent"]
            if item["type"] in MODEL_TYPES
        ]

    def wait_model_requests(self, count: int, seconds: float = 2.0) -> list[dict]:
        deadline = time.monotonic() + seconds
        found = self.model_requests()
        while len(found) < count and time.monotonic() < deadline:
            time.sleep(0.05)
            found = self.model_requests()
        return found

    def _json(self, method: str, path: str, payload: dict | None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        with urllib.request.urlopen(request, timeout=3) as response:
            return json.load(response)


def provider_document(kind: str, base_url: str, model: str) -> dict:
    if kind == "anthropic":
        return {
            "name": "local",
            "provider_type": "anthropic",
            "base_url": base_url,
            "api_key": "test-key",
            "models": [model],
            "hyperparameter_values": {},
        }
    provider = {
        "name": "local",
        "provider_type": "openai_compatible",
        "base_url": base_url,
        "api_key": "test-key",
        "models": [model],
        "hyperparameter_values": {},
    }
    if kind == "responses":
        provider["models_config"] = {model: {"provider_type": "openai"}}
    elif kind != "openai":
        raise AssertionError(kind)
    return provider


def install_manager(tmp_path: Path, monkeypatch, *, kind: str, base_url: str, model: str, retry: dict | None):
    path = tmp_path / "models_config.json"
    path.write_text(json.dumps({
        "default_params": {
            "thinking_enabled": False,
            "temperature": 0.2,
            "top_p": 1,
            **({} if kind == "responses" else {"presence_penalty": 0}),
        },
        "retry": retry or {"max_retries": 3, "delays": [0.05, 0.05, 0.05]},
        "providers": {"local": provider_document(kind, base_url, model)},
    }), encoding="utf-8")
    monkeypatch.setattr(
        "src.core.model_manager.get_model_manager",
        lambda: ModelManager(str(path)),
    )


def secret_text(value) -> str:
    if hasattr(value, "get_secret_value"):
        return value.get_secret_value()
    return str(value)


def assert_local_client(llm, base_url: str) -> None:
    expected = urlsplit(base_url)
    found = False
    for attr in ("root_async_client", "_async_client"):
        client = getattr(llm, attr, None)
        if client is None:
            continue
        found = True
        parsed = urlsplit(str(client.base_url))
        if parsed.hostname != "127.0.0.1" or parsed.port != expected.port:
            raise AssertionError("模型客户端没有指向本次测试的 loopback 端口")
        if parsed.port in RESERVED_PORTS:
            raise AssertionError("模型客户端占用了保留端口")
        if secret_text(getattr(client, "api_key")) != "test-key":
            raise AssertionError("模型客户端使用了测试夹具以外的凭据")
    if not found:
        raise AssertionError("模型客户端没有异步 HTTP 客户端")


def _extract_origin(url: object) -> tuple[bytes, bytes, int | None] | None:
    origin = getattr(url, "origin", None)
    if origin is not None and isinstance(getattr(origin, "scheme", None), bytes):
        return (origin.scheme, origin.host, origin.port)
    scheme = getattr(url, "scheme", None)
    host = getattr(url, "host", None)
    port = getattr(url, "port", None)
    if isinstance(scheme, str) and isinstance(host, str) and isinstance(port, int):
        return (scheme.encode(), host.encode(), port)
    return None


def _is_owned_sdk_finalizer(agen: AsyncGeneratorType, origins: set[tuple[bytes, bytes, int | None]]) -> bool:
    """Return True if agen (or an inner SDK stream generator it wraps) targets origins."""
    queue: list[object] = [agen]
    seen: set[int] = set()
    while queue and len(seen) < 32:
        current = queue.pop(0)
        obj_id = id(current)
        if obj_id in seen or current is None:
            continue
        seen.add(obj_id)
        if isinstance(current, AsyncGeneratorType):
            frame = current.ag_frame
            if frame is not None:
                for value in frame.f_locals.values():
                    queue.append(value)
            continue
        for req_candidate in (
            current,
            getattr(current, "request", None),
            getattr(current, "_request", None),
            getattr(getattr(current, "response", None), "request", None),
        ):
            url = getattr(req_candidate, "url", None)
            parsed_origin = _extract_origin(url) if url is not None else None
            if parsed_origin is not None and parsed_origin in origins:
                return True
        for attr in ("_stream", "_iterator", "response"):
            child = getattr(current, attr, None)
            if child is not None:
                queue.append(child)
    return False


async def aclose_model(model) -> None:
    candidates = [model, getattr(model, "bound", None), getattr(model, "_delegate", None)]
    origins = set()
    for item in candidates:
        if item is None:
            continue
        for attr in ("root_async_client", "root_client", "_async_client", "_client"):
            client = getattr(item, attr, None)
            close = getattr(client, "close", None)
            if close is None:
                continue
            base_url = getattr(client, "base_url", None)
            if base_url is not None:
                parsed = urlsplit(str(base_url))
                if parsed.hostname == "127.0.0.1" and parsed.port not in RESERVED_PORTS:
                    origins.add((parsed.scheme.encode(), b"127.0.0.1", parsed.port))
            result = close()
            if asyncio.iscoroutine(result):
                await result

    # The SDK stops reading at SSE [DONE] or on an early abort and leaves its nested
    # body generators (openai, httpx, httpcore: about ten) suspended. The loop's
    # asyncgen finalizer hook queues create_task(agen.aclose()) with
    # call_soon_threadsafe, and finishing one aclose() releases the next inner
    # generator, so the chain advances one generator every two loop iterations.
    # A queued create_task is not yet in all_tasks(): when a finalizer Task runs
    # just before this coroutine in the same iteration, the next generator's
    # create_task lands behind this coroutine's wake-up and one empty scan misses
    # it. Callbacks run in FIFO order, so after an empty scan every hop already
    # queued runs before the next wake-up and is a pending Task at the following
    # scan. Return only after two empty scans in a row; the confirming scan
    # needs only that one yield, not another collection.
    empty_scans = 0
    while empty_scans < 2:
        if empty_scans == 0:
            gc.collect()
        await asyncio.sleep(0)
        finalizers = _owned_finalizer_tasks(origins)
        if not finalizers:
            empty_scans += 1
            continue
        empty_scans = 0
        done, pending = await asyncio.wait(finalizers, timeout=RESPONSE_BODY_FINALIZATION_TIMEOUT_SECONDS)
        assert pending == set(), f"SDK response-body finalization timed out: {pending!r}"
        for task in done:
            task.result()


def _owned_finalizer_tasks(origins: set[tuple[bytes, bytes, int | None]]) -> set[asyncio.Task]:
    finalizers = set()
    for task in asyncio.all_tasks():
        coroutine = task.get_coro()
        if task.done() or type(coroutine).__name__ != "async_generator_athrow":
            continue
        for referent in gc.get_referents(coroutine):
            if isinstance(referent, AsyncGeneratorType) and _is_owned_sdk_finalizer(referent, origins):
                finalizers.add(task)
    return finalizers


def build_llm(tmp_path, monkeypatch, *, kind, base_url, model="local-test", retry=None, **kwargs):
    install_manager(
        tmp_path,
        monkeypatch,
        kind=kind,
        base_url=base_url,
        model=model,
        retry=retry,
    )
    model_params = {"thinking_enabled": False}
    model_params.update(kwargs.pop("model_params", {}))
    llm = create_llm(
        model_override=f"local:{model}",
        model_params=model_params,
        **kwargs,
    )
    assert_local_client(llm, base_url)
    return llm


class RecordingMeter:
    """Keeps one usage entry per finished provider attempt."""

    def __init__(self, *, report_delay=0.0):
        self.report_delay = report_delay
        self.reports = []

    async def report(self, usage):
        if self.report_delay:
            await asyncio.sleep(self.report_delay)
        self.reports.append(usage)


_notify_usage_observer = metering._notify_usage_observer


def bind_meter(meter: RecordingMeter | None = None) -> None:
    """Show every attempt to ``meter`` as well as to the observer Core binds itself."""
    if meter is None:
        metering._notify_usage_observer = _notify_usage_observer
        return

    async def notify(*args):
        seen = []
        token = metering.bind_model_usage_observer(seen.append)
        try:
            await _notify_usage_observer(*args)
        finally:
            metering.reset_model_usage_observer(token)
        [payload] = seen
        usage = payload["usage_metadata"] or {}
        response = payload["response_metadata"]
        try:
            await meter.report(SimpleNamespace(
                status=payload["status"],
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                cached_tokens=(usage.get("input_token_details") or {}).get("cache_read"),
                http_request_id=response.get("http_request_id"),
                http_request_id_header=response.get("http_request_id_header"),
                provider_completion_id=response.get("id"),
            ))
        finally:
            await _notify_usage_observer(*args)

    metering._notify_usage_observer = notify


def chain(provider, *, limit: float, retries: int, delays: list[float] | None = None, meter=None):
    object.__setattr__(
        provider,
        MODEL_TIMEOUT_ATTR,
        ModelTimeoutBounds(15, 120, limit),
    )
    wrap_llm_with_invocation_deadline(provider)
    wrap_llm_with_execution_budget(provider)
    metering.wrap_llm_with_model_call_metering(provider)
    if meter is not None:
        bind_meter(meter)
    if retries > 0:
        _wrap_llm_with_retry(
            provider,
            {"max_retries": retries, "delays": delays or [0.05] * retries},
        )
    return provider


async def drive(llm, method: str):
    if method == "ainvoke":
        return [await llm.ainvoke("local timeout check")]
    stream = llm.astream("local timeout check")
    chunks = []
    try:
        async for chunk in stream:
            chunks.append(chunk)
    finally:
        await stream.aclose()
    return chunks


def visible_text(chunks) -> str:
    parts = []
    for chunk in chunks:
        content = getattr(chunk, "content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(str(item.get("text") or ""))
    return "".join(parts)
