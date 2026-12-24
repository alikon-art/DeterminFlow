"""Local fake HTTP checks for one model invocation deadline.

Measured waits use the short limits configured in each test. They do not
stand in for the 15/120/1800 second production defaults.
"""

from __future__ import annotations

import asyncio
import gc
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpcore
import httpx
import pytest

from src.core.llm_client import DeferredChatModel
from src.core.model_timeout import ModelInvocationTimeout
from src.core.provider_errors import (
    is_permanent_provider_error,
    present_session_error,
)
from tests.model_timeout_harness import (
    FIXED_TEXT,
    RESERVED_PORTS,
    FakeServer,
    RecordingMeter,
    aclose_model,
    assert_no_pending_tasks,
    bind_meter,
    build_llm,
    drive,
    exception_names,
    install_manager,
    local_echo,
    record_timing,
    visible_text,
)


@pytest.fixture(autouse=True)
def isolated_meters():
    bind_meter()
    try:
        yield
    finally:
        bind_meter()


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("method", ["ainvoke", "astream"])
def test_fake_http_500_retries_match_meter_without_sdk_retries(tmp_path, monkeypatch, kind, method):
    async def scenario(server: FakeServer):
        server.control({
            "default_mode": "500",
            "first_chunk_delay_s": 0,
            "inter_chunk_stall_s": 0,
            "silent_hold_s": 0,
        })
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "5")
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "20")
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind=kind,
            base_url=f"{server.base}/v1",
            streaming=method == "astream",
        )
        started = time.monotonic()
        try:
            with pytest.raises(Exception) as caught:
                await drive(llm, method)
        finally:
            await aclose_model(llm)
        elapsed = time.monotonic() - started
        requests = server.wait_model_requests(4)
        assert len(requests) == 4
        assert len(meter.reports) == 4
        assert {item.status for item in meter.reports} == {"failed"}
        assert "ModelInvocationTimeout" not in exception_names(caught.value)
        assert_no_pending_tasks()
        return elapsed

    with FakeServer() as server:
        elapsed = asyncio.run(scenario(server))
    record_timing(f"{kind}_{method}_500_retry", elapsed, 0.05)
    assert elapsed < 3


# Exercises real SDK read deadlines and four attempts for both no-header and
# silent-body responses.
@pytest.mark.slow
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_fake_http_first_chunk_and_silent_read_timeouts_abort(tmp_path, monkeypatch, kind):
    async def one(server: FakeServer, mode: str, delay_name: str, scripted: float):
        server.control({
            "default_mode": mode,
            "first_chunk_delay_s": scripted if mode == "first-delay" else 0,
            "inter_chunk_stall_s": 0,
            "silent_hold_s": scripted if mode == "silent" else 0,
        })
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_CONNECT_TIMEOUT_SECONDS", "2")
        monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "0.5")
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "20")
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind=kind,
            base_url=f"{server.base}/v1",
            streaming=True,
        )
        started = time.monotonic()
        try:
            with pytest.raises(Exception) as caught:
                await drive(llm, "astream")
        finally:
            await aclose_model(llm)
        elapsed = time.monotonic() - started
        requests = server.wait_model_requests(4)
        assert len(requests) == 4
        assert len(meter.reports) == 4
        # Proves the 0.5 s no-data limit closed every request, not the end of the 10 s scripted wait.
        assert all(item["duration_ms"] < 4000 for item in requests)
        assert "ModelInvocationTimeout" not in exception_names(caught.value)
        assert_no_pending_tasks()
        record_timing(f"{kind}_{mode}_{delay_name}", elapsed, 0.5)
        # Proves all four attempts together ended before even one 10 s scripted wait could finish.
        assert 1.2 < elapsed < 10

    # Anthropic caches the HTTP client by URL, and one() closes that client.
    # Keep both listeners open to give each scenario a distinct URL and history.
    with FakeServer() as first_server, FakeServer() as silent_server:
        asyncio.run(one(first_server, "first-delay", "scripted_10s", 10))
        asyncio.run(one(silent_server, "silent", "scripted_10s", 10))


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("method", ["ainvoke", "astream"])
def test_fake_http_overall_deadline_aborts_once(tmp_path, monkeypatch, kind, method):
    async def scenario(server: FakeServer):
        server.control({
            "default_mode": "silent",
            "first_chunk_delay_s": 0,
            "inter_chunk_stall_s": 0,
            "silent_hold_s": 6,
        })
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_CONNECT_TIMEOUT_SECONDS", "2")
        monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "8")
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "0.45")
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind=kind,
            base_url=f"{server.base}/v1",
            streaming=method == "astream",
        )
        started = time.monotonic()
        try:
            with pytest.raises(ModelInvocationTimeout) as caught:
                await drive(llm, method)
        finally:
            await aclose_model(llm)
        elapsed = time.monotonic() - started
        requests = server.wait_model_requests(1)
        assert len(requests) == 1
        assert requests[0]["duration_ms"] < 1800
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "failed"
        assert caught.value.llm_retry_suppressed is True
        assert is_permanent_provider_error(caught.value) is False
        assert present_session_error(caught.value).code == "service_unavailable"
        assert_no_pending_tasks()
        return elapsed

    with FakeServer() as server:
        elapsed = asyncio.run(scenario(server))
    record_timing(f"{kind}_{method}_overall_0.45s", elapsed, 0.45)
    assert 0.3 < elapsed < 1.5


def test_openai_stall_after_text_does_not_retry(tmp_path, monkeypatch):
    async def scenario(server: FakeServer):
        server.control({
            "default_mode": "stall",
            "first_chunk_delay_s": 0,
            "inter_chunk_stall_s": 4,
            "silent_hold_s": 0,
        })
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "0.6")
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "10")
        llm = build_llm(tmp_path, monkeypatch, kind="openai", base_url=f"{server.base}/v1")
        started = time.monotonic()
        chunks = []
        stream = llm.astream("local timeout check")
        try:
            with pytest.raises(Exception) as caught:
                async for chunk in stream:
                    chunks.append(chunk)
        finally:
            await stream.aclose()
            await aclose_model(llm)
        elapsed = time.monotonic() - started
        assert FIXED_TEXT in visible_text(chunks)
        requests = server.wait_model_requests(1)
        assert len(requests) == 1
        assert requests[0]["duration_ms"] < 2000
        assert len(meter.reports) == 1
        assert caught.value.llm_partial_stream_emitted is True
        assert caught.value.llm_retry_suppressed is True
        assert_no_pending_tasks()
        return elapsed

    with FakeServer() as server:
        elapsed = asyncio.run(scenario(server))
    record_timing("openai_stall_after_text", elapsed, 0.6)
    assert 0.4 < elapsed < 2.5


def test_anthropic_half_cut_after_text_does_not_retry(tmp_path, monkeypatch):
    async def scenario(server: FakeServer):
        server.control({
            "default_mode": "half-cut",
            "first_chunk_delay_s": 0,
            "inter_chunk_stall_s": 0,
            "silent_hold_s": 0,
        })
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "10")
        llm = build_llm(tmp_path, monkeypatch, kind="anthropic", base_url=f"{server.base}/v1")
        chunks = []
        stream = llm.astream("local timeout check")
        try:
            with pytest.raises(Exception) as caught:
                async for chunk in stream:
                    chunks.append(chunk)
        finally:
            await stream.aclose()
            await aclose_model(llm)
        assert FIXED_TEXT in visible_text(chunks)
        assert len(server.wait_model_requests(1)) == 1
        assert len(meter.reports) == 1
        assert caught.value.llm_partial_stream_emitted is True
        assert_no_pending_tasks()

    with FakeServer() as server:
        asyncio.run(scenario(server))


@pytest.mark.parametrize("kind", ["openai", "anthropic"])
def test_connect_timeout_uses_the_connect_phase(tmp_path, monkeypatch, kind):
    accepted = []
    stop = threading.Event()
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    listener.settimeout(0.2)
    port = listener.getsockname()[1]
    assert port not in RESERVED_PORTS

    def accept_loop():
        while not stop.is_set():
            try:
                conn, _addr = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            accepted.append(time.monotonic())

            def hold(connection=conn):
                try:
                    stop.wait(2)
                finally:
                    connection.close()

            threading.Thread(target=hold, daemon=True).start()

    threading.Thread(target=accept_loop, daemon=True).start()
    try:
        async def scenario():
            monkeypatch.setenv("DETERMINFLOW_MODEL_CONNECT_TIMEOUT_SECONDS", "15")
            monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "10")
            monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "20")
            llm = build_llm(
                tmp_path,
                monkeypatch,
                kind=kind,
                base_url=f"https://127.0.0.1:{port}/v1",
                streaming=False,
                timeout=httpx.Timeout(connect=0.4, read=10, write=10, pool=0.4),
            )
            started = time.monotonic()
            try:
                with pytest.raises(Exception) as caught:
                    await llm.ainvoke("local timeout check")
            finally:
                await aclose_model(llm)
            return time.monotonic() - started, exception_names(caught.value)

        elapsed, names = asyncio.run(scenario())
    finally:
        stop.set()
        listener.close()
    record_timing(f"{kind}_connect_0.4s", elapsed, 0.4)
    assert "ConnectTimeout" in names
    assert "ModelInvocationTimeout" not in names
    assert len(accepted) == 4
    assert 1 < elapsed < 6


def test_cancel_during_backoff_does_not_send_another_request(tmp_path, monkeypatch):
    async def scenario(server: FakeServer):
        from src.core import llm_client

        server.control({"default_mode": "500", "silent_hold_s": 0, "first_chunk_delay_s": 0, "inter_chunk_stall_s": 0})
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "20")
        llm = build_llm(
            tmp_path,
            monkeypatch,
            kind="openai",
            base_url=f"{server.base}/v1",
            streaming=False,
            retry={"max_retries": 3, "delays": [1.5, 1.5, 1.5]},
        )
        started = time.monotonic()
        backoff_started = asyncio.Event()

        async def observe_backoff(delay):
            backoff_started.set()
            await asyncio.sleep(delay)

        monkeypatch.setattr(llm_client, "asyncio", SimpleNamespace(sleep=observe_backoff))
        task = asyncio.create_task(llm.ainvoke("local timeout check"))
        try:
            await asyncio.wait_for(backoff_started.wait(), timeout=1.0)
            assert len(server.model_requests()) == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(server.model_requests()) == 1
            assert_no_pending_tasks()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await aclose_model(llm)
        return time.monotonic() - started

    with FakeServer() as server:
        elapsed = asyncio.run(scenario(server))
    record_timing("cancel_during_backoff", elapsed, 1.5)
    assert elapsed < 1.5


def test_cancel_during_header_wait_aborts_http(tmp_path, monkeypatch):
    async def scenario(server: FakeServer):
        server.control({
            "default_mode": "silent",
            "silent_hold_s": 6,
            "first_chunk_delay_s": 0,
            "inter_chunk_stall_s": 0,
        })
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "10")
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "20")
        llm = build_llm(tmp_path, monkeypatch, kind="openai", base_url=f"{server.base}/v1")
        started = time.monotonic()
        received = asyncio.Event()
        loop = asyncio.get_running_loop()
        next_ids = server.state.next_ids

        def observe_request():
            result = next_ids()
            loop.call_soon_threadsafe(received.set)
            return result

        monkeypatch.setattr(server.state, "next_ids", observe_request)

        async def call():
            async for _chunk in llm.astream("local timeout check"):
                pass

        task = asyncio.create_task(call())
        try:
            await asyncio.wait_for(received.wait(), timeout=1.5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            deadline = time.monotonic() + 2
            requests = []
            while time.monotonic() < deadline:
                requests = server.model_requests()
                if requests:
                    break
                await asyncio.sleep(0.05)
            assert len(requests) == 1
            assert requests[0]["duration_ms"] < 2000
            assert len(meter.reports) == 1
            assert meter.reports[0].status == "cancelled"
            assert_no_pending_tasks()
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await aclose_model(llm)
        return time.monotonic() - started

    with FakeServer() as server:
        elapsed = asyncio.run(scenario(server))
    record_timing("cancel_during_header_wait", elapsed, 6)
    assert elapsed < 2


def test_deferred_bind_tools_uses_timeout_and_fake_tools(tmp_path, monkeypatch):
    async def scenario(server: FakeServer):
        server.control({"default_mode": "tools", "first_chunk_delay_s": 0, "inter_chunk_stall_s": 0, "silent_hold_s": 0})
        install_manager(
            tmp_path,
            monkeypatch,
            kind="openai",
            base_url=f"{server.base}/v1",
            model="local-test",
            retry={"max_retries": 3, "delays": [0.05, 0.05, 0.05]},
        )
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "10")
        bound = DeferredChatModel({
            "model_override": "local:local-test",
            "model_params": {"thinking_enabled": False},
            "streaming": True,
        }).bind_tools([local_echo])
        chunks = await drive(bound, "astream")
        assert "lookup_note" in str(chunks)
        assert len(server.model_requests()) == 1
        server.control({
            "default_mode": "silent",
            "silent_hold_s": 6,
            "first_chunk_delay_s": 0,
            "inter_chunk_stall_s": 0,
        })
        monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "8")
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "0.45")
        silent = DeferredChatModel({
            "model_override": "local:local-test",
            "model_params": {"thinking_enabled": False},
            "streaming": True,
        }).bind_tools([local_echo])
        started = time.monotonic()
        with pytest.raises(ModelInvocationTimeout):
            await drive(silent, "astream")
        elapsed = time.monotonic() - started
        requests = server.wait_model_requests(2)
        assert len(requests) == 2
        assert requests[-1]["duration_ms"] < 1800
        await aclose_model(bound)
        await aclose_model(silent)
        assert_no_pending_tasks()
        return elapsed

    with FakeServer() as server:
        elapsed = asyncio.run(scenario(server))
    record_timing("deferred_bind_tools_overall", elapsed, 0.45)
    assert elapsed < 1.5


def test_pending_task_assertion_identifies_async_generator_cleanup():
    async def scenario():
        cleanup_started = asyncio.Event()
        cleanup_released = asyncio.Event()

        async def unfinished_model_stream():
            try:
                yield "local chunk"
            finally:
                cleanup_started.set()
                await cleanup_released.wait()

        stream = unfinished_model_stream()
        await stream.__anext__()
        cleanup = asyncio.create_task(stream.aclose(), name="model-stream-cleanup-probe")
        try:
            await cleanup_started.wait()
            with pytest.raises(AssertionError) as caught:
                assert_no_pending_tasks()
            message = str(caught.value)
            assert "model-stream-cleanup-probe" in message
            assert "unfinished_model_stream" in message
            assert "cleanup_released.wait()" in message
        finally:
            cleanup_released.set()
            await cleanup
        assert_no_pending_tasks()

    asyncio.run(scenario())


def test_model_close_joins_only_its_loopback_sdk_response_body_finalizer(monkeypatch):
    async def scenario():
        started = {port: asyncio.Event() for port in (12345, 12346)}
        released = {port: asyncio.Event() for port in started}
        client_closed = asyncio.Event()

        async def receive_response_body(self, request):
            try:
                yield b"local chunk"
            finally:
                started[request.url.port].set()
                await released[request.url.port].wait()

        monkeypatch.setattr(httpcore.AsyncHTTP11Connection, "_receive_response_body", receive_response_body)

        async def close_client():
            client_closed.set()

        model = SimpleNamespace(root_async_client=SimpleNamespace(
            base_url=httpx.URL("http://127.0.0.1:12345/v1"), close=close_client,
        ))
        bodies = [receive_response_body(None, httpcore.Request("GET", f"http://127.0.0.1:{port}/v1")) for port in started]
        finalizers = []
        closing = None
        try:
            for port, body in zip(started, bodies):
                await body.__anext__()
                finalizers.append(asyncio.create_task(body.aclose(), name=f"sdk-body-{port}"))
                await started[port].wait()
            closing = asyncio.create_task(aclose_model(model))
            await client_closed.wait()
            assert not closing.done()
            released[12345].set()
            await closing
            assert finalizers[0].done()
            assert not finalizers[1].done()
            with pytest.raises(AssertionError, match="sdk-body-12346"):
                assert_no_pending_tasks()
        finally:
            for event in released.values():
                event.set()
            await asyncio.gather(*finalizers)
            if closing is not None:
                await closing
            for body in bodies:
                await body.aclose()
        assert_no_pending_tasks()

    asyncio.run(scenario())


def test_model_close_fails_if_owned_response_body_finalization_hangs(monkeypatch):
    monkeypatch.setattr("tests.model_timeout_harness.RESPONSE_BODY_FINALIZATION_TIMEOUT_SECONDS", 0)

    async def scenario():
        started = asyncio.Event()
        released = asyncio.Event()

        async def receive_response_body(self, request):
            try:
                yield b"local chunk"
            finally:
                started.set()
                await released.wait()

        monkeypatch.setattr(httpcore.AsyncHTTP11Connection, "_receive_response_body", receive_response_body)

        async def close_client():
            return

        model = SimpleNamespace(root_async_client=SimpleNamespace(
            base_url=httpx.URL("http://127.0.0.1:12345/v1"), close=close_client,
        ))
        body = receive_response_body(None, httpcore.Request("GET", "http://127.0.0.1:12345/v1"))
        await body.__anext__()
        finalizer = asyncio.create_task(body.aclose(), name="hanging-sdk-body")
        try:
            await started.wait()
            with pytest.raises(AssertionError, match="SDK response-body finalization timed out"):
                await aclose_model(model)
            assert not finalizer.done()
            assert not finalizer.cancelling()
        finally:
            released.set()
            await finalizer
        assert_no_pending_tasks()

    asyncio.run(scenario())


def test_model_close_waits_for_a_finalizer_chain_that_is_still_advancing():
    # The SDK leaves nested body generators suspended at [DONE] and the loop
    # finalizes them one per two iterations. Release such a chain right before
    # cleanup; a later collection must find nothing left to finalize.
    url = "http://127.0.0.1:12345/v1"

    async def body(request):
        yield b"local chunk"
        yield b"unread chunk"

    async def wrapper(inner, request):
        async for chunk in inner:
            yield chunk

    async def close_client():
        return

    async def scenario():
        request = httpcore.Request("GET", url)
        stream = wrapper(wrapper(body(request), request), request)
        await stream.__anext__()
        model = SimpleNamespace(root_async_client=SimpleNamespace(base_url=httpx.URL(url), close=close_client))
        del stream
        await aclose_model(model)
        gc.collect()
        await asyncio.sleep(0)
        assert_no_pending_tasks()

    asyncio.run(scenario())


def test_normal_fake_completion_finishes_inside_the_short_budget(tmp_path, monkeypatch):
    async def scenario(server: FakeServer):
        server.control({"default_mode": "normal", "first_chunk_delay_s": 0, "inter_chunk_stall_s": 0, "silent_hold_s": 0})
        meter = RecordingMeter()
        bind_meter(meter)
        monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "5")
        llm = build_llm(tmp_path, monkeypatch, kind="openai", base_url=f"{server.base}/v1")
        started = time.monotonic()
        try:
            chunks = await drive(llm, "astream")
        finally:
            await aclose_model(llm)
        elapsed = time.monotonic() - started
        assert FIXED_TEXT in visible_text(chunks)
        assert len(server.model_requests()) == 1
        assert len(meter.reports) == 1
        assert meter.reports[0].status == "completed"
        assert_no_pending_tasks()
        return elapsed

    with FakeServer() as server:
        elapsed = asyncio.run(scenario(server))
    record_timing("normal_completion", elapsed, 5)
    assert elapsed < 2


def test_model_cleanup_leaves_nothing_for_a_later_garbage_collection(tmp_path, monkeypatch):
    async def scenario(server: FakeServer):
        server.control({"default_mode": "normal", "first_chunk_delay_s": 0, "inter_chunk_stall_s": 0, "silent_hold_s": 0})
        bind_meter(RecordingMeter())
        llm = build_llm(tmp_path, monkeypatch, kind="openai", base_url=f"{server.base}/v1")
        try:
            chunks = await drive(llm, "astream")
        finally:
            await aclose_model(llm)
        del llm
        assert FIXED_TEXT in visible_text(chunks)
        gc.collect()
        await asyncio.sleep(0)
        assert_no_pending_tasks()

    with FakeServer() as server:
        asyncio.run(scenario(server))


class ResponseHangHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or "0")
        if length:
            self.rfile.read(length)
        self.server.paths.append(urlsplit(self.path).path)
        self.server.started.set()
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


def test_responses_hang_is_aborted_without_sdk_retry_multiplication(tmp_path, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), ResponseHangHandler)
    server.daemon_threads = True
    server.paths = []
    server.started = threading.Event()
    server.closed_early = 0
    port = server.server_address[1]
    assert port not in RESERVED_PORTS
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        async def scenario():
            monkeypatch.setenv("DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS", "0.4")
            monkeypatch.setenv("DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS", "15")
            llm = build_llm(
                tmp_path,
                monkeypatch,
                kind="responses",
                base_url=f"http://127.0.0.1:{port}/v1",
                streaming=True,
            )
            assert llm.use_responses_api is True
            assert llm.presence_penalty is None
            started = time.monotonic()
            try:
                with pytest.raises(Exception) as caught:
                    await drive(llm, "astream")
            finally:
                await aclose_model(llm)
            return time.monotonic() - started, exception_names(caught.value)

        elapsed, names = asyncio.run(scenario())
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and server.closed_early < 4:
            time.sleep(0.05)
    finally:
        server.shutdown()
        server.server_close()
    record_timing("responses_hang_0.4s", elapsed, 0.4)
    assert server.paths
    assert all(path.rstrip("/").endswith("/responses") for path in server.paths)
    assert len(server.paths) == 4
    assert server.closed_early == 4
    assert "ModelInvocationTimeout" not in names
    assert 1 < elapsed < 5
