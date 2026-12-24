"""C-07 invocation closure, including broken callbacks and cancellation."""
import asyncio
import importlib
import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessageChunk
from langgraph.errors import GraphRecursionError
from openai import (
    AuthenticationError,
    ContentFilterFinishReasonError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

from src.agent.session import AgentSession
from src.agent.session_manager import SessionManager
from src.agent.invocation_events import InvocationEvents, forward_stream_end, stream_end_fields
from src.compression.errors import ContextWindowExceededError
from src.core import model_manager as model_manager_module
from src.core.model_manager import ModelManager
from src.web import ws_handlers
from tests.test_provider_errors import sdk_error


class Graph:
    def __init__(self, error=None, wait=None, pending=None):
        self.error, self.wait, self.pending = error, wait, pending

    async def astream_events(self, *_args, **_kwargs):
        if self.wait:
            self.wait.set()
            await asyncio.Event().wait()
        if self.pending:
            self.pending.pending_tool_resolutions["call"] = {"name": "fixture"}
        yield {"event": "on_chat_model_stream", "data": {"chunk": AIMessageChunk(content="partial")}}
        if self.error:
            raise self.error


# Each adapter handles ordinary completion. Failure, cancellation, pending
# approval and recursion have distinct terminal states.
@pytest.mark.parametrize("lane,mode", [
    ('web', 'completed'),
    ('lifecycle', 'completed'),
    ('auto', 'completed'),
    ('web', 'failed'),
    ('lifecycle', 'cancelled'),
    ('auto', 'pending'),
    ('web', 'recursion'),
])
def test_public_invocation_has_one_end_and_next_message_works(tmp_path, monkeypatch, lane, mode):
    async def scenario():
        import src.agent.session as session_module
        monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
        session = AgentSession(session_id="outcome", session_type="main", agent_type="test")
        entered = asyncio.Event()
        error = RuntimeError("private SDK payload") if mode == "failed" else (
            GraphRecursionError("private recursion") if mode == "recursion" else None)
        session.compiled_graph = Graph(error, entered if mode == "cancelled" else None,
                                       session if mode == "pending" else None)
        manager = SessionManager()
        manager.sessions[session.session_id] = session
        chat = []
        async def emit_chat(event):
            chat.append(dict(event))
        async def emit_event(event):
            pass
        bus = importlib.import_module("src.web.event_bus").event_bus
        monkeypatch.setattr(bus, "emit_chat", emit_chat)
        monkeypatch.setattr(bus, "emit_event", emit_event)
        callback = (ws_handlers._make_stream_callback(session.session_id, session) if lane == "web"
                    else manager._make_main_auto_callback(session.session_id) if lane == "auto"
                    else manager._make_event_callback(session.session_id))
        async def invoke():
            action = session.send_message("fixture", event_callback=callback, max_rounds=1)
            if lane == "web":
                return await ws_handlers._execute_with_events(session, session.session_id, action, "fixture")
            return await action
        work = asyncio.create_task(invoke())
        if mode == "cancelled":
            await asyncio.wait_for(entered.wait(), 1)
            work.cancel()
        try:
            await work
        except (RuntimeError, asyncio.CancelledError):
            pass
        ends = [event for event in chat if event["type"] == "stream_end"]
        chains = [event for event in chat if event["type"] == "chain_end"]
        assert len(ends) == len(chains) == 1
        assert ends[0]["outcome"] == chains[0]["outcome"] == ("failed" if mode == "recursion" else mode)
        assert not session.invocation_active and not session._invoke_lock.locked()
        assert session._current_event_callback is None
        assert "private" not in str(ends)
        if mode == "pending":
            assert chains[0]["session_status"] == "awaiting_tool_resolution"
            session.pending_tool_resolutions.clear()
        chat.clear()
        session.compiled_graph = Graph()
        await invoke()
        assert [event["outcome"] for event in chat if event["type"] == "chain_end"] == ["completed"]
    asyncio.run(scenario())


@pytest.mark.parametrize("event_type", ["stream_start", "token", "error", "tool_end", "stream_end", "always"])
def test_callback_failure_cannot_skip_cleanup_or_repeat_terminal(tmp_path, monkeypatch, event_type):
    async def scenario():
        import src.agent.session as session_module
        monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
        session = AgentSession(session_type="main", agent_type="test")
        session.compiled_graph = Graph(error=RuntimeError("model error") if event_type == "error" else None)
        attempted = []
        async def callback(event):
            attempted.append(dict(event))
            if event_type == "always" or event["type"] == event_type:
                raise RuntimeError("private callback details")
        if event_type == "tool_end":
            async with session._invocation_scope(callback) as emit:
                session._current_event_callback = emit
                await session._finish_tool_run(event_callback=emit, tool_name="fixture", result="{}",
                                               run_id="run", tool_status="completed", tool_call_id="call")
            assert any(message.get("type") == "tool" for message in session.record)
        else:
            try:
                await session.send_message("fixture", event_callback=callback)
            except RuntimeError:
                pass
        assert sum(event["type"] == "stream_end" for event in attempted) == 1
        assert session._current_event_callback is None
        assert not session.invocation_active and not session._invoke_lock.locked()
        if event_type != "stream_end":
            assert attempted[-1]["outcome"] == "failed"
        received = []
        async def recovered_callback(event):
            received.append(event)
        session.compiled_graph = Graph()
        await session.send_message("next fixture", event_callback=recovered_callback)
        assert [event["outcome"] for event in received if event["type"] == "stream_end"] == ["completed"]
    asyncio.run(scenario())


def test_error_dominates_duplicate_internal_end_and_terminal_attempt_is_not_retried():
    async def scenario():
        session = AgentSession(session_type="main", agent_type="test")
        attempted = []
        async def callback(event):
            attempted.append(event)
        events = InvocationEvents(callback)
        await events({"type": "error", "terminal": True})
        await events({"type": "stream_end", "outcome": "completed"})
        await events({"type": "stream_end"})
        await events.finish(session)
        await events.finish(session)
        assert [event["outcome"] for event in attempted if event["type"] == "stream_end"] == ["failed"]
    asyncio.run(scenario())


def test_adapter_attempts_chain_even_if_stream_end_channel_raises():
    async def scenario():
        attempted = []
        async def emit_chat(event):
            attempted.append(event["type"])
            if event["type"] == "stream_end":
                raise RuntimeError("broken stream channel")
        async def emit_event(event):
            attempted.append(event["type"])
        session = AgentSession(session_type="main", agent_type="test")
        with pytest.raises(RuntimeError):
            await forward_stream_end(SimpleNamespace(emit_chat=emit_chat, emit_event=emit_event), "fixture", session,
                                     {"outcome": "failed", "error": {"code": "session_failed", "message": "private"}})
        assert attempted == ["stream_end", "chain_end", "session_update"]
    asyncio.run(scenario())


def test_transport_retry_exhaustion_has_one_final_failure(tmp_path, monkeypatch):
    async def scenario():
        import httpx
        import src.agent.session as session_module
        from openai import APIConnectionError
        from src.core.llm_client import _wrap_llm_with_retry
        monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
        class Provider:
            calls = 0
            async def ainvoke(self, *_args, **_kwargs):
                self.calls += 1
                raise APIConnectionError(request=httpx.Request("POST", "http://127.0.0.1/fixture"))
            async def astream(self, *_args, **_kwargs):
                if False:
                    yield None
        provider = _wrap_llm_with_retry(Provider(), {"max_retries": 2, "delays": [0, 0]})
        class RetryGraph:
            async def astream_events(self, *_args, **_kwargs):
                await provider.ainvoke("fixture")
                if False:
                    yield {}
        session = AgentSession(session_type="main", agent_type="test")
        session.compiled_graph = RetryGraph()
        events = []
        async def callback(event):
            events.append(event)
        with pytest.raises(APIConnectionError):
            await session.send_message("fixture", event_callback=callback)
        assert provider.calls == 3
        assert [event["outcome"] for event in events if event["type"] == "stream_end"] == ["failed"]
        assert not session.invocation_active
    asyncio.run(scenario())


def _fail_turn(tmp_path, monkeypatch, error, *, provider=None, **session_fields):
    """Run one failing native turn and return every surface that shows the error."""
    import src.agent.session as session_module
    monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path / "sessions")
    config_path = tmp_path / "models_config.json"
    config_path.write_text(json.dumps({"providers": {"relay": {
        "name": "Relay", "provider_type": "openai_compatible",
        "base_url": "https://example.com/v1", "models": ["fixture"], **(provider or {}),
    }}}), encoding="utf-8")
    monkeypatch.setattr(model_manager_module, "_model_manager", ModelManager(str(config_path)))

    async def scenario():
        session = AgentSession(agent_type="test", **{"session_type": "main", **session_fields})
        session.model_id = "relay:fixture"
        session.compiled_graph = Graph(error)
        events, forwarded = [], []

        async def callback(event):
            events.append(event)

        async def emit(event):
            forwarded.append(event)

        with pytest.raises(type(error)):
            await session.send_message("fixture", event_callback=callback)
        terminal, = [event for event in events if event["type"] == "error"]
        finished, = [event for event in events if event["type"] == "stream_end"]
        await forward_stream_end(SimpleNamespace(emit_chat=emit, emit_event=emit), session.session_id, session, finished)
        ends = [finished, *(event for event in forwarded if event["type"] in {"stream_end", "chain_end"})]
        assert len(ends) == 3 and {event["outcome"] for event in ends} == {"failed"}
        assert ends[0]["error"] == ends[1]["error"] == ends[2]["error"]
        return session.last_error, terminal, finished["error"]
    return asyncio.run(scenario())


def _assert_same_copy(surfaces, *, code, message):
    last_error, terminal, end_error = surfaces
    assert last_error["message"] == terminal["message"] == message
    assert end_error == {"code": code, "message": message}


def test_registered_provider_copy_reaches_every_terminal_surface(tmp_path, monkeypatch):
    surfaces = _fail_turn(
        tmp_path, monkeypatch,
        sdk_error(PermissionDeniedError, 403, "用户额度不足", code="insufficient_user_quota"),
        provider={"error_messages": {"quota_exhausted": "公益模型额度已用完，请稍后再试"}},
    )
    _assert_same_copy(surfaces, code="provider_quota_exhausted", message="公益模型额度已用完，请稍后再试")


def test_registered_upstream_copy_reaches_every_terminal_surface(tmp_path, monkeypatch):
    surfaces = _fail_turn(
        tmp_path, monkeypatch,
        sdk_error(PermissionDeniedError, 403, "用户额度不足", code="insufficient_user_quota"),
        provider={"error_messages": {"quota_exhausted": "公益模型额度已用完"},
                  "upstream_error_messages": {"insufficient_user_quota": "公共额度暂时用完了"}},
    )
    _assert_same_copy(surfaces, code="provider_quota_exhausted", message="公共额度暂时用完了")


def test_token_without_model_access_keeps_its_public_code_in_the_end_event(tmp_path, monkeypatch):
    surfaces = _fail_turn(
        tmp_path, monkeypatch,
        sdk_error(PermissionDeniedError, 403, "该令牌无权访问模型 minimax-m2.7 (request id: 20261223000000)", code=""),
        provider={"error_messages": {"authentication_failed": "公益模型凭据已失效"}},
    )
    _assert_same_copy(surfaces, code="provider_permission_denied",
                      message="当前账号不能使用该模型，换一个模型后再发送")


@pytest.mark.parametrize("cls,status,messages,code,expected", [
    (PermissionDeniedError, 403, {}, "provider_permission_denied", "模型服务拒绝访问"),
    (AuthenticationError, 401, {}, "provider_auth_failed", "模型服务凭据无效"),
    (PermissionDeniedError, 403, {"authentication_failed": "公益模型凭据已失效"},
     "provider_permission_denied", "公益模型凭据已失效"),
], ids=["403-default", "401-default", "403-registered"])
def test_rejected_access_copy_is_the_same_on_every_surface(
    tmp_path, monkeypatch, cls, status, messages, code, expected,
):
    surfaces = _fail_turn(tmp_path, monkeypatch, sdk_error(cls, status, "denied"),
                          provider={"error_messages": messages})
    _assert_same_copy(surfaces, code=code, message=expected)


@pytest.mark.parametrize("cls,status,code", [
    (RateLimitError, 429, "rate_limited"),
    (InternalServerError, 503, "service_unavailable"),
])
@pytest.mark.parametrize("retried", [False, True], ids=["plain", "retried"])
def test_registered_transient_copy_keeps_its_retry_suffix(tmp_path, monkeypatch, cls, status, code, retried):
    error = sdk_error(cls, status, "upstream detail")
    expected = "公益模型暂时不可用，请稍后再试"
    if retried:
        error.model_retry_elapsed_seconds = 30
        error.retry_after = 90
        expected = "公益模型暂时不可用，已自动重试 30 秒，约 2 分钟后可再试"
    surfaces = _fail_turn(tmp_path, monkeypatch, error,
                          provider={"error_messages": {code: "公益模型暂时不可用，请稍后再试"}})
    # 临时类失败没有公开的 provider_error_code，结束事件沿用类别代码。
    _assert_same_copy(surfaces, code=code, message=expected)


def test_workflow_content_filter_end_matches_last_error(tmp_path, monkeypatch):
    surfaces = _fail_turn(tmp_path, monkeypatch, ContentFilterFinishReasonError(),
                          session_type="sub", runtime_scope="workflow")
    assert surfaces[0]["code"] == "unknown"
    _assert_same_copy(surfaces, code="unknown",
                      message="AI 生成内容被安全审查中途拦截（ContentFilterFinishReasonError）")


def test_context_window_numbers_stay_out_of_the_end_event(tmp_path, monkeypatch):
    last_error, terminal, end_error = _fail_turn(tmp_path, monkeypatch, ContextWindowExceededError(130000, 128000))
    assert "130000" in last_error["message"] and "130000" in terminal["message"]
    assert end_error == {"code": "session_failed", "message": "会话运行失败，请稍后再试"}


def _closed_error(metadata, *, delegated=False, source="event"):
    """The error produced from a terminal event or last_error, cleaned once more."""
    async def scenario():
        received = []
        async def callback(event):
            received.append(event)
        events = InvocationEvents(callback, delegated=delegated)
        session = AgentSession(session_type="main", agent_type="test")
        if source == "event":
            await events({"type": "error", "terminal": True, **metadata})
        else:
            events.outcome = "failed"
            session.last_error = dict(metadata)
        await events.finish(session)
        error = received[-1]["error"]
        assert stream_end_fields({"error": error}) == {"error": error}
        return error
    return asyncio.run(scenario())


@pytest.mark.parametrize("source", ["event", "last_error"])
@pytest.mark.parametrize("metadata,expected", [
    ({"code": "session_failed", "message": "private"},
     {"code": "session_failed", "message": "会话运行失败，请稍后再试"}),
    ({"code": "context_window_exceeded", "message": "private 130000"},
     {"code": "session_failed", "message": "会话运行失败，请稍后再试"}),
    ({"code": "tool_timeout", "message": "private"},
     {"code": "tool_timeout", "message": "同步工具等待超时，等待实际执行退出后才能继续"}),
    ({"code": "execution_limit", "message": "private"},
     {"code": "execution_limit", "message": "会话已达到执行轮次上限"}),
    ({"code": "session_failed", "provider_error_code": "provider_quota_exhausted",
      "message": "会话运行失败，请稍后再试"},
     {"code": "provider_quota_exhausted", "message": "模型额度或余额不足"}),
    ({"code": "runtime_unavailable", "message": "运行时已停用"},
     {"code": "runtime_unavailable", "message": "运行时已停用"}),
])
def test_other_codes_keep_the_fixed_copy(metadata, expected, source):
    assert _closed_error(metadata, source=source) == expected
    if "provider_error_code" not in metadata:
        assert stream_end_fields({"error": metadata})["error"] == expected


@pytest.mark.parametrize("source", ["event", "last_error"])
@pytest.mark.parametrize("message", [None, 7, "", "  ", "x" * 401],
                         ids=["missing", "not-text", "empty", "blank", "too-long"])
def test_unusable_provider_copy_falls_back_to_the_fixed_table(message, source):
    metadata = {"code": "quota_exhausted", "provider_error_code": "provider_quota_exhausted"}
    if message is not None:
        metadata["message"] = message
    expected = {"code": "provider_quota_exhausted", "message": "模型额度或余额不足"}
    assert _closed_error(metadata, source=source) == expected
    assert stream_end_fields({"error": {**metadata, "code": "provider_quota_exhausted"}})["error"] == expected
    assert _closed_error({**metadata, "message": "字" * 400}, source=source)["message"] == "字" * 400


@pytest.mark.parametrize("source", ["event", "last_error"])
def test_delegated_quota_copy_shows_the_reset_time_once(source):
    message = "公益模型额度已用完，窗口重置时间 2030-03-17T17:46:40+00:00"
    metadata = {"code": "quota_exhausted", "provider_error_code": "provider_quota_exhausted",
                "message": message, "resets_at": 1900000000}
    assert _closed_error(metadata, delegated=True, source=source) == metadata
    assert _closed_error(metadata, source=source) == {"code": "provider_quota_exhausted", "message": message}
