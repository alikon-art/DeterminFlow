"""原生运行时 LangGraph llm 节点自动重试、预算、可停止等待与流式复位测试。"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import socket
import time
from types import SimpleNamespace
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import StructuredTool
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    ContentFilterFinishReasonError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
import pytest

from src.agent.session import AgentSession
from src.agent.session_checkpoint import CheckpointNotResumable
from src.agent.session_manager import SessionManager
from src.core import tool_scope
from src.core.conversation_feed import (
    ConversationSequencer,
    REVISIONED_EVENT_TYPES,
    build_conversation_snapshot,
    truncate_retry_segments,
)
from src.core.graph_builder import build_graph
from src.core.llm_client import _wrap_llm_with_retry, suppress_llm_wrapper_retry
from src.core.model_manager import ModelManager
from src.core.model_output_integrity import ModelOutputIntegrityError
from src.core.model_step_retry import (
    ModelRetryBudget,
    ModelStepRetryPolicy,
    classify_model_step_retry_reason,
    extract_retry_after_seconds,
    override_model_retry_runtime,
    should_enable_model_step_retry,
)
from src.core.model_timeout import ModelInvocationTimeout
from src.core.provider_errors import present_session_error
from src.session_runtime.host import SessionHost
from tests.test_session_checkpoint import install_saver, native_saver


def _openai_error(
    cls,
    status_code: int,
    *,
    code: str | None = None,
    message: str = "upstream failure",
    headers: dict[str, str] | None = None,
):
    request = httpx.Request("POST", "https://example.com/v1/chat/completions")
    body: dict[str, Any] = {"error": {"message": message}}
    if code is not None:
        body["error"]["code"] = code
    response = httpx.Response(status_code, request=request, json=body, headers=headers or {})
    return cls(f"Error code: {status_code} - {body}", response=response, body=body)


def _overloaded_529():
    from openai import APIStatusError

    return _openai_error(APIStatusError, 529, code="overloaded_error", message="overloaded")


async def _no_op(*_args, **_kwargs):
    return None


class ScriptedRetryModel(BaseChatModel):
    """按步骤脚本化流式输出、工具增量、用量与异常的测试模型。"""

    steps: list[Any]
    calls: int = 0
    on_call: Any = None

    @property
    def _llm_type(self) -> str:
        return "scripted-retry-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("Expected async streaming path")

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        idx = self.calls
        self.calls += 1
        if callable(self.on_call):
            self.on_call(idx, messages)
        step = self.steps[idx] if idx < len(self.steps) else self.steps[-1]
        if callable(step):
            step = step(idx, messages)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, AIMessage):
            chunk = AIMessageChunk(
                content=step.content,
                usage_metadata=step.usage_metadata,
                response_metadata=step.response_metadata,
            )
            if run_manager:
                await run_manager.on_llm_new_token(
                    step.content if isinstance(step.content, str) else "",
                    chunk=ChatGenerationChunk(message=chunk),
                )
            yield ChatGenerationChunk(message=chunk)
            return

        for item in step.get("chunks", []):
            if isinstance(item, str):
                msg_chunk = AIMessageChunk(content=item)
                token_text = item
            elif isinstance(item, AIMessageChunk):
                msg_chunk = item
                token_text = item.content if isinstance(item.content, str) else ""
            else:
                msg_chunk = AIMessageChunk(**item)
                token_text = msg_chunk.content if isinstance(msg_chunk.content, str) else ""
            gen_chunk = ChatGenerationChunk(message=msg_chunk)
            if run_manager:
                await run_manager.on_llm_new_token(token_text, chunk=gen_chunk)
            yield gen_chunk
        error = step.get("error")
        if error is not None:
            raise error


def _make_session(
    model: BaseChatModel,
    *,
    tools: list[Any] | None = None,
    session_type: str = "main",
    agent_type: str = "test",
    runtime_scope: str = "interactive",
    lifecycle_profile: str = "task",
    resource_owner: str = "",
    parent_id: str | None = None,
    checkpoint_kind: str | None = None,
    wrapper_retries: int = 3,
    wrapper_delays: list[float] | None = None,
) -> AgentSession:
    _wrap_llm_with_retry(
        model,
        {"max_retries": wrapper_retries, "delays": wrapper_delays if wrapper_delays is not None else [0, 0, 0]},
    )
    session = AgentSession(
        session_type=session_type,
        agent_type=agent_type,
        runtime_scope=runtime_scope,
        lifecycle_profile=lifecycle_profile,
        resource_owner=resource_owner,
        parent_id=parent_id,
    )
    if checkpoint_kind is not None:
        session._checkpoint_kind = checkpoint_kind
    session.model_id = "deepseek:deepseek-v4-pro"
    session.async_save = _no_op
    session._check_and_compress_messages = _no_op
    session.tools = list(tools or [])
    session.compiled_graph = build_graph(model, list(tools or []), checkpointed=False).compile()
    return session


# ============================================================
# 1. 首包前 503 两次后成功 & 单层重试
# ============================================================


def test_pre_first_token_503_twice_then_success_uses_single_layer_retry():
    sleeps: list[float] = []

    async def fake_sleep(delay: float, _abort_event):
        sleeps.append(delay)
        return False

    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                _openai_error(InternalServerError, 503, code="service_unavailable"),
                _openai_error(InternalServerError, 503, code="service_unavailable"),
                AIMessage(content="恢复后的答复"),
            ]
        )
        session = _make_session(model, wrapper_retries=3, wrapper_delays=[99, 99, 99])
        events: list[dict[str, Any]] = []

        async def callback(event: dict[str, Any]):
            events.append(event)

        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0),
            sleep=fake_sleep,
        ):
            reply = await session.send_message("你好", event_callback=callback)
        return reply, model, events, session

    reply, model, events, session = asyncio.run(scenario())
    assert reply == "恢复后的答复"
    assert model.calls == 3  # 1 初始 + 2 节点重试，包装层未额外重试
    assert sleeps == [1.0, 2.0]
    retry_events = [e for e in events if e["type"] == "model_retry"]
    waiting_events = [e for e in retry_events if e["phase"] == "waiting"]
    resumed_events = [e for e in retry_events if e["phase"] == "resumed"]
    assert len(waiting_events) == 2
    assert len(resumed_events) == 2
    assert [e["attempt"] for e in waiting_events] == [1, 2]
    assert all(e["reason"] == "service_unavailable" for e in waiting_events)
    assert all(e["truncate"] is True for e in waiting_events)
    assert all(e["truncate"] is False for e in resumed_events)
    assert session.failed_turn is None
    assert [m["content"] for m in session.record if m["type"] == "assistant"] == ["恢复后的答复"]


# ============================================================
# 2. 输出一半断流后重试成功：无半截文字、sequencer 截断、工具参数不拼接
# ============================================================


def test_partial_stream_interrupt_resets_text_and_tool_call_deltas_cleanly():
    tool_args_seen: list[dict[str, Any]] = []

    async def search(query: str) -> str:
        tool_args_seen.append({"query": query})
        return f"result:{query}"

    tool = StructuredTool.from_function(coroutine=search, name="search", description="Search")

    async def fake_sleep(_delay: float, _abort_event):
        return False

    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                {
                    "chunks": [
                        "半截脏输出",
                        AIMessageChunk(
                            content="",
                            tool_call_chunks=[
                                {"index": 0, "id": "call-broken", "name": "search", "args": '{"query":"BROKEN'},
                            ],
                        ),
                    ],
                    "error": APIConnectionError(
                        request=httpx.Request("POST", "https://example.com/v1/chat/completions")
                    ),
                },
                {
                    "chunks": [
                        "干净输出",
                        AIMessageChunk(
                            content="",
                            tool_call_chunks=[
                                {"index": 0, "id": "call-clean", "name": "search", "args": '{"query":"ok"}'},
                            ],
                        ),
                    ],
                },
                AIMessage(content="最终完成"),
            ]
        )
        session = _make_session(model, tools=[tool])
        sequencer = ConversationSequencer()
        events: list[dict[str, Any]] = []
        draft_after_waiting: list[dict[str, Any]] = []

        async def callback(event: dict[str, Any]):
            sequencer.apply(event)
            events.append(dict(event))
            if event["type"] == "model_retry" and event.get("phase") == "waiting":
                active = sequencer.get_active_stream(session.session_id)
                assert active is not None
                draft_after_waiting.append(active)

        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0),
            sleep=fake_sleep,
        ):
            reply = await session.send_message("查一下", event_callback=callback, max_rounds=4)
        return reply, session, events, draft_after_waiting, sequencer

    reply, session, events, draft_after_waiting, _sequencer = asyncio.run(scenario())
    assert reply == "最终完成"
    assert tool_args_seen == [{"query": "ok"}]
    assert len(draft_after_waiting) == 1
    assert draft_after_waiting[0]["segments"] == []  # 半截 text 与 building tool 均被截断
    assert draft_after_waiting[0]["retry"] is not None
    assert draft_after_waiting[0]["retry"]["reason"] == "stream_interrupted"
    # record 中绝无半截脏文字
    assistant_texts = [m["content"] for m in session.record if m["type"] == "assistant"]
    assert all("半截脏输出" not in text for text in assistant_texts)
    assert "干净输出" in assistant_texts
    assert "最终完成" in assistant_texts


# ============================================================
# 3. 断流连续 5 次即失败；成功清零；其他原因不计入也不清零
# ============================================================


def test_stream_interrupted_five_consecutive_times_fails():
    async def fake_sleep(_delay: float, _abort_event):
        return False

    async def scenario():
        err = APIConnectionError(
            request=httpx.Request("POST", "https://example.com/v1/chat/completions")
        )
        model = ScriptedRetryModel(
            steps=[{"chunks": ["半截"], "error": err} for _ in range(7)]
        )
        session = _make_session(model)
        events: list[dict[str, Any]] = []

        async def callback(event: dict[str, Any]):
            events.append(event)

        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(
                budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0, stream_interrupt_limit=5,
            ),
            sleep=fake_sleep,
        ):
            with pytest.raises(APIConnectionError):
                await session.send_message("断流测试", event_callback=callback)
        return model.calls, events

    calls, events = asyncio.run(scenario())
    assert calls == 5  # 第 5 次断流后直接失败，不发起第 6 次
    waiting = [e for e in events if e["type"] == "model_retry" and e["phase"] == "waiting"]
    assert len(waiting) == 4
    assert all(e["reason"] == "stream_interrupted" for e in waiting)


def test_stream_interrupt_counter_resets_on_success_and_ignores_other_reasons():
    budget = ModelRetryBudget(
        ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0, stream_interrupt_limit=5)
    )
    err = APIConnectionError(request=httpx.Request("POST", "https://example.com"))
    for i in range(1, 5):
        assert budget.plan_retry(err, reason="stream_interrupted", consecutive_attempt=i, attempt_elapsed=0.1) is not None
    assert budget.consecutive_stream_interrupts == 4
    # 其他原因不增加、也不清零连续断流计数
    err_503 = _openai_error(InternalServerError, 503)
    assert budget.plan_retry(err_503, reason="service_unavailable", consecutive_attempt=5, attempt_elapsed=0.1) is not None
    assert budget.consecutive_stream_interrupts == 4
    # 成功一次清零
    budget.record_success()
    assert budget.consecutive_stream_interrupts == 0
    assert budget.plan_retry(err, reason="stream_interrupted", consecutive_attempt=1, attempt_elapsed=0.1) is not None
    assert budget.consecutive_stream_interrupts == 1


# ============================================================
# 4. 预算：耗尽失败带重试时长文案；工具执行时间不扣预算；budget=0 不重试
# ============================================================


def test_budget_exhaustion_on_persistent_503_attaches_elapsed_and_formats_message():
    now = {"t": 100.0}

    def fake_clock() -> float:
        return now["t"]

    async def fake_sleep(delay: float, _abort_event):
        now["t"] += delay
        return False

    async def scenario():
        def fail_with_cost(_idx, _msgs):
            now["t"] += 2.0  # 每次失败尝试耗时 2 秒
            return _openai_error(InternalServerError, 503, code="service_unavailable")

        model = ScriptedRetryModel(steps=[fail_with_cost])
        session = _make_session(model)

        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=120, initial_delay=1, max_delay=30, jitter=0.0),
            clock=fake_clock,
            sleep=fake_sleep,
        ):
            with pytest.raises(InternalServerError) as exc_info:
                await session.send_message("一直 503")
        return exc_info.value, session, model.calls

    err, session, calls = asyncio.run(scenario())
    assert calls >= 4
    elapsed = getattr(err, "model_retry_elapsed_seconds", None)
    assert isinstance(elapsed, float) and elapsed >= 60.0
    presented = present_session_error(err)
    assert presented.code == "service_unavailable"
    assert "已自动重试" in presented.message
    assert "分钟" in presented.message
    assert session.last_error is not None
    assert "已自动重试" in session.last_error["message"]


def test_tool_execution_time_does_not_consume_retry_budget():
    now = {"t": 0.0}
    sleeps: list[float] = []

    def fake_clock() -> float:
        return now["t"]

    async def fake_sleep(delay: float, _abort_event):
        sleeps.append(delay)
        now["t"] += delay
        return False

    async def slow_tool() -> str:
        # 工具耗时 500 秒，绝不能扣减 10 秒的重试预算
        now["t"] += 500.0
        return "tool-ok"

    tool = StructuredTool.from_function(coroutine=slow_tool, name="slow_tool", description="Slow tool")

    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                _openai_error(InternalServerError, 503),
                {
                    "chunks": [
                        AIMessageChunk(
                            content="",
                            tool_call_chunks=[
                                {"index": 0, "id": "call-slow", "name": "slow_tool", "args": "{}"},
                            ],
                        )
                    ]
                },
                _openai_error(InternalServerError, 503),
                AIMessage(content="两轮都恢复了"),
            ]
        )
        session = _make_session(model, tools=[tool])
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=10, initial_delay=1, max_delay=30, jitter=0.0),
            clock=fake_clock,
            sleep=fake_sleep,
        ):
            return await session.send_message("执行慢工具", max_rounds=4)

    reply = asyncio.run(scenario())
    assert reply == "两轮都恢复了"
    assert sleeps == [1.0, 1.0]


def test_budget_zero_disables_node_retry():
    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                _openai_error(InternalServerError, 503),
                AIMessage(content="should not reach"),
            ]
        )
        session = _make_session(model, wrapper_retries=3, wrapper_delays=[0, 0, 0])
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=0),
        ):
            with pytest.raises(InternalServerError) as exc_info:
                await session.send_message("预算为 0")
        return model.calls, exc_info.value

    calls, err = asyncio.run(scenario())
    assert calls == 1
    assert not hasattr(err, "model_retry_elapsed_seconds")


# ============================================================
# 5. 429 Retry-After（含 retry-after-ms 与超过剩余预算立即失败）
# ============================================================


def test_429_retry_after_three_seconds_waits_three_seconds():
    sleeps: list[float] = []

    async def fake_sleep(delay: float, _abort_event):
        sleeps.append(delay)
        return False

    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                _openai_error(RateLimitError, 429, code="rate_limit_exceeded", headers={"Retry-After": "3"}),
                AIMessage(content="限流后恢复"),
            ]
        )
        session = _make_session(model)
        events: list[dict[str, Any]] = []

        async def callback(event: dict[str, Any]):
            events.append(event)

        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.2),
            sleep=fake_sleep,
        ):
            reply = await session.send_message("限流测试", event_callback=callback)
        return reply, events

    reply, events = asyncio.run(scenario())
    assert reply == "限流后恢复"
    assert sleeps == [3.0]
    waiting = [e for e in events if e["type"] == "model_retry" and e["phase"] == "waiting"]
    assert len(waiting) == 1
    assert waiting[0]["reason"] == "rate_limited"
    assert waiting[0]["delay_ms"] == 3000


def test_429_retry_after_exceeding_remaining_budget_fails_immediately_with_retry_after():
    sleeps: list[float] = []

    async def fake_sleep(delay: float, _abort_event):
        sleeps.append(delay)
        return False

    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                _openai_error(RateLimitError, 429, code="rate_limit_exceeded", headers={"Retry-After": "1200"}),
            ]
        )
        session = _make_session(model)
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0),
            sleep=fake_sleep,
        ):
            with pytest.raises(RateLimitError) as exc_info:
                await session.send_message("长限流测试")
        return exc_info.value, session, model.calls

    err, session, calls = asyncio.run(scenario())
    assert calls == 1
    assert sleeps == []
    assert getattr(err, "retry_after", None) == 1200.0
    presented = present_session_error(err)
    assert presented.code == "rate_limited"
    assert "约 20 分钟后可再试" in presented.message
    assert session.last_error is not None
    assert "约 20 分钟后可再试" in session.last_error["message"]


def test_extract_retry_after_ms_and_http_date():
    err_ms = _openai_error(RateLimitError, 429, headers={"retry-after-ms": "2500"})
    assert extract_retry_after_seconds(err_ms) == pytest.approx(2.5)
    err_date = _openai_error(
        RateLimitError,
        429,
        headers={"Retry-After": "Mon, 14 Dec 2026 12:05:00 GMT"},
    )
    now = lambda: datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
    assert extract_retry_after_seconds(err_date, now_utc=now) == pytest.approx(300.0)


# ============================================================
# 6. 永久错误、内容审查、上下文超限、ModelInvocationTimeout、ModelOutputIntegrityError 不重试
# ============================================================


@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: _openai_error(NotFoundError, 404, code="model_not_found", message="model does not exist"),
        lambda: _openai_error(BadRequestError, 400, code="invalid_request_error", message="bad payload"),
        lambda: _openai_error(PermissionDeniedError, 403, code="insufficient_user_quota", message="no quota"),
        lambda: _openai_error(AuthenticationError, 401, code="invalid_api_key", message="bad key"),
        lambda: ContentFilterFinishReasonError(),
        lambda: _openai_error(BadRequestError, 400, message="Content Exists Risk"),
        lambda: ModelInvocationTimeout(limit_seconds=30.0),
        lambda: ModelOutputIntegrityError("model_output_empty"),
    ],
)
def test_non_retryable_errors_are_never_retried_by_node(error_factory):
    sleeps: list[float] = []

    async def fake_sleep(delay: float, _abort_event):
        sleeps.append(delay)
        return False

    async def scenario():
        err = error_factory()
        model = ScriptedRetryModel(steps=[err, AIMessage(content="must not run")])
        session = _make_session(model, wrapper_retries=3, wrapper_delays=[0, 0, 0])
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0),
            sleep=fake_sleep,
        ):
            try:
                await session.send_message("不可重试错误")
            except Exception as caught:
                return model.calls, type(caught)
        return model.calls, None

    calls, _caught_type = asyncio.run(scenario())
    assert calls == 1
    assert sleeps == []


def test_context_window_exceeded_uses_existing_compression_branch_not_model_retry():
    sleeps: list[float] = []

    async def fake_sleep(delay: float, _abort_event):
        sleeps.append(delay)
        return False

    async def scenario():
        err = _openai_error(
            BadRequestError,
            400,
            code="context_length_exceeded",
            message="This model's maximum context length is 8192 tokens.",
        )
        model = ScriptedRetryModel(steps=[err])
        session = _make_session(model)
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0),
            sleep=fake_sleep,
        ):
            with pytest.raises(BadRequestError):
                await session.send_message("超长上下文")
        return model.calls

    calls = asyncio.run(scenario())
    assert calls == 1
    assert sleeps == []


def test_present_session_error_keeps_permanent_errors_unchanged_even_with_retry_attrs():
    err = _openai_error(NotFoundError, 404, code="model_not_found", message="model does not exist")
    err.model_retry_elapsed_seconds = 180.0
    err.retry_after = 60.0
    presented = present_session_error(err)
    assert presented.code == "model_unavailable"
    assert presented.message == "当前账号不能使用该模型，换一个模型后再发送"
    assert "已自动重试" not in presented.message
    assert "可再试" not in presented.message


def test_reason_mapping_matches_wire_contract():
    assert classify_model_step_retry_reason(
        APIConnectionError(request=httpx.Request("POST", "https://example.com"))
    ) == "network_unavailable"
    assert classify_model_step_retry_reason(socket.gaierror("dns fail")) == "network_unavailable"
    assert classify_model_step_retry_reason(
        _openai_error(RateLimitError, 429, code="rate_limit_exceeded")
    ) == "rate_limited"
    assert classify_model_step_retry_reason(
        _openai_error(InternalServerError, 503)
    ) == "service_unavailable"
    assert classify_model_step_retry_reason(_overloaded_529()) == "service_unavailable"
    assert classify_model_step_retry_reason(
        APITimeoutError(request=httpx.Request("POST", "https://example.com"))
    ) == "timeout"
    assert classify_model_step_retry_reason(TimeoutError("no data")) == "timeout"

    partial_err = _openai_error(InternalServerError, 503)
    partial_err.llm_partial_stream_emitted = True
    partial_err.llm_retry_suppressed = True
    assert classify_model_step_retry_reason(partial_err) == "stream_interrupted"


# ============================================================
# 7. 可停止等待：非检查点 / 检查点 / request_termination / 外部 CancelledError
# ============================================================


@pytest.mark.parametrize("trigger", ["abort", "termination"])
def test_stop_during_retry_wait_non_checkpoint_exits_within_one_second_without_failed_turn(trigger):
    async def scenario():
        model = ScriptedRetryModel(
            steps=[_openai_error(InternalServerError, 503), AIMessage(content="unreachable")]
        )
        session = _make_session(model)
        events: list[dict[str, Any]] = []
        waiting_seen = asyncio.Event()

        async def callback(event: dict[str, Any]):
            events.append(event)
            if event["type"] == "model_retry" and event["phase"] == "waiting":
                waiting_seen.set()

        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=30, max_delay=30, jitter=0.0),
        ):
            task = asyncio.create_task(session.send_message("停止测试", event_callback=callback))
            await asyncio.wait_for(waiting_seen.wait(), timeout=2.0)
            started = time.monotonic()
            if trigger == "abort":
                await session.abort()
            else:
                session.request_termination()
            result = await asyncio.wait_for(task, timeout=1.0)
            elapsed = time.monotonic() - started
        return result, elapsed, session, events, model.calls

    result, elapsed, session, events, calls = asyncio.run(scenario())
    assert elapsed < 1.0
    assert calls == 1
    assert result == ""
    assert session.failed_turn is None
    assert session.status == "running"
    assert any(e["type"] == "model_retry" and e["phase"] == "resumed" for e in events)
    stream_ends = [e for e in events if e["type"] == "stream_end"]
    assert len(stream_ends) == 1
    assert stream_ends[0]["outcome"] == "cancelled"


def test_stop_during_retry_wait_checkpoint_mode_abandons_checkpoint_without_failed_turn(
    monkeypatch, tmp_path
):
    import src.agent.session as session_module

    async def scenario():
        async with native_saver("sqlite", tmp_path) as saver:
            install_saver(monkeypatch, saver)
            monkeypatch.setattr(session_module, "SESSIONS_DIR", tmp_path)
            monkeypatch.setattr(session_module, "_build_injection_content", lambda: ("", []))

            model = ScriptedRetryModel(
                steps=[_openai_error(InternalServerError, 503), AIMessage(content="unreachable")]
            )
            _wrap_llm_with_retry(model, {"max_retries": 3, "delays": [0, 0, 0]})
            session = AgentSession(session_type="main", agent_type="test")
            session._check_and_compress_messages = _no_op
            session.setup_graph(model, [])

            events: list[dict[str, Any]] = []
            waiting_seen = asyncio.Event()

            async def callback(event: dict[str, Any]):
                events.append(event)
                if event["type"] == "model_retry" and event["phase"] == "waiting":
                    waiting_seen.set()

            with override_model_retry_runtime(
                policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=30, max_delay=30, jitter=0.0),
            ):
                task = asyncio.create_task(session.send_message("检查点停止", event_callback=callback))
                await asyncio.wait_for(waiting_seen.wait(), timeout=2.0)
                started = time.monotonic()
                await session.abort()
                await asyncio.wait_for(task, timeout=1.0)
                elapsed = time.monotonic() - started

            assert elapsed < 1.0
            assert session.failed_turn is None
            assert session.session_checkpoint["abandoned"] is True
            with pytest.raises(CheckpointNotResumable):
                await session.resume_checkpoint()
            assert any(e["type"] == "model_retry" and e["phase"] == "resumed" for e in events)
            assert sum(1 for e in events if e["type"] == "stream_end") == 1

            # 中止后仍可正常发送新消息
            fresh_model = ScriptedRetryModel(steps=[AIMessage(content="新消息正常")])
            _wrap_llm_with_retry(fresh_model, {"max_retries": 0, "delays": []})
            session.setup_graph(fresh_model, [])
            assert await session.send_message("新输入") == "新消息正常"

    asyncio.run(scenario())


def test_external_task_cancellation_propagates_cancelled_error_unintercepted():
    async def scenario():
        model = ScriptedRetryModel(steps=[_openai_error(InternalServerError, 503)])
        session = _make_session(model)
        waiting_seen = asyncio.Event()

        async def callback(event: dict[str, Any]):
            if event["type"] == "model_retry" and event["phase"] == "waiting":
                waiting_seen.set()

        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=30, max_delay=30, jitter=0.0),
        ):
            task = asyncio.create_task(session.send_message("外部取消", event_callback=callback))
            await asyncio.wait_for(waiting_seen.wait(), timeout=2.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1.0)

    asyncio.run(scenario())


# ============================================================
# 8. 生效范围：Workflow、cron 及子会话、扩展会话、compressor 不启用节点重试
# ============================================================


def test_scope_exclusions_keep_wrapper_retry_and_disable_node_retry():
    manager = SessionManager()

    # Workflow 节点会话
    wf_session = AgentSession(session_type="sub", agent_type="writer", runtime_scope="workflow")
    assert should_enable_model_step_retry(wf_session) is False

    # Cron 会话及其子会话（沿 parent_id 向上）
    cron_root = AgentSession(session_id="cron-root", session_type="main", agent_type="main")
    cron_root._checkpoint_kind = "cron"
    cron_child = AgentSession(
        session_id="cron-child", session_type="sub", parent_id="cron-root", agent_type="helper",
    )
    cron_grandchild = AgentSession(
        session_id="cron-grandchild", session_type="sub", parent_id="cron-child", agent_type="helper",
    )
    for item in (cron_root, cron_child, cron_grandchild):
        item._checkpoint_manager = manager
        manager.sessions[item.session_id] = item
    assert should_enable_model_step_retry(cron_root) is False
    assert should_enable_model_step_retry(cron_child) is False
    assert should_enable_model_step_retry(cron_grandchild) is False

    # compressor
    comp_session = AgentSession(session_type="sub", agent_type="compressor", runtime_scope="interactive")
    assert should_enable_model_step_retry(comp_session) is False

    # 正常交互主会话 & 交互委派子会话
    main_session = AgentSession(session_id="main-1", session_type="main", agent_type="main")
    sub_session = AgentSession(
        session_id="sub-1", session_type="sub", parent_id="main-1", agent_type="helper",
    )
    main_session._checkpoint_manager = manager
    sub_session._checkpoint_manager = manager
    manager.sessions["main-1"] = main_session
    manager.sessions["sub-1"] = sub_session
    assert should_enable_model_step_retry(main_session) is True
    assert should_enable_model_step_retry(sub_session) is True


@pytest.mark.parametrize(
    "session_kwargs",
    [
        {"session_type": "sub", "runtime_scope": "workflow", "agent_type": "writer"},
        {"session_type": "main", "checkpoint_kind": "cron", "agent_type": "main"},
        {"session_type": "sub", "runtime_scope": "interactive", "agent_type": "compressor"},
    ],
)
def test_excluded_sessions_use_wrapper_retry_not_node_retry(session_kwargs):
    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                _openai_error(InternalServerError, 503),
                _openai_error(InternalServerError, 503),
                AIMessage(content="包装层恢复"),
            ]
        )
        session = _make_session(model, wrapper_retries=2, wrapper_delays=[0, 0], **session_kwargs)
        events: list[dict[str, Any]] = []

        async def callback(event: dict[str, Any]):
            events.append(event)

        reply = await session.send_message("范围测试", event_callback=callback)
        return reply, model.calls, events

    reply, calls, events = asyncio.run(scenario())
    assert reply == "包装层恢复"
    assert calls == 3  # 由 _wrap_llm_with_retry 完成 2 次重试
    assert not any(e["type"] == "model_retry" for e in events)


def test_max_retries_zero_still_attaches_streaming_tracker_and_error_markers():
    class PartialFailModel:
        calls = 0

        async def ainvoke(self, _input, *args, **kwargs):
            self.calls += 1
            config = args[0] if args else kwargs.get("config", {})
            for cb in config.get("callbacks", []):
                cb.on_llm_new_token("chunk")
            raise _openai_error(InternalServerError, 503)

        async def astream(self, _input, *args, **kwargs):
            yield "chunk"
            raise _openai_error(InternalServerError, 503)

    async def scenario():
        llm = _wrap_llm_with_retry(PartialFailModel(), {"max_retries": 0, "delays": []})
        with pytest.raises(InternalServerError) as exc_info:
            await llm.ainvoke("hi")
        return llm.calls, exc_info.value

    calls, err = asyncio.run(scenario())
    assert calls == 1
    assert getattr(err, "llm_partial_stream_emitted", None) is True
    assert getattr(err, "llm_provider_usage_status", None) == "unavailable_on_failed_attempt"


def test_suppress_llm_wrapper_retry_is_scoped_and_does_not_leak():
    class FailTwiceThenOk:
        calls = 0

        async def ainvoke(self, _input, *args, **kwargs):
            self.calls += 1
            if self.calls <= 2:
                raise _openai_error(InternalServerError, 503)
            return AIMessage(content="ok")

        async def astream(self, _input, *args, **kwargs):
            if False:
                yield None

    async def scenario():
        llm = _wrap_llm_with_retry(FailTwiceThenOk(), {"max_retries": 3, "delays": [0, 0, 0]})
        with suppress_llm_wrapper_retry(True):
            with pytest.raises(InternalServerError):
                await llm.ainvoke("scoped")
        assert llm.calls == 1
        # 退出作用域后恢复 3 次包装重试
        result = await llm.ainvoke("outside")
        return result.content, llm.calls

    content, calls = asyncio.run(scenario())
    assert content == "ok"
    assert calls == 3


# ============================================================
# 9. 截断纯函数用例（同 headless）
# ============================================================


def _tool_seg(status: str, run_id: str = "t1") -> dict[str, Any]:
    return {"type": "tool", "tool": {"run_id": run_id, "status": status, "name": "demo"}}


@pytest.mark.parametrize(
    ("segments", "expected"),
    [
        ([{"type": "text", "content": "a"}], []),
        (
            [_tool_seg("completed"), {"type": "reasoning", "content": "r"}, {"type": "text", "content": "t"}],
            [_tool_seg("completed")],
        ),
        ([_tool_seg("completed", "t1"), _tool_seg("building", "t2")], [_tool_seg("completed", "t1")]),
        ([{"type": "steer", "message": {"id": "s1"}}, {"type": "text", "content": "t"}], [{"type": "steer", "message": {"id": "s1"}}]),
        ([_tool_seg("running"), {"type": "reasoning", "content": "r"}], [_tool_seg("running")]),
        ([], []),
        ([_tool_seg("failed")], [_tool_seg("failed")]),
        ([_tool_seg("failed"), {"type": "text", "content": "partial"}], [_tool_seg("failed")]),
    ],
)
def test_truncate_retry_segments_pure_cases(segments, expected):
    original = json.loads(json.dumps(segments))
    assert truncate_retry_segments(segments) == expected
    assert segments == original  # 纯函数不修改入参


# ============================================================
# 10. 被守卫拦下的工具段为 failed，后续断流截断不越过它
# ============================================================


@pytest.mark.parametrize("delta_has_id", [True, False])
def test_guard_rejected_tool_segment_becomes_failed_and_survives_subsequent_retry_truncation(
    monkeypatch, delta_has_id
):
    async def forbidden_tool() -> str:
        raise AssertionError("Guard must block execution")

    tool = StructuredTool.from_function(coroutine=forbidden_tool, name="forbidden", description="Blocked")
    monkeypatch.setattr(tool_scope, "tool_matches_session", lambda _t, _ctx: False)

    async def fake_sleep(_delay: float, _abort_event):
        return False

    async def scenario():
        delta_chunk = {
            "index": 0,
            "name": "forbidden",
            "args": "{}",
            **({"id": "call-guarded"} if delta_has_id else {}),
        }
        model = ScriptedRetryModel(
            steps=[
                # 第 1 步：模型发起工具调用，将被守卫拦下（不产生 tool_start）
                {
                    "chunks": [
                        AIMessageChunk(
                            content="",
                            tool_call_chunks=[delta_chunk],
                        ),
                    ]
                },
                # 第 2 步：输出一半断流，触发 model_retry waiting(truncate=True)
                {
                    "chunks": ["断流半截文字"],
                    "error": APIConnectionError(
                        request=httpx.Request("POST", "https://example.com/v1/chat/completions")
                    ),
                },
                # 第 3 步：重试成功
                AIMessage(content="守卫拦截后的最终答复"),
            ]
        )
        # 当 delta 不带 id 时，模拟仅在聚合后带 tool_call id（ConversationSequencer
        # 仍应把未产生 tool_start 的 building 工具段按 tool_end 定型为 failed）
        if not delta_has_id:
            sequencer = ConversationSequencer()
            sequencer.apply({"type": "stream_start", "session_id": "s-guard-noid", "baseline_record_length": 0})
            sequencer.apply({
                "type": "tool_call_delta",
                "session_id": "s-guard-noid",
                "index": 0,
                "id": None,
                "name": "forbidden",
                "args_delta": "{}",
            })
            assert sequencer.get_active_stream("s-guard-noid")["segments"][0]["tool"]["status"] == "building"
            sequencer.apply({
                "type": "tool_end",
                "session_id": "s-guard-noid",
                "name": "forbidden",
                "run_id": "call-guarded",
                "result": "rejected by guard",
                "status": "failed",
            })
            sequencer.apply({"type": "token", "session_id": "s-guard-noid", "content": "断流半截文字"})
            sequencer.apply({
                "type": "model_retry",
                "session_id": "s-guard-noid",
                "phase": "waiting",
                "attempt": 1,
                "delay_ms": 1000,
                "retry_at": "2026-12-14T12:00:01.000Z",
                "reason": "stream_interrupted",
                "budget_remaining_ms": 899000,
                "truncate": True,
            })
            active = sequencer.get_active_stream("s-guard-noid")
            assert active is not None
            return "守卫拦截后的最终答复", [], [active["segments"]]

        session = _make_session(model, tools=[tool])
        sequencer = ConversationSequencer()
        events: list[dict[str, Any]] = []
        segments_after_truncate: list[list[dict[str, Any]]] = []

        async def callback(event: dict[str, Any]):
            sequencer.apply(event)
            events.append(dict(event))
            if event["type"] == "model_retry" and event.get("phase") == "waiting":
                active = sequencer.get_active_stream(session.session_id)
                assert active is not None
                segments_after_truncate.append(active["segments"])

        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0),
            sleep=fake_sleep,
        ):
            reply = await session.send_message("触发守卫", event_callback=callback, max_rounds=4)
        return reply, events, segments_after_truncate

    reply, events, segments_after_truncate = asyncio.run(scenario())
    assert reply == "守卫拦截后的最终答复"
    assert not any(e["type"] == "tool_start" for e in events)
    assert len(segments_after_truncate) == 1
    # 截断只弹出了“断流半截文字”，绝没有越过状态为 failed 的守卫工具段
    assert len(segments_after_truncate[0]) == 1
    seg = segments_after_truncate[0][0]
    assert seg["type"] == "tool"
    assert seg["tool"]["status"] == "failed"


# ============================================================
# 11. 快照 active_stream.retry 生命周期与 revision
# ============================================================


def test_snapshot_active_stream_retry_lifecycle():
    assert "model_retry" in REVISIONED_EVENT_TYPES
    sequencer = ConversationSequencer()
    session = SimpleNamespace(
        session_id="s-snap",
        record=[],
        status="streaming",
    )
    sequencer.apply({"type": "stream_start", "session_id": "s-snap", "baseline_record_length": 0})
    sequencer.apply({"type": "token", "session_id": "s-snap", "content": "半截"})
    waiting_event = {
        "type": "model_retry",
        "session_id": "s-snap",
        "phase": "waiting",
        "attempt": 1,
        "delay_ms": 1000,
        "retry_at": "2026-12-14T12:00:01.000Z",
        "reason": "service_unavailable",
        "budget_remaining_ms": 899000,
        "truncate": True,
    }
    sequencer.apply(waiting_event)
    assert waiting_event["revision"] == 3
    assert waiting_event["generation_id"]

    snap_waiting = build_conversation_snapshot(session, sequencer=sequencer)
    assert snap_waiting["active_stream"]["segments"] == []
    assert snap_waiting["active_stream"]["retry"] == {
        "attempt": 1,
        "delay_ms": 1000,
        "retry_at": "2026-12-14T12:00:01.000Z",
        "reason": "service_unavailable",
        "budget_remaining_ms": 899000,
    }

    # 即使没先收到 resumed，首个 token 也会清除 retry 状态
    sequencer.apply({"type": "token", "session_id": "s-snap", "content": "恢复"})
    snap_after_token = build_conversation_snapshot(session, sequencer=sequencer)
    assert snap_after_token["active_stream"]["retry"] is None
    assert snap_after_token["active_stream"]["segments"] == [{"type": "text", "content": "恢复"}]

    # waiting -> resumed 也会清为 None
    sequencer.apply({**waiting_event, "attempt": 2})
    assert sequencer.get_active_stream("s-snap")["retry"]["attempt"] == 2
    sequencer.apply({
        "type": "model_retry",
        "session_id": "s-snap",
        "phase": "resumed",
        "attempt": 2,
        "delay_ms": None,
        "retry_at": None,
        "reason": "service_unavailable",
        "budget_remaining_ms": 897000,
        "truncate": False,
    })
    assert sequencer.get_active_stream("s-snap")["retry"] is None


# ============================================================
# 12. 宿主 emit("model_retry", ...) 与能力探测
# ============================================================


def test_session_host_accepts_model_retry_and_exposes_supported_events(tmp_path, monkeypatch):
    import src.config as config

    monkeypatch.setattr(config, "CLI_SESSIONS_DIR", tmp_path / "cli-sessions")
    session = AgentSession(session_type="main", agent_type="test", workspace_path=str(tmp_path))
    emitted: list[dict[str, Any]] = []

    async def capture(event: dict[str, Any]):
        emitted.append(event)

    session._current_event_callback = capture
    host = SessionHost(session, append_prompt="", workspace_path=str(tmp_path))

    assert "model_retry" in host.supported_events
    assert isinstance(host.supported_events, frozenset)

    payload = {
        "type": "model_retry",
        "phase": "waiting",
        "attempt": 1,
        "delay_ms": None,
        "retry_at": None,
        "reason": "service_unavailable",
        "budget_remaining_ms": None,
        "truncate": True,
    }
    asyncio.run(host.emit(payload))
    assert len(emitted) == 1
    assert emitted[0]["type"] == "model_retry"
    assert emitted[0]["session_id"] == session.session_id
    assert emitted[0]["phase"] == "waiting"


# ============================================================
# 13. 用量：断流重试成功后 token_usage 不被 0 覆盖
# ============================================================


def test_partial_stream_retry_success_keeps_real_token_usage_not_overwritten_by_zero():
    async def fake_sleep(_delay: float, _abort_event):
        return False

    async def scenario():
        success_usage = {"input_tokens": 120, "output_tokens": 45, "total_tokens": 165}
        model = ScriptedRetryModel(
            steps=[
                {
                    "chunks": ["半截无用量"],
                    "error": APIConnectionError(
                        request=httpx.Request("POST", "https://example.com/v1/chat/completions")
                    ),
                },
                {
                    "chunks": [
                        AIMessageChunk(
                            content="完整答复",
                            usage_metadata=success_usage,
                            response_metadata={
                                "token_usage": {
                                    "prompt_tokens": 120,
                                    "completion_tokens": 45,
                                    "total_tokens": 165,
                                }
                            },
                        )
                    ]
                },
            ]
        )
        session = _make_session(model)
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0),
            sleep=fake_sleep,
        ):
            reply = await session.send_message("用量保护测试")
        return reply, session

    reply, session = asyncio.run(scenario())
    assert reply == "完整答复"
    assert session.token_usage is not None
    assert session.token_usage["api"]["prompt_tokens"] == 120
    assert session.token_usage["api"]["completion_tokens"] == 45
    assert session.token_usage["api"]["total_tokens"] == 165
    assert session.token_usage["api"]["usage_status"] == "complete"


# ============================================================
# 14. 配置键默认值与覆盖读取
# ============================================================


def test_model_manager_get_retry_config_defaults_and_overrides():
    manager = ModelManager.__new__(ModelManager)
    manager.config = {}
    assert manager.get_retry_config() == {
        "max_retries": 3,
        "delays": [5, 15, 30],
        "budget_seconds": 900,
        "initial_delay": 1,
        "max_delay": 30,
        "jitter": 0.2,
        "stream_interrupt_limit": 5,
    }
    manager.config = {
        "retry": {
            "budget_seconds": 120,
            "initial_delay": 2,
            "max_delay": 15,
            "jitter": 0.1,
            "stream_interrupt_limit": 3,
        }
    }
    cfg = manager.get_retry_config()
    assert cfg["budget_seconds"] == 120
    assert cfg["initial_delay"] == 2
    assert cfg["max_delay"] == 15
    assert cfg["jitter"] == 0.1
    assert cfg["stream_interrupt_limit"] == 3
    assert cfg["max_retries"] == 3
    assert cfg["delays"] == [5, 15, 30]


# ============================================================
# 15. 未归类非永久错误（输出前按 max_retries 限次重试；输出后不重试；与 503 独立计数）
# ============================================================


def test_unclassified_runtime_error_three_times_then_success_recovers():
    sleeps: list[float] = []

    async def fake_sleep(delay: float, _abort_event):
        sleeps.append(delay)
        return False

    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                RuntimeError("relay glitch 1"),
                RuntimeError("relay glitch 2"),
                RuntimeError("relay glitch 3"),
                AIMessage(content="未归类错误 3 次后成功"),
            ]
        )
        session = _make_session(model)
        events: list[dict[str, Any]] = []

        async def callback(event: dict[str, Any]):
            events.append(event)

        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(
                budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0, unclassified_max_retries=3,
            ),
            sleep=fake_sleep,
        ):
            reply = await session.send_message("未归类 3 次恢复", event_callback=callback)
        return reply, model.calls, events

    reply, calls, events = asyncio.run(scenario())
    assert reply == "未归类错误 3 次后成功"
    assert calls == 4
    assert sleeps == [1.0, 2.0, 4.0]
    waiting = [e for e in events if e["type"] == "model_retry" and e["phase"] == "waiting"]
    assert len(waiting) == 3
    assert all(e["reason"] == "service_unavailable" for e in waiting)


def test_unclassified_runtime_error_four_times_fails_on_fourth():
    sleeps: list[float] = []

    async def fake_sleep(delay: float, _abort_event):
        sleeps.append(delay)
        return False

    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                RuntimeError("relay glitch 1"),
                RuntimeError("relay glitch 2"),
                RuntimeError("relay glitch 3"),
                RuntimeError("relay glitch 4"),
                AIMessage(content="unreachable"),
            ]
        )
        session = _make_session(model)
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(
                budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0, unclassified_max_retries=3,
            ),
            sleep=fake_sleep,
        ):
            with pytest.raises(RuntimeError, match="relay glitch 4"):
                await session.send_message("未归类 4 次失败")
        return model.calls

    calls = asyncio.run(scenario())
    assert calls == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_unclassified_and_503_mixed_use_independent_counters():
    sleeps: list[float] = []

    async def fake_sleep(delay: float, _abort_event):
        sleeps.append(delay)
        return False

    async def scenario_succeed():
        # 3 次未归类 RuntimeError 与 2 次已归类 503 混合，互不消耗对方额度，最终成功
        model = ScriptedRetryModel(
            steps=[
                RuntimeError("unclassified 1"),
                _openai_error(InternalServerError, 503),
                RuntimeError("unclassified 2"),
                _openai_error(InternalServerError, 503),
                RuntimeError("unclassified 3"),
                _openai_error(InternalServerError, 503),
                AIMessage(content="混合恢复"),
            ]
        )
        session = _make_session(model)
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(
                budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0, unclassified_max_retries=3,
            ),
            sleep=fake_sleep,
        ):
            reply = await session.send_message("混合恢复测试")
        return reply, model.calls

    reply, calls = asyncio.run(scenario_succeed())
    assert reply == "混合恢复"
    assert calls == 7
    assert len(sleeps) == 6

    async def scenario_fail_on_fourth_unclassified():
        # 夹杂 503 不清零未归类计数，第 4 次 RuntimeError 触发上限失败
        model = ScriptedRetryModel(
            steps=[
                RuntimeError("unclassified 1"),
                _openai_error(InternalServerError, 503),
                RuntimeError("unclassified 2"),
                RuntimeError("unclassified 3"),
                _openai_error(InternalServerError, 503),
                RuntimeError("unclassified 4"),
                AIMessage(content="unreachable"),
            ]
        )
        session = _make_session(model)
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(
                budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0, unclassified_max_retries=3,
            ),
            sleep=fake_sleep,
        ):
            with pytest.raises(RuntimeError, match="unclassified 4"):
                await session.send_message("混合超限测试")
        return model.calls

    assert asyncio.run(scenario_fail_on_fourth_unclassified()) == 6


def test_unclassified_error_after_partial_stream_is_not_retried():
    async def fake_sleep(_delay: float, _abort_event):
        return False

    async def scenario():
        model = ScriptedRetryModel(
            steps=[
                {"chunks": ["半截输出"], "error": RuntimeError("post-stream unclassified")},
                AIMessage(content="unreachable"),
            ]
        )
        session = _make_session(model)
        with override_model_retry_runtime(
            policy=ModelStepRetryPolicy(
                budget_seconds=900, initial_delay=1, max_delay=30, jitter=0.0, unclassified_max_retries=3,
            ),
            sleep=fake_sleep,
        ):
            with pytest.raises(RuntimeError, match="post-stream unclassified"):
                await session.send_message("输出后未归类错误")
        return model.calls

    assert asyncio.run(scenario()) == 1


def test_unmatched_tool_end_is_ignored_without_appending_segment():
    sequencer = ConversationSequencer()
    sequencer.apply({"type": "stream_start", "session_id": "s-unmatched", "baseline_record_length": 0})
    sequencer.apply({"type": "token", "session_id": "s-unmatched", "content": "hello"})
    sequencer.apply({
        "type": "tool_end",
        "session_id": "s-unmatched",
        "name": "ghost_tool",
        "run_id": "ghost-call-1",
        "result": "ignored",
        "status": "failed",
    })
    active = sequencer.get_active_stream("s-unmatched")
    assert active is not None
    assert active["segments"] == [{"type": "text", "content": "hello"}]

