"""LangGraph llm 节点单层模型自动重试、预算控制与流式复位辅助模块。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import errno
import logging
import math
import random
import socket
import time
from typing import Any

import httpcore
import httpx
from langchain_core.callbacks.manager import adispatch_custom_event
import openai

from src.agent.session_errors import is_content_exists_risk_error
from src.compression.errors import ContextWindowExceededError
from src.core.model_output_integrity import ModelOutputIntegrityError
from src.core.model_timeout import ModelInvocationTimeout
from src.core.moderation_recovery import is_moderation_transport_error
from src.core.provider_errors import (
    _extract_error_code,
    _extract_status_code,
    is_permanent_provider_error,
)
from src.core.tool_execution import wait_managed_model_exit

logger = logging.getLogger(__name__)

MODEL_RETRY = "model_retry"

RETRY_REASON_RATE_LIMITED = "rate_limited"
RETRY_REASON_SERVICE_UNAVAILABLE = "service_unavailable"
RETRY_REASON_TIMEOUT = "timeout"
RETRY_REASON_STREAM_INTERRUPTED = "stream_interrupted"
RETRY_REASON_NETWORK_UNAVAILABLE = "network_unavailable"

DEFAULT_RETRY_BUDGET_SECONDS = 900.0
DEFAULT_RETRY_INITIAL_DELAY = 1.0
DEFAULT_RETRY_MAX_DELAY = 30.0
DEFAULT_RETRY_JITTER = 0.2
DEFAULT_STREAM_INTERRUPT_LIMIT = 5
DEFAULT_UNCLASSIFIED_MAX_RETRIES = 3

_RATE_LIMIT_CODES = frozenset({
    "rate_limit_exceeded",
    "rate_limited",
    "too_many_requests",
})
_SERVER_ERROR_CODES = frozenset({
    "internal_server_error",
    "service_unavailable",
    "overloaded_error",
    "server_error",
    "bad_gateway",
    "gateway_timeout",
})
_TIMEOUT_CODES = frozenset({
    "timeout",
    "request_timeout",
    "stream_timeout",
})
_NETWORK_CODES = frozenset({
    "api_connection_error",
    "connection_error",
    "network_unavailable",
})
_MODERATION_CODES = frozenset({
    "content_filter",
    "content_safety",
    "upstream_moderation",
    "moderation_recovery_denied",
})
_RATE_LIMIT_EXC_NAMES = frozenset({"ratelimiterror"})
_SERVER_EXC_NAMES = frozenset({
    "internalservererror",
    "serviceunavailableerror",
    "serviceunavailable",
    "overloadederror",
})
_TIMEOUT_EXC_NAMES = frozenset({
    "apitimeouterror",
    "readtimeout",
    "connecttimeout",
    "writetimeout",
    "pooltimeout",
    "streamchunktimeouterror",
})
_NETWORK_EXC_NAMES = frozenset({
    "apiconnectionerror",
    "connecterror",
    "networkerror",
    "proxyerror",
    "readerror",
    "writeerror",
    "remoteprotocolerror",
    "closeerror",
    "streamerror",
    "transporterror",
    "protocolerror",
    "websocketconnectionclosederror",
})
_NETWORK_ERRNOS = frozenset(
    code
    for name in (
        "ENETUNREACH",
        "EHOSTUNREACH",
        "ENETDOWN",
        "ECONNREFUSED",
        "ECONNRESET",
        "ECONNABORTED",
        "ETIMEDOUT",
        "EPIPE",
        "ENOTCONN",
        "ESHUTDOWN",
    )
    if (code := getattr(errno, name, None)) is not None
)


class ModelRetryAborted(Exception):
    """等模型回复或退避等待期间收到会话停止信号时抛出的内部中止异常。"""

    _model_retry_aborted = True


def is_model_retry_aborted(error: BaseException) -> bool:
    """识别直接或被 LangGraph / ExceptionGroup 包装的 ModelRetryAborted。"""
    if isinstance(error, asyncio.CancelledError):
        return False
    visited: set[int] = set()
    stack: list[BaseException] = [error]
    while stack:
        current = stack.pop()
        ident = id(current)
        if ident in visited:
            continue
        visited.add(ident)
        if isinstance(current, asyncio.CancelledError):
            return False
        if isinstance(current, ModelRetryAborted) or getattr(current, "_model_retry_aborted", False) is True:
            return True
        if isinstance(current, BaseExceptionGroup):
            if any(isinstance(sub, asyncio.CancelledError) for sub in current.exceptions):
                return False
            stack.extend(current.exceptions)
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
    return False


async def run_unless_aborted(
    abort_signal: asyncio.Event | None,
    function: Callable[..., Awaitable[Any]],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """等待一次模型调用；abort_signal 先到时取消调用，等它退出后抛 ModelRetryAborted。

    没有信号时直接等待。调用先完成时原样返回或抛出它的结果。外层取消由 await
    转给调用，仍以 CancelledError 抛出，优先于停止信号。停止不能以 CancelledError
    漏出去：astream_events 会吞掉图任务的取消，主循环就看不到这次停止。
    """
    if abort_signal is None:
        return await function(*args, **kwargs)
    if abort_signal.is_set():
        raise ModelRetryAborted()

    owner = asyncio.current_task()
    cancels_before = owner.cancelling()
    call = asyncio.ensure_future(function(*args, **kwargs))
    waiter = asyncio.create_task(abort_signal.wait())
    interrupted = False

    def interrupt(_done: asyncio.Task) -> None:
        nonlocal interrupted
        if abort_signal.is_set() and not call.done():
            interrupted = True
            call.cancel()

    waiter.add_done_callback(interrupt)
    try:
        result = await call
    except asyncio.CancelledError:
        # 调用自己看到停止标志时也会抛 CancelledError，可能早于 interrupt。
        if owner.cancelling() > cancels_before or not abort_signal.is_set():
            raise
        interrupted = True
    except Exception:
        if not interrupted:
            raise
    finally:
        waiter.cancel()
    if not interrupted:
        return result
    if owner.cancelling() > cancels_before:
        raise asyncio.CancelledError()
    await wait_managed_model_exit()
    raise ModelRetryAborted()


@dataclass(frozen=True)
class ModelStepRetryPolicy:
    budget_seconds: float = DEFAULT_RETRY_BUDGET_SECONDS
    initial_delay: float = DEFAULT_RETRY_INITIAL_DELAY
    max_delay: float = DEFAULT_RETRY_MAX_DELAY
    jitter: float = DEFAULT_RETRY_JITTER
    stream_interrupt_limit: int = DEFAULT_STREAM_INTERRUPT_LIMIT
    unclassified_max_retries: int = DEFAULT_UNCLASSIFIED_MAX_RETRIES


@dataclass(frozen=True)
class RetryPlan:
    attempt: int
    delay_seconds: float
    delay_ms: int
    retry_at: str
    reason: str
    budget_remaining_ms: int

    def waiting_payload(self) -> dict[str, Any]:
        return {
            "phase": "waiting",
            "attempt": self.attempt,
            "delay_ms": self.delay_ms,
            "retry_at": self.retry_at,
            "reason": self.reason,
            "budget_remaining_ms": self.budget_remaining_ms,
            "truncate": True,
        }

    def resumed_payload(self, *, budget_remaining_ms: int) -> dict[str, Any]:
        return {
            "phase": "resumed",
            "attempt": self.attempt,
            "delay_ms": None,
            "retry_at": None,
            "reason": self.reason,
            "budget_remaining_ms": budget_remaining_ms,
            "truncate": False,
        }


def _utc_iso_ms(dt: datetime) -> str:
    utc = dt.astimezone(timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc.microsecond // 1000:03d}Z"


def _non_negative_float(value: Any, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    result = float(value)
    if not math.isfinite(result) or result < 0:
        return default
    return result


def _positive_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return default
    return value


def _non_negative_int(value: Any, default: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


def load_model_step_retry_policy(
    retry_config: Mapping[str, Any] | None = None,
) -> ModelStepRetryPolicy:
    """从 ModelManager.get_retry_config() 读取节点重试配置，缺省键回退默认值。"""
    source = retry_config
    if source is None:
        try:
            from src.core.model_manager import get_model_manager
            source = get_model_manager().get_retry_config()
        except Exception:
            source = {}
    if not isinstance(source, Mapping):
        source = {}
    return ModelStepRetryPolicy(
        budget_seconds=_non_negative_float(
            source.get("budget_seconds"), DEFAULT_RETRY_BUDGET_SECONDS,
        ),
        initial_delay=_non_negative_float(
            source.get("initial_delay"), DEFAULT_RETRY_INITIAL_DELAY,
        ),
        max_delay=_non_negative_float(
            source.get("max_delay"), DEFAULT_RETRY_MAX_DELAY,
        ),
        jitter=_non_negative_float(
            source.get("jitter"), DEFAULT_RETRY_JITTER,
        ),
        stream_interrupt_limit=_positive_int(
            source.get("stream_interrupt_limit"), DEFAULT_STREAM_INTERRUPT_LIMIT,
        ),
        unclassified_max_retries=_non_negative_int(
            source.get("max_retries"), DEFAULT_UNCLASSIFIED_MAX_RETRIES,
        ),
    )


def _set_error_attr(error: Exception, name: str, value: Any) -> None:
    try:
        setattr(error, name, value)
    except (AttributeError, TypeError):
        pass


class ModelRetryBudget:
    """单回合共用预算：只扣减失败尝试耗时与计划退避时长，工具与成功调用不扣。"""

    def __init__(
        self,
        policy: ModelStepRetryPolicy,
        *,
        clock: Callable[[], float] | None = None,
        now_utc: Callable[[], datetime] | None = None,
        sleep: Callable[[float, asyncio.Event | None], Awaitable[bool]] | None = None,
        jitter_fn: Callable[[float, float], float] | None = None,
    ) -> None:
        self.policy = policy
        self.budget_seconds = float(policy.budget_seconds)
        self.remaining_seconds = float(policy.budget_seconds)
        self.elapsed_seconds = 0.0
        self.retry_count = 0
        self.consecutive_stream_interrupts = 0
        self.consecutive_unclassified_errors = 0
        self._clock = clock
        self._now_utc = now_utc
        self._sleep = sleep
        self._jitter_fn = jitter_fn

    def now(self) -> float:
        if self._clock is not None:
            return float(self._clock())
        return time.monotonic()

    def utc_now(self) -> datetime:
        if self._now_utc is not None:
            return self._now_utc()
        return datetime.now(timezone.utc)

    def record_success(self) -> None:
        self.consecutive_stream_interrupts = 0
        self.consecutive_unclassified_errors = 0

    def _consume(self, seconds: float) -> None:
        spent = max(0.0, float(seconds))
        self.elapsed_seconds += spent
        self.remaining_seconds = max(0.0, self.remaining_seconds - spent)

    def compute_delay(
        self,
        *,
        consecutive_attempt: int,
        retry_after: float | None,
    ) -> float:
        if retry_after is not None:
            return max(0.0, float(retry_after))
        base = min(
            self.policy.initial_delay * (2 ** max(0, consecutive_attempt - 1)),
            self.policy.max_delay,
        )
        jitter = self.policy.jitter
        if jitter > 0:
            draw = self._jitter_fn if self._jitter_fn is not None else random.uniform
            factor = 1.0 + float(draw(-jitter, jitter))
            return max(0.0, base * factor)
        return max(0.0, base)

    def plan_retry(
        self,
        error: Exception,
        *,
        reason: str,
        consecutive_attempt: int,
        attempt_elapsed: float,
        unclassified: bool = False,
    ) -> RetryPlan | None:
        if self.budget_seconds <= 0:
            return None
        attempt_cost = max(0.0, float(attempt_elapsed))

        if reason == RETRY_REASON_STREAM_INTERRUPTED:
            self.consecutive_stream_interrupts += 1
            if self.consecutive_stream_interrupts >= self.policy.stream_interrupt_limit:
                self._consume(attempt_cost)
                if self.retry_count > 0 or self.elapsed_seconds > 0:
                    _set_error_attr(error, "model_retry_elapsed_seconds", self.elapsed_seconds)
                return None

        if unclassified:
            self.consecutive_unclassified_errors += 1
            if self.consecutive_unclassified_errors > self.policy.unclassified_max_retries:
                self._consume(attempt_cost)
                if self.retry_count > 0 or self.elapsed_seconds > 0:
                    _set_error_attr(error, "model_retry_elapsed_seconds", self.elapsed_seconds)
                return None

        retry_after = extract_retry_after_seconds(error, now_utc=self.utc_now)
        remaining_after_attempt = max(0.0, self.remaining_seconds - attempt_cost)
        delay = self.compute_delay(
            consecutive_attempt=consecutive_attempt,
            retry_after=retry_after,
        )

        if retry_after is not None and delay > remaining_after_attempt:
            _set_error_attr(error, "retry_after", delay)
            if self.retry_count > 0:
                self._consume(attempt_cost)
                _set_error_attr(error, "model_retry_elapsed_seconds", self.elapsed_seconds)
            return None

        if remaining_after_attempt <= 0 or delay > remaining_after_attempt:
            self._consume(attempt_cost)
            _set_error_attr(error, "model_retry_elapsed_seconds", self.elapsed_seconds)
            return None

        self._consume(attempt_cost + delay)
        self.retry_count += 1
        retry_at = _utc_iso_ms(self.utc_now() + timedelta(seconds=delay))
        return RetryPlan(
            attempt=consecutive_attempt,
            delay_seconds=delay,
            delay_ms=int(round(delay * 1000)),
            retry_at=retry_at,
            reason=reason,
            budget_remaining_ms=int(round(self.remaining_seconds * 1000)),
        )

    async def wait(
        self,
        delay_seconds: float,
        abort_event: asyncio.Event | None,
    ) -> bool:
        """等待退避时长；被停止信号唤醒返回 True，正常到期返回 False。"""
        if abort_event is not None and abort_event.is_set():
            return True
        if self._sleep is not None:
            return bool(await self._sleep(delay_seconds, abort_event))
        if abort_event is None:
            await asyncio.sleep(delay_seconds)
            return False
        try:
            await asyncio.wait_for(abort_event.wait(), timeout=delay_seconds)
            return True
        except asyncio.TimeoutError:
            return abort_event.is_set()


_MODEL_RETRY_BUDGET: ContextVar[ModelRetryBudget | None] = ContextVar(
    "determinflow_model_retry_budget",
    default=None,
)
_RUNTIME_HOOKS: ContextVar[dict[str, Any] | None] = ContextVar(
    "determinflow_model_retry_hooks",
    default=None,
)


def active_model_retry_budget() -> ModelRetryBudget | None:
    return _MODEL_RETRY_BUDGET.get()


def bind_model_retry_budget(budget: ModelRetryBudget | None) -> Token:
    return _MODEL_RETRY_BUDGET.set(budget)


def reset_model_retry_budget(token: Token) -> None:
    _MODEL_RETRY_BUDGET.reset(token)


@contextmanager
def override_model_retry_runtime(
    *,
    policy: ModelStepRetryPolicy | None = None,
    clock: Callable[[], float] | None = None,
    now_utc: Callable[[], datetime] | None = None,
    sleep: Callable[[float, asyncio.Event | None], Awaitable[bool]] | None = None,
    jitter_fn: Callable[[float, float], float] | None = None,
):
    """测试注入用：覆写本上下文内新建预算对象的策略、时钟、睡眠与抖动。"""
    token = _RUNTIME_HOOKS.set({
        "policy": policy,
        "clock": clock,
        "now_utc": now_utc,
        "sleep": sleep,
        "jitter_fn": jitter_fn,
    })
    try:
        yield
    finally:
        _RUNTIME_HOOKS.reset(token)


def create_turn_retry_budget(
    retry_config: Mapping[str, Any] | None = None,
) -> ModelRetryBudget:
    hooks = _RUNTIME_HOOKS.get() or {}
    policy = hooks.get("policy") or load_model_step_retry_policy(retry_config)
    return ModelRetryBudget(
        policy,
        clock=hooks.get("clock"),
        now_utc=hooks.get("now_utc"),
        sleep=hooks.get("sleep"),
        jitter_fn=hooks.get("jitter_fn"),
    )


def _has_cron_ancestor(session: Any) -> bool:
    from src.agent.session_checkpoint import checkpoint_kind

    if checkpoint_kind(session) == "cron":
        return True
    manager = getattr(session, "_checkpoint_manager", None)
    visited: set[str] = set()
    sid = getattr(session, "session_id", None)
    if isinstance(sid, str) and sid:
        visited.add(sid)
    parent_id = getattr(session, "parent_id", None)
    while isinstance(parent_id, str) and parent_id and parent_id not in visited:
        visited.add(parent_id)
        ancestor = None
        if manager is not None:
            sessions_map = getattr(manager, "sessions", None)
            if isinstance(sessions_map, dict):
                ancestor = sessions_map.get(parent_id)
            if ancestor is None:
                getter = getattr(manager, "get_session", None)
                if callable(getter):
                    try:
                        ancestor = getter(parent_id)
                    except Exception:
                        ancestor = None
        if ancestor is None:
            break
        if checkpoint_kind(ancestor) == "cron":
            return True
        parent_id = getattr(ancestor, "parent_id", None)
    return False


def should_enable_model_step_retry(
    session: Any,
    *,
    agent_type: str | None = None,
) -> bool:
    """对交互主会话及其非 cron、非 compressor 子会话启用节点重试。"""
    if session is None:
        return False
    effective_agent = agent_type if agent_type is not None else getattr(session, "agent_type", None)
    if effective_agent == "compressor" or getattr(session, "agent_type", None) == "compressor":
        return False
    from src.agent.session_scope import is_interactive_delegated_sub, is_interactive_main
    if not (is_interactive_main(session) or is_interactive_delegated_sub(session)):
        return False
    if _has_cron_ancestor(session):
        return False
    return True


def _header_value(headers: Any, target_name: str) -> str | None:
    if headers is None:
        return None
    target_lower = target_name.lower()
    getter = getattr(headers, "get", None)
    if callable(getter):
        direct = getter(target_name)
        if direct is None:
            direct = getter(target_lower)
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
    items = getattr(headers, "items", None)
    if callable(items):
        for key, value in items():
            if isinstance(key, str) and key.lower() == target_lower:
                text = str(value).strip()
                if text:
                    return text
    return None


def extract_retry_after_seconds(
    error: Exception,
    *,
    now_utc: Callable[[], datetime] | None = None,
) -> float | None:
    """从响应头或异常属性提取 Retry-After / retry-after-ms（返回秒）。"""
    header_sources = (
        getattr(getattr(error, "response", None), "headers", None),
        getattr(error, "headers", None),
    )
    for headers in header_sources:
        raw_ms = _header_value(headers, "retry-after-ms")
        if raw_ms is not None:
            try:
                ms = float(raw_ms)
            except ValueError:
                ms = math.nan
            if math.isfinite(ms) and ms >= 0:
                return ms / 1000.0
        raw = _header_value(headers, "retry-after")
        if raw is not None:
            try:
                seconds = float(raw)
            except ValueError:
                seconds = math.nan
            if math.isfinite(seconds) and seconds >= 0:
                return seconds
            try:
                target_dt = parsedate_to_datetime(raw)
            except (TypeError, ValueError):
                target_dt = None
            if target_dt is not None:
                if target_dt.tzinfo is None:
                    target_dt = target_dt.replace(tzinfo=timezone.utc)
                now = now_utc() if now_utc is not None else datetime.now(timezone.utc)
                return max(0.0, (target_dt - now).total_seconds())

    for attr in ("retry_after", "retry_after_seconds"):
        candidate = getattr(error, attr, None)
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            val = float(candidate)
            if math.isfinite(val) and val >= 0:
                return val
    return None


def _exception_chain(error: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    visited: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, ModelInvocationTimeout):
        return False
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException, httpcore.TimeoutException)):
        return True
    return type(exc).__name__.lower() in _TIMEOUT_EXC_NAMES


def _is_network_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            socket.gaierror,
            ConnectionError,
            httpx.TransportError,
            httpx.StreamError,
            httpcore.NetworkError,
            httpcore.ProtocolError,
            httpcore.ProxyError,
            openai.APIConnectionError,
        ),
    ):
        return not _is_timeout_error(exc)
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in _NETWORK_ERRNOS:
        return True
    return type(exc).__name__.lower() in _NETWORK_EXC_NAMES


def classify_model_step_retry(error: Exception) -> tuple[str, bool] | None:
    """判断异常是否允许节点重试，返回 (reason, is_unclassified) 或 None。

    输出开始前的未归类非永久错误按 service_unavailable 重试（受单独连续次数上限约束）；
    输出开始后的未归类错误不重试。
    """
    if isinstance(
        error,
        (
            ModelRetryAborted,
            ContextWindowExceededError,
            ModelInvocationTimeout,
            ModelOutputIntegrityError,
            openai.ContentFilterFinishReasonError,
        ),
    ):
        return None
    if is_content_exists_risk_error(error) or is_moderation_transport_error(error):
        return None
    if getattr(error, "llm_recovery_submission", False):
        return None

    raw_code = _extract_error_code(error)
    if raw_code in _MODERATION_CODES:
        return None
    if is_permanent_provider_error(error):
        return None

    partial_stream_emitted = bool(getattr(error, "llm_partial_stream_emitted", False))
    if getattr(error, "llm_retry_suppressed", False):
        if not partial_stream_emitted:
            return None

    status_code = _extract_status_code(error)
    exc_name = type(error).__name__.lower()
    chain = _exception_chain(error)
    if any(isinstance(item, ModelInvocationTimeout) for item in chain):
        return None

    base_reason: str | None = None
    if (
        status_code == 429
        or exc_name in _RATE_LIMIT_EXC_NAMES
        or raw_code in _RATE_LIMIT_CODES
    ):
        base_reason = RETRY_REASON_RATE_LIMITED
    elif (
        (status_code is not None and status_code >= 500)
        or exc_name in _SERVER_EXC_NAMES
        or raw_code in _SERVER_ERROR_CODES
    ):
        base_reason = RETRY_REASON_SERVICE_UNAVAILABLE
    elif (
        status_code == 408
        or raw_code in _TIMEOUT_CODES
        or any(_is_timeout_error(item) for item in chain)
    ):
        base_reason = RETRY_REASON_TIMEOUT
    elif (
        raw_code in _NETWORK_CODES
        or any(_is_network_error(item) for item in chain)
    ):
        base_reason = RETRY_REASON_NETWORK_UNAVAILABLE
    elif partial_stream_emitted and (
        isinstance(error, openai.APIError)
        or type(error).__module__.startswith("anthropic")
        or exc_name == "apierror"
    ):
        base_reason = RETRY_REASON_SERVICE_UNAVAILABLE

    if base_reason is None:
        if partial_stream_emitted:
            return None
        return (RETRY_REASON_SERVICE_UNAVAILABLE, True)
    if partial_stream_emitted:
        return (RETRY_REASON_STREAM_INTERRUPTED, False)
    return (base_reason, False)


def classify_model_step_retry_reason(error: Exception) -> str | None:
    """判断异常是否允许节点重试；允许时返回 wire-contract 五种 reason 之一，否则 None。"""
    classified = classify_model_step_retry(error)
    return classified[0] if classified is not None else None


async def dispatch_model_retry_event(payload: dict[str, Any]) -> None:
    """在 LangGraph 图内发出 model_retry 自定义事件；图外无父运行时跳过。"""
    try:
        await adispatch_custom_event(MODEL_RETRY, payload)
    except RuntimeError:
        return


async def handle_llm_node_retry_error(
    exc: Exception,
    *,
    budget: ModelRetryBudget,
    consecutive_attempt: int,
    attempt_started: float,
    session: Any,
    session_id: str,
    agent_type: str,
) -> bool:
    """评估异常、扣减预算、发出事件并执行可中止等待。返回 True 表示继续重试。"""
    classified = classify_model_step_retry(exc)
    if classified is None:
        return False
    reason, is_unclassified = classified

    abort_event = getattr(session, "_abort_event", None)
    if (abort_event is not None and abort_event.is_set()) or getattr(session, "_abort_requested", False):
        raise ModelRetryAborted()

    attempt_elapsed = max(0.0, budget.now() - attempt_started)
    plan = budget.plan_retry(
        exc,
        reason=reason,
        consecutive_attempt=consecutive_attempt,
        attempt_elapsed=attempt_elapsed,
        unclassified=is_unclassified,
    )
    if plan is None:
        return False

    logger.warning(
        "模型调用失败，%.1f 秒后重试 | session_id=%s | agent_type=%s | attempt=%d | reason=%s | budget_remaining_ms=%d | error=%s",
        plan.delay_seconds,
        session_id,
        agent_type,
        plan.attempt,
        plan.reason,
        plan.budget_remaining_ms,
        type(exc).__name__,
    )
    await dispatch_model_retry_event(plan.waiting_payload())
    aborted = await budget.wait(plan.delay_seconds, abort_event)
    await dispatch_model_retry_event(
        plan.resumed_payload(budget_remaining_ms=int(round(budget.remaining_seconds * 1000)))
    )
    if aborted:
        raise ModelRetryAborted()
    return True


def build_model_retry_wire_event(
    session_id: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """构造对外 model_retry 线协议事件（revision/generation_id 由发送路径分配）。"""
    phase = payload.get("phase")
    return {
        "type": MODEL_RETRY,
        "session_id": session_id,
        "phase": "resumed" if phase == "resumed" else "waiting",
        "attempt": payload.get("attempt"),
        "delay_ms": payload.get("delay_ms"),
        "retry_at": payload.get("retry_at"),
        "reason": payload.get("reason"),
        "budget_remaining_ms": payload.get("budget_remaining_ms"),
        "truncate": bool(payload.get("truncate", False)),
    }


def build_model_retry_resumed_event(
    session_id: str,
    waiting_payload: Mapping[str, Any],
) -> dict[str, Any]:
    """根据挂起的 waiting 载荷补发一条 phase=resumed，确保客户端清除重试状态。"""
    return {
        "type": MODEL_RETRY,
        "session_id": session_id,
        "phase": "resumed",
        "attempt": waiting_payload.get("attempt"),
        "delay_ms": None,
        "retry_at": None,
        "reason": waiting_payload.get("reason"),
        "budget_remaining_ms": waiting_payload.get("budget_remaining_ms"),
        "truncate": False,
    }
