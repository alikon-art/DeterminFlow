"""Stateless connect, no-data, and overall deadlines for one model invocation.

The product defaults are a 15 second connection bound, a 120 second no-data
bound that includes the first chunk, and an 1800 second bound for one model
invocation including Core retry waits. Environment variables can replace those
defaults:

- ``DETERMINFLOW_MODEL_CONNECT_TIMEOUT_SECONDS``
- ``DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS``
- ``DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS``

A blank, non-numeric, non-finite, or non-positive environment value falls back
to the default above. It does not disable the deadline or create an infinite
wait. A caller's explicit shorter timeout is preserved. A longer explicit
timeout is capped by the active policy so the uniform bound still holds.

The overall clock runs only while this task is awaiting the provider or a
retry sleep. It is not an ``asyncio.timeout`` context across ``yield``, so the
caller's post-yield work and the metering ``finally`` are outside that timer.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any, Mapping

import httpx

CONNECT_TIMEOUT_ENV = "DETERMINFLOW_MODEL_CONNECT_TIMEOUT_SECONDS"
NO_DATA_TIMEOUT_ENV = "DETERMINFLOW_MODEL_NO_DATA_TIMEOUT_SECONDS"
OVERALL_TIMEOUT_ENV = "DETERMINFLOW_MODEL_OVERALL_TIMEOUT_SECONDS"
LANGCHAIN_CHUNK_TIMEOUT_ENV = "LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S"
MODEL_TIMEOUT_ATTR = "_determinflow_model_timeouts"

DEFAULT_CONNECT_SECONDS = 15.0
DEFAULT_NO_DATA_SECONDS = 120.0
DEFAULT_OVERALL_SECONDS = 1800.0

_CLOCK: ContextVar["DeadlineClock | None"] = ContextVar(
    "determinflow_model_invocation_deadline",
    default=None,
)


class ModelInvocationTimeout(TimeoutError):
    """The whole model invocation, including retry waits, reached its deadline."""

    def __init__(self, *, limit_seconds: float) -> None:
        self.limit_seconds = limit_seconds
        self.code = "timeout"
        super().__init__(
            "model invocation exceeded the overall timeout of "
            f"{limit_seconds:.3f}s"
        )


@dataclass(frozen=True)
class ModelTimeoutPolicy:
    connect_seconds: float
    no_data_seconds: float
    overall_seconds: float


@dataclass(frozen=True)
class ModelTimeoutBounds:
    connect_seconds: float
    no_data_seconds: float
    overall_seconds: float
    # None keeps the historical reconstruction for in-process test doubles
    # that never install an HTTP timeout. Resolved clients always set both.
    write_seconds: float | None = None
    pool_seconds: float | None = None

    @property
    def httpx_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect_seconds,
            read=self.no_data_seconds,
            write=self.no_data_seconds if self.write_seconds is None else self.write_seconds,
            pool=self.connect_seconds if self.pool_seconds is None else self.pool_seconds,
        )


class DeadlineClock:
    """Monotonic budget for one invocation. It pauses while the caller runs."""

    def __init__(self, limit_seconds: float) -> None:
        if not math.isfinite(limit_seconds) or limit_seconds <= 0:
            raise ValueError("model invocation limit must be a finite positive number")
        self.limit_seconds = float(limit_seconds)
        self.remaining = float(limit_seconds)

    def consume(self, elapsed: float) -> None:
        if elapsed > 0:
            self.remaining = max(0.0, self.remaining - elapsed)

    async def bound(self, awaitable: Any) -> Any:
        """Await one provider step or retry sleep without spanning a yield."""
        if self.remaining <= 0:
            _close_unused(awaitable)
            raise ModelInvocationTimeout(limit_seconds=self.limit_seconds)
        started = time.monotonic()
        deadline = asyncio.timeout(self.remaining)
        try:
            async with deadline:
                return await awaitable
        except TimeoutError as exc:
            # asyncio.timeout turns its own cancellation into a bare
            # TimeoutError. A provider can raise that same type, or a
            # subclass such as a chunk timeout, before this deadline.
            # Only an expired context is the overall invocation limit.
            if type(exc) is TimeoutError and deadline.expired():
                raise ModelInvocationTimeout(limit_seconds=self.limit_seconds) from exc
            raise
        finally:
            self.consume(time.monotonic() - started)


def load_model_timeout_policy(
    environ: Mapping[str, str] | None = None,
) -> ModelTimeoutPolicy:
    """Return the active policy. Invalid environment values use the defaults."""
    source = os.environ if environ is None else environ
    return ModelTimeoutPolicy(
        connect_seconds=_environment_seconds(
            source, CONNECT_TIMEOUT_ENV, DEFAULT_CONNECT_SECONDS
        ),
        no_data_seconds=_environment_seconds(
            source, NO_DATA_TIMEOUT_ENV, DEFAULT_NO_DATA_SECONDS
        ),
        overall_seconds=_environment_seconds(
            source, OVERALL_TIMEOUT_ENV, DEFAULT_OVERALL_SECONDS
        ),
    )


def resolve_model_timeout_bounds(
    kwargs: Mapping[str, Any],
    environ: Mapping[str, str] | None = None,
) -> ModelTimeoutBounds:
    """Cap transport and overall bounds. Never widen an explicit shorter value."""
    source = os.environ if environ is None else environ
    policy = load_model_timeout_policy(source)
    explicit = kwargs.get("timeout")
    connect = _cap(policy.connect_seconds, _timeout_phase(explicit, "connect"))
    no_data = _cap(policy.no_data_seconds, _timeout_phase(explicit, "read"))
    no_data = _cap(no_data, _optional_caller_seconds(kwargs.get("stream_chunk_timeout"), "stream_chunk_timeout"))
    no_data = _cap(no_data, _optional_environment_seconds(source, LANGCHAIN_CHUNK_TIMEOUT_ENV))
    # Rebuilding write/pool from connect/read alone widens a caller who set
    # a shorter phase. Cap those phases too, and do not raise them afterward.
    write = _cap(no_data, _timeout_phase(explicit, "write"))
    pool = _cap(connect, _timeout_phase(explicit, "pool"))
    overall = policy.overall_seconds
    if _is_number(explicit):
        overall = _cap(overall, _require_positive(explicit, "timeout"))
    return ModelTimeoutBounds(
        connect_seconds=connect,
        no_data_seconds=no_data,
        overall_seconds=overall,
        write_seconds=write,
        pool_seconds=pool,
    )


def assign_request_timeouts(
    kwargs: dict[str, Any],
    bounds: ModelTimeoutBounds,
    *,
    api_format: str,
) -> None:
    """Put transport bounds on the constructor arguments and disable SDK retries.

    Anthropic's LangChain field is a single float. Passing the no-data value
    there would also become the connect bound, so the httpx.Timeout is installed
    on the built client instead.
    """
    kwargs["max_retries"] = 0
    if api_format == "anthropic":
        kwargs.pop("timeout", None)
        kwargs.pop("stream_chunk_timeout", None)
        return
    kwargs["timeout"] = bounds.httpx_timeout
    kwargs["stream_chunk_timeout"] = bounds.no_data_seconds


def install_anthropic_transport_timeout(llm: Any, bounds: ModelTimeoutBounds) -> None:
    """Give both Anthropic SDK clients separate connect and read bounds."""
    timeout = bounds.httpx_timeout
    for accessor in ("_async_client", "_client"):
        client = getattr(llm, accessor)
        client.timeout = timeout
        http_client = getattr(client, "_client", None)
        if http_client is not None:
            http_client.timeout = timeout


def invocation_limit_seconds(llm: Any) -> float:
    bounds = getattr(llm, MODEL_TIMEOUT_ATTR, None)
    if isinstance(bounds, ModelTimeoutBounds):
        return bounds.overall_seconds
    return load_model_timeout_policy().overall_seconds


def activate_clock(clock: DeadlineClock) -> Token:
    return _CLOCK.set(clock)


def deactivate_clock(token: Token) -> None:
    _CLOCK.reset(token)


def active_clock() -> DeadlineClock | None:
    return _CLOCK.get()


def chunk_has_model_output(chunk: Any) -> bool:
    """Return whether a callback chunk already revealed text, reasoning, or tools."""
    # LangChain callbacks pass ChatGenerationChunk around the message itself.
    chunk = getattr(chunk, "message", chunk)
    content = getattr(chunk, "content", None)
    if isinstance(content, str) and content:
        return True
    if isinstance(content, list) and any(_content_part_visible(part) for part in content):
        return True
    additional = getattr(chunk, "additional_kwargs", None) or {}
    if isinstance(additional, dict) and (
        additional.get("reasoning_content")
        or additional.get("reasoning")
        or additional.get("tool_calls")
        or additional.get("function_call")
    ):
        return True
    if getattr(chunk, "tool_calls", None) or getattr(chunk, "tool_call_chunks", None):
        return True
    return False


def wrap_llm_with_invocation_deadline(llm: Any) -> Any:
    """Bound each provider await. Cleanup of that stream stays outside the timer."""
    original_ainvoke = getattr(llm, "ainvoke", None)
    original_astream = getattr(llm, "astream", None)

    if callable(original_ainvoke):

        async def ainvoke_with_deadline(llm_input: Any, *args: Any, **kwargs: Any) -> Any:
            clock = active_clock() or DeadlineClock(invocation_limit_seconds(llm))
            return await clock.bound(original_ainvoke(llm_input, *args, **kwargs))

        object.__setattr__(llm, "ainvoke", ainvoke_with_deadline)

    if callable(original_astream):

        async def astream_with_deadline(llm_input: Any, *args: Any, **kwargs: Any):
            clock = active_clock() or DeadlineClock(invocation_limit_seconds(llm))
            stream = aiter(original_astream(llm_input, *args, **kwargs))
            try:
                while True:
                    try:
                        chunk = await clock.bound(anext(stream))
                    except StopAsyncIteration:
                        break
                    yield chunk
            finally:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    await close()

        object.__setattr__(llm, "astream", astream_with_deadline)
    return llm


def _environment_seconds(environ: Mapping[str, str], name: str, default: float) -> float:
    parsed = _optional_environment_seconds(environ, name)
    return default if parsed is None else parsed


def _optional_environment_seconds(environ: Mapping[str, str], name: str) -> float | None:
    raw = environ.get(name)
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return value


def _optional_caller_seconds(value: Any, label: str) -> float | None:
    if value is None:
        return None
    return _require_positive(value, label)


def _timeout_phase(timeout: Any, phase: str) -> float | None:
    if timeout is None:
        return None
    if _is_number(timeout):
        return _require_positive(timeout, "timeout")
    if isinstance(timeout, tuple):
        names = {2: ("connect", "read"), 4: ("connect", "read", "write", "pool")}.get(len(timeout))
        if names is None:
            raise ValueError("timeout tuple must contain 2 or 4 finite positive numbers")
        if phase not in names:
            return None
        return _require_positive(timeout[names.index(phase)], "timeout")
    if all(hasattr(timeout, name) for name in ("connect", "read", "write", "pool")):
        value = getattr(timeout, phase)
        if value is None:
            return None
        return _require_positive(value, "timeout")
    raise ValueError("timeout must be a finite positive number or httpx.Timeout")


def _cap(policy_value: float, explicit: float | None) -> float:
    if explicit is None:
        return policy_value
    return min(policy_value, explicit)


def _require_positive(value: Any, label: str) -> float:
    if not _is_number(value):
        raise ValueError(f"{label} must be a finite positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return number


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _content_part_visible(part: Any) -> bool:
    if isinstance(part, str):
        return bool(part)
    if isinstance(part, dict):
        return bool(part.get("text") or part.get("reasoning") or part.get("id"))
    return part is not None


def _close_unused(awaitable: Any) -> None:
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()
