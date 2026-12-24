"""Generic per-task LLM execution budget: conservative estimate, wrap, errors."""

from __future__ import annotations

import asyncio
import logging
from contextlib import contextmanager
from contextvars import Context, ContextVar, Token
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Protocol

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables.config import ensure_config, merge_configs

logger = logging.getLogger(__name__)

TASK_EXECUTION_BUDGET_SCHEMA = "workflow_task_execution_budget.v1"
TASK_EXECUTION_BUDGET_EXHAUSTED_CODE = "task_execution_budget_exhausted"
TASK_EXECUTION_BUDGET_PERSISTENCE_CODE = "task_execution_budget_persistence_failed"

_current_controller: ContextVar["TaskExecutionBudgetController | None"] = ContextVar(
    "task_execution_budget_controller",
    default=None,
)
_sdk_delegation: ContextVar["_SDKDelegation | None"] = ContextVar(
    "task_execution_budget_sdk_delegation",
    default=None,
)


class TaskExecutionBudgetExhaustedError(Exception):
    """A provider call was blocked or failed because the task budget is spent."""

    error_code = TASK_EXECUTION_BUDGET_EXHAUSTED_CODE

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(
            f"[{TASK_EXECUTION_BUDGET_EXHAUSTED_CODE}] {reason}"
        )


class TaskExecutionBudgetPersistenceError(Exception):
    """Budget spend was booked, but the durable snapshot could not be written."""

    error_code = TASK_EXECUTION_BUDGET_PERSISTENCE_CODE

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(
            f"[{TASK_EXECUTION_BUDGET_PERSISTENCE_CODE}] {reason}"
        )


@dataclass(frozen=True)
class ProviderCallReservation:
    reservation_id: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    output_token_cap: int | None
    # Local o200k count of the request and the model it was sent to; the
    # calibration sample of this call reuses them after a successful reconcile.
    raw_prompt_tokens: int = 0
    model: str | None = None


@dataclass(frozen=True)
class UsageObservation:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @property
    def prompt_known(self) -> bool:
        return self.prompt_tokens is not None

    @property
    def completion_known(self) -> bool:
        return self.completion_tokens is not None

    @property
    def total_known(self) -> bool:
        return self.total_tokens is not None


class TaskExecutionBudgetController(Protocol):
    async def reserve_provider_call(
        self,
        llm_input: Any,
        extra: dict[str, Any] | None = None,
        llm: Any = None,
    ) -> ProviderCallReservation: ...

    async def reconcile_provider_call(
        self,
        reservation: ProviderCallReservation,
        observation: UsageObservation,
        *,
        failed: bool,
        potentially_spent: bool,
    ) -> None: ...


def get_active_execution_budget(
    llm: Any = None,
) -> TaskExecutionBudgetController | None:
    # A model instance can outlive its task; it must not retain spending authority.
    return _current_controller.get()


def set_active_execution_budget(
    controller: TaskExecutionBudgetController | None,
) -> Token:
    return _current_controller.set(controller)


def reset_active_execution_budget(token: Token) -> None:
    _current_controller.reset(token)


def seed_execution_budget_context(ctx: Context) -> None:
    """Copy the current task budget into an otherwise empty Context."""
    controller = _current_controller.get()
    if controller is None:
        return

    def _seed() -> None:
        _current_controller.set(controller)

    ctx.run(_seed)


def is_task_execution_budget_exhausted_error(
    error: str | BaseException | None,
) -> bool:
    if error is None:
        return False
    if isinstance(error, TaskExecutionBudgetExhaustedError):
        return True
    text = error if isinstance(error, str) else str(error)
    return f"[{TASK_EXECUTION_BUDGET_EXHAUSTED_CODE}]" in text


def is_task_execution_budget_persistence_error(
    error: str | BaseException | None,
) -> bool:
    if error is None:
        return False
    if isinstance(error, TaskExecutionBudgetPersistenceError):
        return True
    text = error if isinstance(error, str) else str(error)
    return f"[{TASK_EXECUTION_BUDGET_PERSISTENCE_CODE}]" in text


def is_task_execution_budget_non_retryable_error(
    error: str | BaseException | None,
) -> bool:
    return is_task_execution_budget_exhausted_error(
        error
    ) or is_task_execution_budget_persistence_error(error)


def _finite_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value <= 0:
        return None
    return value


def requested_completion_count(
    llm: Any = None,
    extra: dict[str, Any] | None = None,
) -> int:
    """Read all candidate counts; invalid values cannot safely reserve output."""
    candidates: list[Any] = []
    if extra:
        candidates.append(extra.get("n"))
        extra_body = extra.get("extra_body")
        if isinstance(extra_body, dict):
            candidates.append(extra_body.get("n"))
        model_kwargs = extra.get("model_kwargs")
        if isinstance(model_kwargs, dict):
            candidates.append(model_kwargs.get("n"))
    if llm is not None:
        candidates.append(getattr(llm, "n", None))
        model_kwargs = getattr(llm, "model_kwargs", None)
        if isinstance(model_kwargs, dict):
            candidates.append(model_kwargs.get("n"))
        extra_body = getattr(llm, "extra_body", None)
        if isinstance(extra_body, dict):
            candidates.append(extra_body.get("n"))
    requested = 1
    for value in candidates:
        if value is None:
            continue
        parsed = _finite_positive_int(value)
        if parsed is None:
            raise TaskExecutionBudgetExhaustedError("预算任务的 n 必须为正整数")
        requested = max(requested, parsed)
    return requested


def reject_unsupported_budget_call(
    llm: Any = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Fail closed when a budgeted call would under-reserve multi-candidate output."""
    n = requested_completion_count(llm, extra)
    if n > 1:
        raise TaskExecutionBudgetExhaustedError(
            f"预算任务不支持 n={n} 的多候选补全；"
            "单次输出上限按每个候选生效，无法覆盖全部候选"
        )


def estimate_provider_input(
    llm_input: Any,
    extra: dict[str, Any] | None = None,
    llm: Any = None,
):
    """P95-calibrated estimate of one request, for hard per-call and budget limits.

    Returns a ``TokenEstimate``; ``raw_tokens`` is the local count that the
    calibration sample of this call reuses.
    """
    from src.core.token_count import P95, estimate_request
    from src.token_calibration.collector import model_id_of

    return estimate_request(
        llm_input,
        extra or {},
        model=model_id_of(llm),
        kind=P95,
        llm=llm,
    )


def _finite_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


def _cache_creation_tokens(data: Mapping[str, Any]) -> int | None:
    creation = _finite_non_negative_int(data.get("cache_creation_input_tokens"))
    breakdown = data.get("cache_creation")
    if creation is not None or not isinstance(breakdown, Mapping):
        return creation
    five_minutes = _finite_non_negative_int(breakdown.get("ephemeral_5m_input_tokens"))
    one_hour = _finite_non_negative_int(breakdown.get("ephemeral_1h_input_tokens"))
    if five_minutes is None and one_hour is None:
        return None
    return (five_minutes or 0) + (one_hour or 0)


def _input_tokens_from_usage(data: Mapping[str, Any]) -> int | None:
    prompt = _finite_non_negative_int(data.get("prompt_tokens"))
    if prompt is not None:
        return prompt
    input_tokens = _finite_non_negative_int(data.get("input_tokens"))
    if input_tokens is None:
        return None
    # The native Anthropic fields are separate categories. LangChain's nested
    # input_token_details already belong to its inclusive input_tokens.
    cache_read = _finite_non_negative_int(data.get("cache_read_input_tokens"))
    return input_tokens + (cache_read or 0) + (_cache_creation_tokens(data) or 0)


def _usage_from_mapping(data: Any) -> UsageObservation:
    if not isinstance(data, dict):
        return UsageObservation()
    prompt = _input_tokens_from_usage(data)
    completion = None
    for source in (
        "completion_tokens",
        "output_tokens",
    ):
        parsed = _finite_non_negative_int(data.get(source))
        if parsed is not None:
            completion = parsed
            break
    total = _finite_non_negative_int(data.get("total_tokens"))
    return UsageObservation(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
    )


def _merge_observations(
    primary: UsageObservation,
    secondary: UsageObservation,
) -> UsageObservation:
    return UsageObservation(
        prompt_tokens=(
            primary.prompt_tokens
            if primary.prompt_known
            else secondary.prompt_tokens
        ),
        completion_tokens=(
            primary.completion_tokens
            if primary.completion_known
            else secondary.completion_tokens
        ),
        total_tokens=(
            primary.total_tokens
            if primary.total_known
            else secondary.total_tokens
        ),
    )


def extract_provider_usage(output: Any) -> UsageObservation:
    """Read prompt/completion/total when present; missing fields stay unknown."""
    if output is None:
        return UsageObservation()

    observed = UsageObservation()
    if isinstance(output, dict):
        observed = _merge_observations(
            observed,
            _usage_from_mapping(output.get("token_usage") or output),
        )
        observed = _merge_observations(
            observed,
            _usage_from_mapping(output.get("usage_metadata")),
        )
        observed = _merge_observations(
            observed,
            _usage_from_mapping(output.get("usage")),
        )

    response_metadata = getattr(output, "response_metadata", None)
    if isinstance(response_metadata, dict):
        observed = _merge_observations(
            observed,
            _usage_from_mapping(response_metadata.get("token_usage")),
        )
        observed = _merge_observations(
            observed,
            _usage_from_mapping(response_metadata.get("usage")),
        )
        observed = _merge_observations(
            observed,
            _usage_from_mapping(response_metadata),
        )

    usage_metadata = getattr(output, "usage_metadata", None)
    if isinstance(usage_metadata, dict):
        observed = _merge_observations(
            observed,
            _usage_from_mapping(usage_metadata),
        )

    llm_output = getattr(output, "llm_output", None)
    if isinstance(llm_output, dict):
        observed = _merge_observations(
            observed,
            _usage_from_mapping(llm_output.get("token_usage")),
        )
        observed = _merge_observations(observed, _usage_from_mapping(llm_output))

    generations = getattr(output, "generations", None)
    if generations:
        try:
            first = generations[0][0]
        except (TypeError, IndexError, KeyError):
            first = None
        message = getattr(first, "message", None) if first is not None else None
        if message is not None and message is not output:
            observed = _merge_observations(
                observed,
                extract_provider_usage(message),
            )
        generation_info = getattr(first, "generation_info", None)
        if isinstance(generation_info, dict):
            observed = _merge_observations(
                observed,
                _usage_from_mapping(generation_info.get("token_usage")),
            )
            observed = _merge_observations(
                observed,
                _usage_from_mapping(generation_info),
            )

    if (
        observed.total_tokens is None
        and observed.prompt_known
        and observed.completion_known
    ):
        observed = UsageObservation(
            prompt_tokens=observed.prompt_tokens,
            completion_tokens=observed.completion_tokens,
            total_tokens=observed.prompt_tokens + observed.completion_tokens,
        )
    return observed


def _put_usage_field(frame: dict[str, int], key: str, source: Mapping[str, Any], source_key: str) -> None:
    """Keep the first finite value from one frame. Later frames merge separately."""
    if key in frame or source_key not in source:
        return
    parsed = _finite_non_negative_int(source.get(source_key))
    if parsed is not None:
        frame[key] = parsed


def _fill_usage_frame(frame: dict[str, int], data: Mapping[str, Any]) -> None:
    if "input_tokens" not in frame and (prompt := _input_tokens_from_usage(data)) is not None:
        frame["input_tokens"] = prompt
    _put_usage_field(frame, "output_tokens", data, "completion_tokens")
    _put_usage_field(frame, "output_tokens", data, "output_tokens")
    _put_usage_field(frame, "total_tokens", data, "total_tokens")
    _put_usage_field(frame, "cache_read", data, "prompt_cache_hit_tokens")
    _put_usage_field(frame, "cache_read", data, "cached_tokens")
    _put_usage_field(frame, "cache_read", data, "cache_read_input_tokens")
    if "cache_creation" not in frame and (creation := _cache_creation_tokens(data)) is not None:
        frame["cache_creation"] = creation
    _put_usage_field(frame, "reasoning", data, "reasoning_tokens")
    prompt_details = data.get("prompt_tokens_details")
    if isinstance(prompt_details, Mapping):
        _put_usage_field(frame, "cache_read", prompt_details, "cached_tokens")
    completion_details = data.get("completion_tokens_details")
    if isinstance(completion_details, Mapping):
        _put_usage_field(frame, "reasoning", completion_details, "reasoning_tokens")
    input_details = data.get("input_token_details")
    if isinstance(input_details, Mapping):
        _put_usage_field(frame, "cache_read", input_details, "cache_read")
        _put_usage_field(frame, "cache_creation", input_details, "cache_creation")
    output_details = data.get("output_token_details")
    if isinstance(output_details, Mapping):
        _put_usage_field(frame, "reasoning", output_details, "reasoning")


def _usage_carriers(output: Any) -> list[Any]:
    if output is None:
        return []
    carriers = [output]
    inner = getattr(output, "message", None)
    if inner is not None and inner is not output:
        carriers.append(inner)
    generations = getattr(output, "generations", None)
    if generations:
        try:
            first = generations[0][0]
        except (TypeError, IndexError, KeyError):
            first = None
        message = getattr(first, "message", None) if first is not None else None
        if message is not None and message is not output:
            carriers.append(message)
    return carriers


def usage_frame_from_output(output: Any) -> dict[str, int] | None:
    """Read one provider frame. Missing fields stay absent and are not zeroes."""
    frame: dict[str, int] = {}
    for carrier in _usage_carriers(output):
        if isinstance(carrier, Mapping):
            token_usage = carrier.get("token_usage")
            if isinstance(token_usage, Mapping):
                _fill_usage_frame(frame, token_usage)
            usage = carrier.get("usage")
            if isinstance(usage, Mapping):
                _fill_usage_frame(frame, usage)
            usage_metadata = carrier.get("usage_metadata")
            if isinstance(usage_metadata, Mapping):
                _fill_usage_frame(frame, usage_metadata)
            _fill_usage_frame(frame, carrier)
            continue
        metadata = getattr(carrier, "response_metadata", None)
        if isinstance(metadata, Mapping):
            token_usage = metadata.get("token_usage")
            if isinstance(token_usage, Mapping):
                _fill_usage_frame(frame, token_usage)
            usage = metadata.get("usage")
            if isinstance(usage, Mapping):
                _fill_usage_frame(frame, usage)
            _fill_usage_frame(frame, metadata)
        usage_metadata = getattr(carrier, "usage_metadata", None)
        if isinstance(usage_metadata, Mapping):
            _fill_usage_frame(frame, usage_metadata)
        llm_output = getattr(carrier, "llm_output", None)
        if isinstance(llm_output, Mapping):
            token_usage = llm_output.get("token_usage")
            if isinstance(token_usage, Mapping):
                _fill_usage_frame(frame, token_usage)
            _fill_usage_frame(frame, llm_output)
    return frame or None


def _merge_usage_frames(left: Mapping[str, int], right: Mapping[str, int]) -> dict[str, int]:
    """Merge partial frames without adding two snapshots of the same call.

    A later positive count replaces an earlier one. Zero only fills a field that
    has not been observed, so an output-only Anthropic frame cannot erase input
    or cache from the earlier frame, and a repeated OpenAI usage frame cannot
    double the output.
    """
    merged = dict(left)
    for key, value in right.items():
        if key not in merged:
            merged[key] = value
            continue
        current = merged[key]
        if value == 0 and current > 0:
            continue
        merged[key] = value
    return merged


def note_stream_usage(state: dict[str, Any] | None, output: Any) -> dict[str, Any] | None:
    """Fold one stream frame into the in-memory state for a single attempt."""
    frame = usage_frame_from_output(output)
    if not frame:
        return state
    if state is None:
        return {"frame": frame, "count": 1}
    merged = _merge_usage_frames(state["frame"], frame)
    count = int(state["count"]) + 1
    if count >= 2 and "input_tokens" in merged and "output_tokens" in merged:
        merged["total_tokens"] = merged["input_tokens"] + merged["output_tokens"]
    return {"frame": merged, "count": count}


def stream_usage_metadata(state: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return LangChain usage_metadata for the folded frames, or None."""
    if not state or not isinstance(state.get("frame"), dict):
        return None
    frame = dict(state["frame"])
    metadata: dict[str, Any] = {}
    if "input_tokens" in frame:
        metadata["input_tokens"] = frame["input_tokens"]
    if "output_tokens" in frame:
        metadata["output_tokens"] = frame["output_tokens"]
    if "total_tokens" in frame:
        metadata["total_tokens"] = frame["total_tokens"]
    input_details: dict[str, int] = {}
    if "cache_read" in frame:
        input_details["cache_read"] = frame["cache_read"]
    if "cache_creation" in frame:
        input_details["cache_creation"] = frame["cache_creation"]
    if input_details:
        metadata["input_token_details"] = input_details
    if "reasoning" in frame:
        metadata["output_token_details"] = {"reasoning": frame["reasoning"]}
    return metadata or None


def capped_call_kwargs(llm: Any, kwargs: dict, cap: int | None) -> dict:
    """Set per-request limits without mutating a shared model instance."""
    result = dict(kwargs)
    if cap is None:
        return result
    cap_keys = ("max_tokens", "max_completion_tokens", "max_output_tokens")
    chosen = cap
    for key in cap_keys:
        value = result.pop(key, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            chosen = min(chosen, value)
    # SDK extra_body can override top-level request parameters. Remove competing
    # limits from both model defaults and call-specific overrides.
    extra = dict(getattr(llm, "extra_body", None) or {})
    extra.update(result.get("extra_body") or {})
    for key in cap_keys:
        value = extra.pop(key, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            chosen = min(chosen, value)
    if getattr(llm, "extra_body", None) is not None or "extra_body" in result:
        result["extra_body"] = extra
    # ChatOpenAI maps this argument to max_completion_tokens (and the Responses
    # adapter maps it to max_output_tokens); Anthropic accepts max_tokens directly.
    result["max_tokens"] = chosen
    return result


class _UsageCallbackTracker(BaseCallbackHandler):
    def __init__(self) -> None:
        self.output: Any = None
        self.chunk_count = 0
        self.run_id: str | None = None
        self._usage_state: dict[str, Any] | None = None

    def on_llm_end(self, response, **kwargs):  # noqa: ANN001
        self.output = response
        run_id = kwargs.get("run_id")
        if run_id is not None:
            self.run_id = str(run_id)

    def on_llm_new_token(self, _token, *args, **kwargs):  # noqa: ANN001
        self.chunk_count += 1
        run_id = kwargs.get("run_id")
        if run_id is not None:
            self.run_id = str(run_id)
        chunk = kwargs.get("chunk")
        if chunk is None and args:
            chunk = args[0]
        self._usage_state = note_stream_usage(self._usage_state, chunk)

    def coalesced_usage_metadata(self) -> dict[str, Any] | None:
        return stream_usage_metadata(self._usage_state)


def _reconciled_observation(
    tracker: _UsageCallbackTracker,
    primary: Any,
    secondary: Any,
) -> UsageObservation:
    """Prefer frames seen during the attempt over a summed final message."""
    metadata = tracker.coalesced_usage_metadata()
    if metadata is not None:
        return extract_provider_usage({"usage_metadata": metadata})
    return _merge_observations(
        extract_provider_usage(primary),
        extract_provider_usage(secondary),
    )


def _with_usage_tracker(args: tuple, kwargs: dict, tracker: _UsageCallbackTracker):
    tracker_config = {"callbacks": [tracker]}
    try:
        tracked_args = list(args)
        tracked_kwargs = dict(kwargs)
        if tracked_args:
            tracked_args[0] = merge_configs(
                ensure_config(tracked_args[0]),
                tracker_config,
            )
        else:
            tracked_kwargs["config"] = merge_configs(
                ensure_config(tracked_kwargs.get("config")),
                tracker_config,
            )
        return tuple(tracked_args), tracked_kwargs
    except Exception:
        return args, dict(kwargs)


def _current_output_cap(llm: Any) -> int | None:
    for attr in ("max_tokens", "max_completion_tokens"):
        value = getattr(llm, attr, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def require_visible_provider_retries(llm: Any) -> None:
    for attr in ("root_async_client", "_async_client"):
        client = getattr(llm, attr, None)
        retries = getattr(client, "max_retries", 0)
        if isinstance(retries, int) and retries > 0:
            raise TaskExecutionBudgetExhaustedError(
                "模型客户端包含不可计量的内部重试，请在任务预算上下文中创建客户端"
            )


@dataclass
class _SDKDelegation:
    """One SDK-internal agenerate may reuse its outer call's reservation."""

    llm: Any
    controller: TaskExecutionBudgetController
    task: Any
    used: bool = False

    def take(self, llm: Any, controller: TaskExecutionBudgetController) -> bool:
        if (
            self.used
            or self.llm is not llm
            or self.controller is not controller
            or self.task is not asyncio.current_task()
        ):
            return False
        self.used = True
        return True


@contextmanager
def _delegating_to_sdk(delegation: _SDKDelegation | None) -> Iterator[None]:
    token = _sdk_delegation.set(delegation)
    try:
        yield
    finally:
        _sdk_delegation.reset(token)


def _record_budgeted_sample(
    reservation: ProviderCallReservation,
    observation: UsageObservation,
) -> None:
    """Calibration sample from a reconciled call; never affects the call."""
    try:
        from src.token_calibration.collector import record_sample

        record_sample(
            model=reservation.model,
            local_tokens=reservation.raw_prompt_tokens,
            provider_input_tokens=observation.prompt_tokens,
        )
    except Exception:
        logger.debug("Token 校准样本排队失败", exc_info=True)


def _record_unbudgeted_sample(
    llm: Any,
    llm_input: Any,
    extra: dict[str, Any],
    observation: UsageObservation,
) -> None:
    try:
        from src.token_calibration.collector import record_unbudgeted_call

        record_unbudgeted_call(
            llm=llm,
            llm_input=llm_input,
            extra=extra,
            provider_input_tokens=observation.prompt_tokens,
        )
    except Exception:
        logger.debug("Token 校准样本排队失败", exc_info=True)


def wrap_llm_with_execution_budget(llm: Any) -> Any:
    """Reserve/reconcile around each async provider invocation when a budget is active."""
    original_ainvoke = getattr(llm, "ainvoke", None)
    original_astream = getattr(llm, "astream", None)
    original_agenerate = getattr(llm, "agenerate", None)

    async def ainvoke_with_budget(llm_input, *args, **kwargs):
        controller = get_active_execution_budget(llm)
        if controller is None:
            tracker = _UsageCallbackTracker()
            tracked_args, tracked_kwargs = _with_usage_tracker(args, kwargs, tracker)
            result = await original_ainvoke(llm_input, *tracked_args, **tracked_kwargs)
            _record_unbudgeted_sample(
                llm, llm_input, dict(kwargs),
                _reconciled_observation(tracker, result, tracker.output),
            )
            return result
        require_visible_provider_retries(llm)
        reject_unsupported_budget_call(llm, kwargs)
        extra = dict(kwargs)
        reservation = await controller.reserve_provider_call(
            llm_input,
            extra=extra,
            llm=llm,
        )
        tracker = _UsageCallbackTracker()
        tracked_args, tracked_kwargs = _with_usage_tracker(
            args, capped_call_kwargs(llm, kwargs, reservation.output_token_cap), tracker
        )
        potentially_spent = False
        try:
            with _delegating_to_sdk(_SDKDelegation(llm, controller, asyncio.current_task())):
                potentially_spent = True
                result = await original_ainvoke(
                    llm_input,
                    *tracked_args,
                    **tracked_kwargs,
                )
            observation = _reconciled_observation(tracker, result, tracker.output)
            await controller.reconcile_provider_call(
                reservation,
                observation,
                failed=False,
                potentially_spent=True,
            )
            _record_budgeted_sample(reservation, observation)
            return result
        except TaskExecutionBudgetPersistenceError:
            raise
        except Exception:
            await controller.reconcile_provider_call(
                reservation,
                _reconciled_observation(tracker, tracker.output, None),
                failed=True,
                potentially_spent=potentially_spent,
            )
            raise

    async def astream_with_budget(llm_input, *args, **kwargs):
        controller = get_active_execution_budget(llm)
        if controller is None:
            tracker = _UsageCallbackTracker()
            tracked_args, tracked_kwargs = _with_usage_tracker(args, kwargs, tracker)
            stream = aiter(original_astream(llm_input, *tracked_args, **tracked_kwargs))
            last_chunk = None
            completed = False
            try:
                async for chunk in stream:
                    last_chunk = chunk
                    yield chunk
                completed = True
            finally:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    await close()
            if completed:
                _record_unbudgeted_sample(
                    llm, llm_input, dict(kwargs),
                    _reconciled_observation(tracker, tracker.output, last_chunk),
                )
            return
        require_visible_provider_retries(llm)
        reject_unsupported_budget_call(llm, kwargs)
        extra = dict(kwargs)
        reservation = await controller.reserve_provider_call(
            llm_input,
            extra=extra,
            llm=llm,
        )
        tracker = _UsageCallbackTracker()
        tracked_args, tracked_kwargs = _with_usage_tracker(
            args, capped_call_kwargs(llm, kwargs, reservation.output_token_cap), tracker
        )
        last_chunk = None
        potentially_spent = False
        try:
            potentially_spent = True
            stream = original_astream(llm_input, *tracked_args, **tracked_kwargs)
            delegation = _SDKDelegation(llm, controller, asyncio.current_task())
            try:
                while True:
                    # A generator's context remains active across yield. Expose the
                    # one-use exemption only while the SDK itself is advancing.
                    with _delegating_to_sdk(delegation):
                        try:
                            chunk = await anext(stream)
                        except StopAsyncIteration:
                            break
                    last_chunk = chunk
                    yield chunk
            finally:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    await close()
            observation = _reconciled_observation(tracker, tracker.output, last_chunk)
            await controller.reconcile_provider_call(
                reservation,
                observation,
                failed=False,
                potentially_spent=True,
            )
            _record_budgeted_sample(reservation, observation)
        except TaskExecutionBudgetPersistenceError:
            raise
        except Exception:
            observation = _reconciled_observation(tracker, tracker.output, last_chunk)
            await controller.reconcile_provider_call(
                reservation,
                observation,
                failed=True,
                potentially_spent=potentially_spent,
            )
            raise

    if callable(original_ainvoke):
        object.__setattr__(llm, "ainvoke", ainvoke_with_budget)
    if callable(original_astream):
        object.__setattr__(llm, "astream", astream_with_budget)

    if callable(original_agenerate):
        async def agenerate_with_budget(messages, *args, **kwargs):
            controller = get_active_execution_budget(llm)
            delegation = _sdk_delegation.get()
            if controller is None or (
                delegation is not None and delegation.take(llm, controller)
            ):
                with _delegating_to_sdk(None):
                    return await original_agenerate(messages, *args, **kwargs)
            if not isinstance(messages, list) or len(messages) != 1:
                raise TaskExecutionBudgetExhaustedError(
                    "预算任务只允许一次 agenerate 一个 prompt"
                )
            require_visible_provider_retries(llm)
            reject_unsupported_budget_call(llm, kwargs)
            extra = dict(kwargs)
            reservation = await controller.reserve_provider_call(
                messages[0],
                extra=extra,
                llm=llm,
            )
            tracker = _UsageCallbackTracker()
            tracked_kwargs = capped_call_kwargs(
                llm, kwargs, reservation.output_token_cap
            )
            callbacks = list(tracked_kwargs.get("callbacks") or [])
            callbacks.append(tracker)
            tracked_kwargs["callbacks"] = callbacks
            potentially_spent = False
            try:
                potentially_spent = True
                with _delegating_to_sdk(None):
                    result = await original_agenerate(
                        messages,
                        *args,
                        **tracked_kwargs,
                    )
                observation = _reconciled_observation(tracker, result, tracker.output)
                await controller.reconcile_provider_call(
                    reservation,
                    observation,
                    failed=False,
                    potentially_spent=True,
                )
                _record_budgeted_sample(reservation, observation)
                return result
            except TaskExecutionBudgetPersistenceError:
                raise
            except Exception:
                await controller.reconcile_provider_call(
                    reservation,
                    _reconciled_observation(tracker, tracker.output, None),
                    failed=True,
                    potentially_spent=potentially_spent,
                )
                raise

        object.__setattr__(llm, "agenerate", agenerate_with_budget)
    return llm


def current_model_output_cap(llm: Any) -> int | None:
    return _current_output_cap(llm)
