"""Record one calibration sample per successful provider call, off the call path.

Only calls with a provider-reported input count and a local count of at least
``min_local_tokens`` qualify. Writing happens on one background thread; any
failure is logged and never reaches the model call.
"""

from __future__ import annotations

import logging
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Mapping

from .settings import get_settings
from .store import CalibrationSample, active_store, now_us

logger = logging.getLogger(__name__)

_RESOLVED_MODEL_ATTR = "resolved_model_id"
_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="token-calibration")
        return _executor


def shutdown_collector(wait: bool = True) -> None:
    global _executor
    with _executor_lock:
        executor, _executor = _executor, None
    if executor is not None:
        executor.shutdown(wait=wait)


def model_id_of(llm: Any) -> str | None:
    """The stable ``provider_id:model_name`` that create_llm attached, if any."""
    try:
        value = getattr(llm, _RESOLVED_MODEL_ATTR, None)
    except Exception:
        return None
    if isinstance(value, str) and ":" in value.strip():
        return value.strip()
    return None


def _call_location() -> tuple[str, str]:
    try:
        from src.session.context import get_session_context

        context = get_session_context()
    except Exception:
        return "", ""
    if not isinstance(context, dict):
        return "", ""
    workflow_id = str(context.get("workflow_id") or "")
    session = context.get("session")
    node_id = str(getattr(session, "node_id", "") or "") if session is not None else ""
    return workflow_id, node_id


def _write(sample: CalibrationSample) -> None:
    store = active_store()
    if store is None:
        return
    try:
        store.insert_sample(sample)
    except Exception as exc:
        logger.warning("Token 校准样本写入失败 (error=%s)", type(exc).__name__)


def _usable_provider_input(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _submit(job: Callable[[], None]) -> Future | None:
    try:
        return _get_executor().submit(job)
    except RuntimeError:
        return None


def record_sample(
    *,
    model: str | None,
    local_tokens: int,
    provider_input_tokens: Any,
    call_id: str | None = None,
) -> Future | None:
    """Queue a sample when the call qualifies. Returns the write future, if any."""
    if active_store() is None or not model:
        return None
    provider_input = _usable_provider_input(provider_input_tokens)
    if provider_input is None or local_tokens < get_settings().min_local_tokens:
        return None
    workflow_id, node_id = _call_location()
    sample = CalibrationSample(
        call_id=call_id or f"tcal_{uuid.uuid4().hex}",
        model=model,
        local_tokens=int(local_tokens),
        provider_input_tokens=provider_input,
        workflow_id=workflow_id,
        node_id=node_id,
        created_at_us=now_us(),
    )
    return _submit(lambda: _write(sample))


def record_unbudgeted_call(
    *,
    llm: Any,
    llm_input: Any,
    extra: Mapping[str, Any] | None,
    provider_input_tokens: Any,
) -> Future | None:
    """Count the request on the background thread, then record it.

    Calls without a task budget have no reservation, so the local count is
    taken here, with the same rules the budget reservation uses.
    """
    if active_store() is None:
        return None
    model = model_id_of(llm)
    provider_input = _usable_provider_input(provider_input_tokens)
    if model is None or provider_input is None:
        return None
    settings = get_settings()
    # No coefficient below the allowed minimum can lift a small call over the
    # sample threshold, so skip counting it at all.
    if provider_input < settings.min_local_tokens * settings.min_coefficient:
        return None
    workflow_id, node_id = _call_location()
    extra_copy = dict(extra or {})
    # The caller may keep appending to its message list after the call returns.
    input_copy = list(llm_input) if isinstance(llm_input, (list, tuple)) else llm_input

    def job() -> None:
        try:
            from src.core.token_count import count_request

            local = count_request(input_copy, extra_copy, llm)
        except Exception as exc:
            logger.warning("Token 校准样本计数失败 (error=%s)", type(exc).__name__)
            return
        if local < settings.min_local_tokens:
            return
        _write(CalibrationSample(
            call_id=f"tcal_{uuid.uuid4().hex}",
            model=model,
            local_tokens=local,
            provider_input_tokens=provider_input,
            workflow_id=workflow_id,
            node_id=node_id,
            created_at_us=now_us(),
        ))

    return _submit(job)
