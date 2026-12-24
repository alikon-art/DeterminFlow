"""Request identity and per-call usage around provider attempts.

A bound in-memory session observer records each attempt. A recognized HTTP
request id is copied onto the model message when present. The provider body id
is stored separately and is never used as that header.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Mapping

import httpx
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.runnables.config import ensure_config, merge_configs

from src.core.session_fingerprint import SESSION_FINGERPRINT_HEADER, current_session_fingerprint
from src.core.task_execution_budget import note_stream_usage, stream_usage_metadata

_BOX: ContextVar[dict[str, Any] | None] = ContextVar(
    "model_http_request_box", default=None
)
_USAGE_OBSERVER: ContextVar[Any] = ContextVar(
    "model_usage_observer", default=None
)
_HOOK_FLAG = "_determinflow_request_identity"
_GATEWAY_HEADER = "x-oneapi-request-id"
_TRANSPORT_HEADER = "x-request-id"
_REQUEST_HEADERS = frozenset({_GATEWAY_HEADER, _TRANSPORT_HEADER})
_RESOLVED_MODEL_ID = "resolved_model_id"
logger = logging.getLogger(__name__)


def bind_model_usage_observer(observer: Any):
    """Remember one in-memory attempt observer for the current task."""
    return _USAGE_OBSERVER.set(observer)


def reset_model_usage_observer(token) -> None:
    _USAGE_OBSERVER.reset(token)


def active_model_usage_observer() -> Any:
    return _USAGE_OBSERVER.get()


def canonical_request_header(value: Any) -> str | None:
    """Return the lowercase header name Core is willing to record."""
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if text in _REQUEST_HEADERS:
        return text
    return None


def _header_text(headers: Any, name: str) -> str | None:
    if headers is None or name not in headers:
        return None
    raw = headers.get(name)
    if isinstance(raw, bytes):
        raw = raw.decode("latin-1", "ignore")
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    return text or None


def _empty_request_box() -> dict[str, Any]:
    return {
        "http_request_id": None,
        "http_request_id_header": None,
        "header_seen": False,
    }


@contextmanager
def _request_box_context(box: dict[str, Any]) -> Iterator[None]:
    token = _BOX.set(box)
    try:
        yield
    finally:
        _BOX.reset(token)


def observe_http_response(response: Any) -> None:
    """Record the gateway request id, else X-Request-Id. Ignore the body id."""
    box = _BOX.get()
    if box is None:
        return
    headers = getattr(response, "headers", None)
    gateway = _header_text(headers, _GATEWAY_HEADER)
    if gateway:
        box["header_seen"] = True
        box["http_request_id"] = gateway
        box["http_request_id_header"] = _GATEWAY_HEADER
        return
    transport = _header_text(headers, _TRANSPORT_HEADER)
    if transport:
        box["header_seen"] = True
        box["http_request_id"] = transport
        box["http_request_id_header"] = _TRANSPORT_HEADER
        return
    box["header_seen"] = False
    box["http_request_id"] = None
    box["http_request_id_header"] = None


def _identity_hook(response: Any) -> None:
    observe_http_response(response)


async def _async_identity_hook(response: Any) -> None:
    _identity_hook(response)


def _provider_request_hook(request: httpx.Request) -> None:
    fingerprint = current_session_fingerprint()
    if fingerprint is not None:
        request.headers[SESSION_FINGERPRINT_HEADER] = fingerprint


async def _async_provider_request_hook(request: httpx.Request) -> None:
    _provider_request_hook(request)


_identity_hook._determinflow_request_identity = True  # type: ignore[attr-defined]
_async_identity_hook._determinflow_request_identity = True  # type: ignore[attr-defined]
_provider_request_hook._determinflow_request_identity = True  # type: ignore[attr-defined]
_async_provider_request_hook._determinflow_request_identity = True  # type: ignore[attr-defined]


def _safe_get(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name)
    except Exception:
        return None


def _declares(obj: Any, name: str) -> bool:
    data = getattr(obj, "__dict__", None)
    if isinstance(data, dict) and name in data:
        return True
    for cls in type(obj).__mro__:
        if name in cls.__dict__:
            return True
    return False


def _remember_client(clients: list[Any], candidate: Any) -> None:
    if not isinstance(candidate, (httpx.Client, httpx.AsyncClient)):
        return
    if any(candidate is item for item in clients):
        return
    clients.append(candidate)


def _clients_under(owner: Any, clients: list[Any]) -> None:
    if owner is None:
        return
    _remember_client(clients, owner)
    _remember_client(clients, _safe_get(owner, "_client"))


def _http_clients(llm: Any) -> list[Any]:
    clients: list[Any] = []
    for name in ("root_async_client", "root_client", "http_async_client", "http_client"):
        _clients_under(_safe_get(llm, name), clients)
    # Anthropic creates _async_client on first use. Materialize it so the hook
    # is attached to the client this call will actually send.
    if _declares(llm, "_async_client"):
        _clients_under(_safe_get(llm, "_async_client"), clients)
    data = getattr(llm, "__dict__", None)
    if isinstance(data, dict) and "_client" in data:
        _clients_under(data.get("_client"), clients)
    return clients


def _install_on_http_client(http: Any) -> None:
    hooks = getattr(http, "event_hooks", None)
    if not isinstance(hooks, dict):
        return
    requests = hooks.setdefault("request", [])
    if isinstance(requests, list) and not any(getattr(item, _HOOK_FLAG, False) for item in requests):
        requests.append(_async_provider_request_hook if isinstance(http, httpx.AsyncClient) else _provider_request_hook)
    responses = hooks.get("response")
    if responses is None:
        responses = []
        hooks["response"] = responses
    if not isinstance(responses, list):
        return
    from src.core.moderation_recovery import install_moderation_retry_hook

    install_moderation_retry_hook(http, responses)
    if any(getattr(item, _HOOK_FLAG, False) for item in responses):
        return
    if isinstance(http, httpx.AsyncClient):
        responses.append(_async_identity_hook)
        return
    responses.append(_identity_hook)


def install_http_request_identity(llm: Any) -> None:
    """Attach request and response hooks to the model's HTTP clients.

    Async clients get an async hook. A synchronous hook is awaited by httpx and
    fails the provider call with ``await None``.
    """
    for http in _http_clients(llm):
        _install_on_http_client(http)


def attach_resolved_model_id(llm: Any, resolved: str) -> None:
    """Remember provider_id:model_name. Credentials and base URLs stay off the instance."""
    if not isinstance(resolved, str):
        return
    text = resolved.strip()
    if not text or "://" in text:
        return
    object.__setattr__(llm, _RESOLVED_MODEL_ID, text)


def _completion_id(output: Any) -> str | None:
    metadata = getattr(output, "response_metadata", None)
    if not isinstance(metadata, Mapping):
        return None
    value = metadata.get("id")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _stamp(output: Any, http_request_id: str | None, header_name: str | None) -> None:
    if not http_request_id or not header_name:
        return
    metadata = getattr(output, "response_metadata", None)
    if isinstance(metadata, dict):
        metadata["http_request_id"] = http_request_id
        metadata["http_request_id_header"] = header_name


def wrap_llm_with_model_call_metering(llm: Any) -> Any:
    """Stamp the request id and record one usage entry per async provider attempt."""
    original_ainvoke = getattr(llm, "ainvoke", None)
    original_astream = getattr(llm, "astream", None)

    def _seen_request(box: Mapping[str, Any]) -> tuple[str | None, str | None]:
        return _request_identity(box)

    if callable(original_ainvoke):

        async def ainvoke_with_metering(llm_input: Any, *args: Any, **kwargs: Any) -> Any:
            install_http_request_identity(llm)
            box = _empty_request_box()
            output = None
            status = "failed"
            tracker = _AttemptUsageCallback()
            tracked_args, tracked_kwargs = _with_usage_callback(args, kwargs, tracker)
            try:
                with _request_box_context(box):
                    output = await original_ainvoke(llm_input, *tracked_args, **tracked_kwargs)
                    status = "completed"
                    request_id, header_name = _seen_request(box)
                    _stamp(output, request_id, header_name)
                    return output
            except asyncio.CancelledError:
                status = "cancelled"
                raise
            finally:
                await _notify_usage_observer(
                    output,
                    _observed_usage_metadata(output, tracker.metadata()),
                    tracker.run_id,
                    box,
                    status,
                )

        object.__setattr__(llm, "ainvoke", ainvoke_with_metering)

    if callable(original_astream):

        async def astream_with_metering(llm_input: Any, *args: Any, **kwargs: Any):
            install_http_request_identity(llm)
            box = _empty_request_box()
            stream = None
            last = None
            identity = None
            status = "failed"
            tracker = _AttemptUsageCallback()
            usage_state = None
            tracked_args, tracked_kwargs = _with_usage_callback(args, kwargs, tracker)
            try:
                with _request_box_context(box):
                    stream = aiter(original_astream(llm_input, *tracked_args, **tracked_kwargs))
                while True:
                    # A consumer can close this generator from another context.
                    # Never keep a ContextVar token active across a yield.
                    with _request_box_context(box):
                        try:
                            chunk = await anext(stream)
                        except StopAsyncIteration:
                            status = "completed"
                            break
                    last = chunk
                    usage_state = note_stream_usage(usage_state, chunk)
                    if _completion_id(chunk):
                        identity = chunk
                    request_id, header_name = _seen_request(box)
                    _stamp(chunk, request_id, header_name)
                    yield chunk
            except (asyncio.CancelledError, GeneratorExit):
                status = "cancelled"
                raise
            finally:
                try:
                    close = getattr(stream, "aclose", None)
                    if close is not None:
                        with _request_box_context(box):
                            try:
                                await close()
                            except Exception as exc:
                                logger.warning(
                                    "Model stream cleanup failed (error=%s)",
                                    type(exc).__name__,
                                )
                finally:
                    # Preserve actual usage even if stream cleanup fails.
                    metadata = tracker.metadata() or stream_usage_metadata(usage_state)
                    carrier = identity or last
                    if metadata is None:
                        metadata = stream_usage_metadata(note_stream_usage(None, carrier))
                    await _notify_usage_observer(
                        carrier,
                        _observed_usage_metadata(carrier, metadata),
                        tracker.run_id,
                        box,
                        status,
                    )

        object.__setattr__(llm, "astream", astream_with_metering)
    return llm


def _request_identity(box: Mapping[str, Any]) -> tuple[str | None, str | None]:
    value = box.get("http_request_id")
    header_name = canonical_request_header(box.get("http_request_id_header"))
    if not isinstance(value, str) or not value.strip() or header_name is None:
        return None, None
    return value.strip(), header_name


class _AttemptUsageCallback(BaseCallbackHandler):
    """Read-only frame record. It does not change provider output."""

    def __init__(self) -> None:
        self.run_id: str | None = None
        self._usage_state: dict[str, Any] | None = None

    def _remember_run(self, run_id: Any) -> None:
        # A failure before the first token never reaches on_llm_new_token or
        # on_llm_end. The graph still settles this same run id, so the observer
        # must learn it here. Error payloads are not usage and are not recorded.
        if run_id is not None:
            self.run_id = str(run_id)

    def on_llm_start(self, _serialized, _prompts, **kwargs) -> None:  # noqa: ANN001
        self._remember_run(kwargs.get("run_id"))

    def on_chat_model_start(self, _serialized, _messages, **kwargs) -> None:  # noqa: ANN001
        self._remember_run(kwargs.get("run_id"))

    def on_llm_error(self, _error, **kwargs) -> None:  # noqa: ANN001
        self._remember_run(kwargs.get("run_id"))

    def on_llm_end(self, response, **kwargs):  # noqa: ANN001
        self._remember_run(kwargs.get("run_id"))
        # Streaming attempts already recorded the provider frames. The end
        # payload can be their arithmetic sum, so it is not another frame.
        if self._usage_state is None:
            self._usage_state = note_stream_usage(None, response)

    def on_llm_new_token(self, _token, *args, **kwargs):  # noqa: ANN001
        self._remember_run(kwargs.get("run_id"))
        chunk = kwargs.get("chunk")
        if chunk is None and args:
            chunk = args[0]
        self._usage_state = note_stream_usage(self._usage_state, chunk)

    def metadata(self) -> dict[str, Any] | None:
        return stream_usage_metadata(self._usage_state)


def _with_usage_callback(args: tuple, kwargs: dict, callback: _AttemptUsageCallback):
    tracked_args = list(args)
    tracked_kwargs = dict(kwargs)
    attached = {"callbacks": [callback]}
    try:
        if tracked_args:
            tracked_args[0] = merge_configs(ensure_config(tracked_args[0]), attached)
        else:
            tracked_kwargs["config"] = merge_configs(
                ensure_config(tracked_kwargs.get("config")),
                attached,
            )
        return tuple(tracked_args), tracked_kwargs
    except Exception:
        return args, dict(kwargs)


def _observed_usage_metadata(
    output: Any,
    usage_metadata: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if usage_metadata:
        return dict(usage_metadata)
    return stream_usage_metadata(note_stream_usage(None, output))


async def _notify_usage_observer(
    output: Any,
    usage_metadata: Mapping[str, Any] | None,
    run_id: str | None,
    box: Mapping[str, Any],
    status: str,
) -> None:
    observer = _USAGE_OBSERVER.get()
    if observer is None:
        return
    response_metadata: dict[str, Any] = {}
    completion_id = _completion_id(output)
    if completion_id:
        response_metadata["id"] = completion_id
    http_request_id, header_name = _request_identity(box)
    if http_request_id:
        response_metadata["http_request_id"] = http_request_id
        response_metadata["http_request_id_header"] = header_name
    payload = {
        "run_id": run_id or "",
        "usage_metadata": dict(usage_metadata) if isinstance(usage_metadata, Mapping) else None,
        "response_metadata": response_metadata,
        "status": status,
    }
    try:
        result = observer(payload)
        if hasattr(result, "__await__"):
            await result
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("Model usage observer failed (error=%s)", type(exc).__name__)
