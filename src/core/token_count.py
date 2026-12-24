"""One token count for every Core decision that needs a token number.

The local count uses a pinned OpenAI ``o200k_base`` vocabulary. A per-model
calibration coefficient turns it into the provider's own number: the median
coefficient for compression and context statistics, the P95 coefficient for
hard per-call and budget limits. Sample recording uses the same counting rules
as the estimate before the call, so the learned coefficient matches its use.

The vocabulary and tiktoken version are the same as the bishu-novel plugin's
``data_volume/tokenizer.py``. Each side carries its own copy on purpose.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

TOKENIZER_NAME = "o200k_base"
TIKTOKEN_VERSION = "0.13.0"
VOCABULARY_SHA256 = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
O200K_SPECIAL_TOKENS = {
    "<|endoftext|>": 199999,
    "<|endofprompt|>": 200018,
}
O200K_PAT_STR = "|".join(
    [
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n/]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)

# Chat formats wrap every message in role and delimiter tokens, and the reply
# is primed with a few more. These are the OpenAI chat-format constants; the
# per-model coefficient absorbs whatever a provider does differently.
MESSAGE_OVERHEAD_TOKENS = 4
REQUEST_OVERHEAD_TOKENS = 3
# Image bytes are never tokenized as text. One block counts as this much.
IMAGE_BLOCK_TOKENS = 1024

_CACHE_MIN_CHARS = 64
_CACHE_MAX_ENTRIES = 16384
_IMAGE_BLOCK_TYPES = frozenset({"image", "image_url", "input_image"})
_TEXT_BLOCK_KEYS = ("text", "thinking", "reasoning")
_BINARY_BLOCK_KEYS = frozenset({"data", "image_url", "source", "url"})


class TokenizerUnavailableError(RuntimeError):
    """The pinned vocabulary or tiktoken is missing or does not match."""


def vocabulary_path() -> Path:
    return Path(__file__).resolve().parent / "tokenizers" / "o200k_base.tiktoken"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def get_encoding() -> Any:
    path = vocabulary_path()
    if not path.is_file():
        raise TokenizerUnavailableError("pinned o200k_base vocabulary is missing")
    if _file_sha256(path) != VOCABULARY_SHA256:
        raise TokenizerUnavailableError("pinned o200k_base vocabulary digest mismatch")
    try:
        import tiktoken
        from tiktoken.core import Encoding
        from tiktoken.load import load_tiktoken_bpe
    except ImportError as exc:
        raise TokenizerUnavailableError(f"tiktoken {TIKTOKEN_VERSION} is not installed") from exc
    if getattr(tiktoken, "__version__", None) != TIKTOKEN_VERSION:
        raise TokenizerUnavailableError(
            f"tiktoken {TIKTOKEN_VERSION} is required, found {getattr(tiktoken, '__version__', '?')}"
        )
    ranks = load_tiktoken_bpe(str(path), expected_hash=VOCABULARY_SHA256)
    return Encoding(
        name=TOKENIZER_NAME,
        pat_str=O200K_PAT_STR,
        mergeable_ranks=ranks,
        special_tokens=O200K_SPECIAL_TOKENS,
    )


class _CountCache:
    """Bounded LRU from a content digest to its local count.

    Compression checks count the same history again before every call. Keys
    are digests, so the cache never holds a second copy of large texts.
    """

    def __init__(self, max_entries: int = _CACHE_MAX_ENTRIES) -> None:
        self._entries: OrderedDict[bytes, int] = OrderedDict()
        self._max = max_entries
        self._lock = threading.Lock()

    def get(self, key: bytes) -> int | None:
        with self._lock:
            value = self._entries.get(key)
            if value is not None:
                self._entries.move_to_end(key)
            return value

    def put(self, key: bytes, value: int) -> None:
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._max:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_cache = _CountCache()


def clear_count_cache() -> None:
    _cache.clear()


def count_text(text: str | None) -> int:
    """Raw o200k count of one text. Special-token strings count as plain text."""
    if not text:
        return 0
    if not isinstance(text, str):
        text = str(text)
    if len(text) < _CACHE_MIN_CHARS:
        return len(get_encoding().encode_ordinary(text))
    key = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()
    cached = _cache.get(key)
    if cached is not None:
        return cached
    value = len(get_encoding().encode_ordinary(text))
    _cache.put(key, value)
    return value


def _json_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _content_count(content: Any) -> int:
    if content is None:
        return 0
    if isinstance(content, str):
        return count_text(content)
    if not isinstance(content, (list, tuple)):
        return count_text(_json_text(content))
    total = 0
    for block in content:
        if isinstance(block, str):
            total += count_text(block)
            continue
        if not isinstance(block, Mapping):
            total += count_text(_json_text(block))
            continue
        block_type = block.get("type")
        if block_type in _IMAGE_BLOCK_TYPES:
            total += IMAGE_BLOCK_TOKENS
            continue
        texts = [block[key] for key in _TEXT_BLOCK_KEYS if isinstance(block.get(key), str)]
        if texts:
            total += sum(count_text(text) for text in texts)
            continue
        rest = {key: value for key, value in block.items() if key not in _BINARY_BLOCK_KEYS}
        total += count_text(_json_text(rest))
    return total


def _tool_call_count(tool_calls: Iterable[Any]) -> int:
    total = 0
    for call in tool_calls or ():
        if not isinstance(call, Mapping):
            total += count_text(_json_text(call))
            continue
        function = call.get("function")
        if isinstance(function, Mapping):
            # OpenAI dict form: arguments already travel as a JSON string.
            total += count_text(str(function.get("name") or ""))
            total += count_text(_json_text(function.get("arguments") or ""))
        else:
            total += count_text(str(call.get("name") or ""))
            total += count_text(_json_text(call.get("args") or {}))
    return total


def _replayed_reasoning_count(message: Any, content: Any) -> int:
    if isinstance(message, Mapping):
        reasoning = message.get("reasoning_content")
        additional = message.get("additional_kwargs")
    else:
        reasoning = None
        additional = getattr(message, "additional_kwargs", None)
    if not reasoning and isinstance(additional, Mapping):
        reasoning = additional.get("reasoning_content")
    if not isinstance(reasoning, str) or not reasoning:
        return 0
    if isinstance(content, (list, tuple)):
        from src.core.utils import message_content_reasoning

        # Restored history can carry a text projection of its native blocks.
        blocks = content if isinstance(content, list) else list(content)
        if message_content_reasoning(blocks) == reasoning:
            return 0
    return count_text(reasoning)


def count_message(message: Any) -> int:
    """Raw count of one message as it is sent, including structural overhead."""
    if message is None:
        return 0
    if isinstance(message, str):
        return MESSAGE_OVERHEAD_TOKENS + count_text(message)
    if isinstance(message, Mapping):
        content = message.get("content")
        total = MESSAGE_OVERHEAD_TOKENS + _content_count(content)
        total += _replayed_reasoning_count(message, content)
        total += count_text(str(message.get("name") or ""))
        total += _tool_call_count(message.get("tool_calls") or ())
        total += count_text(str(message.get("tool_call_id") or ""))
        return total
    content = getattr(message, "content", None)
    total = MESSAGE_OVERHEAD_TOKENS + _content_count(content)
    total += _replayed_reasoning_count(message, content)
    total += count_text(str(getattr(message, "name", None) or ""))
    total += _tool_call_count(getattr(message, "tool_calls", None) or ())
    total += count_text(str(getattr(message, "tool_call_id", None) or ""))
    return total


def count_messages(messages: Iterable[Any] | None) -> int:
    items = list(messages or ())
    if not items:
        return 0
    return REQUEST_OVERHEAD_TOKENS + sum(count_message(message) for message in items)


def _input_messages(llm_input: Any) -> list[Any] | None:
    if llm_input is None:
        return []
    if isinstance(llm_input, (list, tuple)):
        return list(llm_input)
    to_messages = getattr(llm_input, "to_messages", None)
    if callable(to_messages):
        try:
            return list(to_messages())
        except Exception:
            return None
    if isinstance(llm_input, str):
        return [llm_input]
    if hasattr(llm_input, "content"):
        return [llm_input]
    return None


def count_request(
    llm_input: Any,
    extra: Mapping[str, Any] | None = None,
    llm: Any = None,
) -> int:
    """Raw count of one provider request: messages, tool definitions, extra_body."""
    messages = _input_messages(llm_input)
    total = count_messages(messages) if messages is not None else count_text(_json_text(llm_input))
    extra = extra or {}
    for key in ("tools", "functions", "tool_choice"):
        value = extra.get(key)
        if value is not None:
            total += count_text(_json_text(value))
    bodies: list[Any] = []
    model_body = getattr(llm, "extra_body", None) if llm is not None else None
    if isinstance(model_body, Mapping) and model_body:
        bodies.append(model_body)
    if extra.get("extra_body"):
        bodies.append(extra["extra_body"])
    for body in bodies:
        total += count_text(_json_text(body))
    return total


# ---------------------------------------------------------------------------
# Estimates
# ---------------------------------------------------------------------------

MEDIAN = "median"
P95 = "p95"


@dataclass(frozen=True)
class TokenEstimate:
    tokens: int
    raw_tokens: int
    coefficient: float
    source: str
    model: str | None = None


def apply_coefficient(raw_tokens: int, coefficient: float) -> int:
    if raw_tokens <= 0:
        return 0
    return max(1, math.ceil(raw_tokens * coefficient))


def _estimate(raw: int, model: str | None, kind: str) -> TokenEstimate:
    from src.token_calibration.coefficients import resolve_coefficient

    resolved = resolve_coefficient(model, kind)
    return TokenEstimate(
        tokens=apply_coefficient(raw, resolved.value),
        raw_tokens=raw,
        coefficient=resolved.value,
        source=resolved.source,
        model=resolved.model,
    )


def estimate_request(
    llm_input: Any,
    extra: Mapping[str, Any] | None = None,
    *,
    model: str | None = None,
    kind: str = MEDIAN,
    llm: Any = None,
) -> TokenEstimate:
    return _estimate(count_request(llm_input, extra, llm), model, kind)


def estimate_messages(
    messages: Iterable[Any] | None,
    *,
    model: str | None = None,
    kind: str = MEDIAN,
) -> TokenEstimate:
    return _estimate(count_messages(messages), model, kind)


def estimate_text(text: str | None, *, model: str | None = None, kind: str = MEDIAN) -> TokenEstimate:
    return _estimate(count_text(text), model, kind)


def estimate_text_tokens(text: str | None, model: str | None = None) -> int:
    """Median estimate of one text, for compression and context statistics."""
    return estimate_text(text, model=model).tokens


def estimate_messages_tokens(messages: Iterable[Any] | None, model: str | None = None) -> int:
    return estimate_messages(messages, model=model).tokens


def coefficient_for(model: str | None = None, kind: str = MEDIAN) -> float:
    """Resolved coefficient, for loops that scale many raw counts at once."""
    from src.token_calibration.coefficients import resolve_coefficient

    return resolve_coefficient(model, kind).value
