"""Opaque cache-routing identity for provider requests from a Core session."""

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

SESSION_FINGERPRINT_HEADER = "X-DeterminFlow-Session-Fingerprint"


@dataclass
class _Binding:
    fingerprint: str | None


_binding: ContextVar[_Binding | None] = ContextVar("session_fingerprint", default=None)


@contextmanager
def bind_session_fingerprint(session_id: str, created_at: str) -> Iterator[None]:
    """Bind the session identity for the lifetime of a Core invocation."""

    # Legacy Core session IDs are short. Their persisted creation time keeps
    # unrelated installations or later reuse of an ID from sharing a digest.
    identity = f"determinflow-session:v1\0{session_id}\0{created_at}"
    fingerprint = hashlib.sha256(identity.encode("utf-8")).hexdigest() if session_id and created_at else None
    binding = _Binding(fingerprint)
    token = _binding.set(binding)
    try:
        yield
    finally:
        # Tasks that inherited the context must stop using it after scope exit.
        binding.fingerprint = None
        _binding.reset(token)


def current_session_fingerprint() -> str | None:
    binding = _binding.get()
    return binding.fingerprint if binding is not None else None
