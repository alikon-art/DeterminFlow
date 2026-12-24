"""Process-wide assistant turn activity, read by the release drain.

Workflow tasks and novel jobs persist their own activity. Standalone assistant
turns live only in this process, so a draining runtime refuses new
user-initiated turns here and reports what is still running: turns are counted
from admission until they finish, and every session invocation is counted
while it holds its invocation scope.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

DRAINING_MESSAGE = "系统维护中，暂不接受新的对话消息，请稍后重试"


class RuntimeDraining(RuntimeError):
    """A new user-initiated turn arrived while the runtime is draining."""

    code = "runtime_draining"

    def __init__(self, retry_after_seconds: int):
        super().__init__(DRAINING_MESSAGE)
        self.retry_after_seconds = retry_after_seconds


_lock = threading.Lock()
_admitted_turns = 0
_invocations: weakref.WeakSet[Any] = weakref.WeakSet()


def _execution_control() -> dict[str, Any]:
    from src.config import DATA_DIR, WORKFLOWS_DIR
    from src.workflow.execution_control import ExecutionControl

    return ExecutionControl(DATA_DIR, WORKFLOWS_DIR).read()


def ensure_accepting_user_turns() -> None:
    """Raise RuntimeDraining when the runtime no longer accepts new turns."""
    state = _execution_control()
    if not state["accepting_new_tasks"]:
        raise RuntimeDraining(state["retry_after_seconds"])


def admit_user_turn(*, refuse_when_draining: bool = True) -> Callable[[], None]:
    """Count one user-initiated turn and return the callable that ends it.

    The admission check and the count happen without yielding to the event
    loop, so a drain that reads zero afterwards cannot miss an admitted turn.
    Continuations of a turn that already exists (an extension continuation, a
    checkpoint resume) pass ``refuse_when_draining=False``: they are counted
    but never refused, because the drain is waiting for that turn to finish.
    """
    global _admitted_turns
    if refuse_when_draining:
        ensure_accepting_user_turns()
    with _lock:
        _admitted_turns += 1
    released = False

    def release() -> None:
        nonlocal released
        global _admitted_turns
        with _lock:
            if released:
                return
            released = True
            _admitted_turns -= 1

    return release


@contextmanager
def user_turn(*, refuse_when_draining: bool = True) -> Iterator[None]:
    release = admit_user_turn(refuse_when_draining=refuse_when_draining)
    try:
        yield
    finally:
        release()


def invocation_started(session: Any) -> None:
    with _lock:
        _invocations.add(session)


def invocation_finished(session: Any) -> None:
    with _lock:
        _invocations.discard(session)


def snapshot() -> dict[str, Any]:
    with _lock:
        admitted = _admitted_turns
        active = len(_invocations)
    return {
        "admitted_user_turns": admitted,
        "active_invocations": active,
        "quiescent": admitted == 0 and active == 0,
    }
