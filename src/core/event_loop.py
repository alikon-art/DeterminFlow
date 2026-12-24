"""Standard asyncio loops required by invocation-owned POSIX process groups."""
from __future__ import annotations

import asyncio
import logging
import sys


logger = logging.getLogger(__name__)


def configure_standard_asyncio() -> None:
    """Python 3.11 subprocess watchers still consult the global policy."""
    asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())


def create_standard_event_loop() -> asyncio.AbstractEventLoop:
    """Bypass a global third-party policy; Windows subprocesses need Proactor."""
    configure_standard_asyncio()
    if sys.platform == "win32":
        return asyncio.ProactorEventLoop()
    return asyncio.SelectorEventLoop()


def log_running_event_loop(role: str) -> str:
    """Record the running implementation, rather than only the requested setting."""
    loop_type = type(asyncio.get_running_loop())
    implementation = f"{loop_type.__module__}.{loop_type.__qualname__}"
    logger.info("runtime_event_loop role=%s implementation=%s", role, implementation)
    return implementation
