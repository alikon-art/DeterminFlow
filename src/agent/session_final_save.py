"""Final persistence boundary before releasing a runtime Session object."""
from __future__ import annotations

import asyncio
from collections.abc import Callable


async def drain_disk_save(save: asyncio.Task) -> None:
    """Repeated cancellation cannot release ownership before the worker finishes."""
    try:
        await asyncio.shield(save)
    except asyncio.CancelledError:
        while not save.done():
            try:
                await asyncio.shield(save)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if save.done() and not save.cancelled():
            save.exception()
        raise


async def final_runtime_save(session, *, detach: Callable[[], bool] | None = None) -> None:
    """Drain queued writes, then detach the exact saved owner without an await gap."""
    while True:
        save = asyncio.create_task(session.async_save(force=True, strict=True))
        await drain_disk_save(save)
        if detach is None:
            return
        # A persistence flush can be queued behind the final save. A failed
        # non-strict flush restores dirty, requiring another strict save.
        async with session._save_lock:
            pass
        if session._save_dirty:
            continue
        if not detach():
            raise RuntimeError(f"Session detach refused: {session.session_id}")
        return
