"""Blocking work on shards that must not outlive the slot that bounds its memory."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress


async def finish_in_thread[**P, T](call: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """``asyncio.to_thread``, but a cancelled caller waits until the thread is done.

    A thread cannot be stopped and keeps its shard in memory, so whoever limits the shards held at
    once must not count it as gone before.
    """
    work = asyncio.create_task(asyncio.to_thread(call, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        while not work.done():  # a second cancellation does not stop the thread either
            with suppress(asyncio.CancelledError):
                await asyncio.wait({work})
        work.exception()  # looked at, so that asyncio does not log it as forgotten
        raise
