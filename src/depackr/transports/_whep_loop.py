# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Where async stops. A private event loop on a thread of its own.

depackr's API is synchronous and stays that way; aiortc is asyncio. §13 puts
the seam at the transport edge, so nothing under ``codec/`` or ``depacketize/``
ever sees a coroutine. This module is that seam.

**Why a dedicated thread and not** ``asyncio.run()``. The obvious approach
works until the caller blocks — and blocking is precisely what the caller does,
inside ``collect()``, for seconds at a time. A loop nobody services does not
read sockets, so RTP stops arriving exactly while depackr waits for it. The
capture returns nothing on a connection that negotiated perfectly, which is
indistinguishable from a dead source. Owning a thread means the loop keeps
servicing the transport no matter what the caller is doing.

It also disposes of the reentrancy hazard: ``asyncio.run()`` raises if the
calling thread already drives a loop, so a caller using depackr from inside
their own async application would get an error from a library that never
advertised itself as async. With a separate thread the question does not arise.
"""
from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine
from typing import Any, Self

#: How long to wait for the loop thread to come up or wind down. Generous:
#: exceeding it means something is wedged, and hanging a capture is worse than
#: raising.
_LIFECYCLE_TIMEOUT = 10.0


class LoopThread:
    """An asyncio event loop running on a private thread.

    Not general-purpose plumbing — it exists so a synchronous
    ``validate_whep_stream`` can drive aiortc while the calling thread blocks
    in the collection loop.
    """

    __slots__ = ("_closed", "_loop", "_ready", "_thread")

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run_forever, name="depackr-whep-loop", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=_LIFECYCLE_TIMEOUT):
            raise RuntimeError("WHEP event loop thread failed to start")

    def _run_forever(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    @property
    def is_running(self) -> bool:
        return not self._closed and self._thread.is_alive()

    def run(self, coro: Coroutine[Any, Any, Any],
            timeout: float | None = None) -> Any:
        """Run a coroutine on the loop and block until it returns.

        Exceptions propagate to the caller unchanged — a failure inside the
        loop must arrive as itself, not as a timeout or a swallowed ``None``.
        """
        self._reject_if_closed(coro)
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout)

    def spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        """Start a coroutine on the loop without waiting for it.

        For work that should run *alongside* the caller — the peer connection
        servicing itself while ``collect()`` blocks.
        """
        self._reject_if_closed(coro)
        asyncio.run_coroutine_threadsafe(coro, self._loop)

    def _reject_if_closed(self, coro: Coroutine[Any, Any, Any]) -> None:
        """Refuse work after close, closing the coroutine on the way out.

        Raising while leaving it un-awaited emits a `RuntimeWarning` from
        somewhere unrelated later, which is a poor way to learn the loop was
        already shut down.
        """
        if self._closed:
            coro.close()
            raise RuntimeError("WHEP event loop is closed")

    def close(self) -> None:
        """Cancel outstanding work, stop the loop, join the thread.

        Idempotent, and deliberately does not wait for tasks to finish on
        their own: a WHEP session ends with a peer connection still receiving,
        and teardown that hangs on a live task is worse than one that cancels
        it.
        """
        if self._closed:
            return
        self._closed = True
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._cancel_all, loop)
            loop.call_soon_threadsafe(loop.stop)
        self._thread.join(timeout=_LIFECYCLE_TIMEOUT)

    @staticmethod
    def _cancel_all(loop: asyncio.AbstractEventLoop) -> None:
        for task in asyncio.all_tasks(loop):
            task.cancel()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
