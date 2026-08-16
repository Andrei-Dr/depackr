"""The sync/async boundary — and the deadlock it exists to prevent.

depackr's API is synchronous; aiortc is asyncio. §13 fixes the seam at the
transport edge, so nothing under `codec/` or `depacketize/` ever learns what a
coroutine is. That leaves one question: *whose* thread runs the loop.

The obvious answer is wrong in a way no unit test of the pieces would show.
`asyncio.run()` on the calling thread works right up until the caller blocks —
and the caller's whole job is to block, inside `collect()`, for seconds at a
time. A loop that is not being serviced does not read sockets, so RTP stops
arriving exactly while depackr is waiting for it. The capture returns nothing,
on a connection that negotiated perfectly.

So the loop gets its own thread, and the tests below prove the property that
matters: **packets keep arriving while the caller is blocked.** Proven against
a real peer connection with real ICE, DTLS and SRTP, because a mock event loop
cannot deadlock and so cannot demonstrate the absence of a deadlock.
"""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

pytest.importorskip("aiortc")

from depackr.transports._whep_loop import LoopThread


def test_it_runs_a_coroutine_and_returns_the_value():
    async def answer():
        await asyncio.sleep(0)
        return 42

    with LoopThread() as loop:
        assert loop.run(answer()) == 42


def test_exceptions_cross_the_boundary_intact():
    """A failure inside the loop must reach the caller as itself, not as a
    timeout or a swallowed None."""
    async def boom():
        raise ValueError("from the loop")

    with LoopThread() as loop, pytest.raises(ValueError, match="from the loop"):
        loop.run(boom())


def test_it_works_from_a_thread_with_no_event_loop():
    async def ping():
        return "pong"

    with LoopThread() as loop:
        assert loop.run(ping()) == "pong"


def test_it_works_from_inside_a_callers_running_loop():
    """The reentrancy hazard §13 names.

    `asyncio.run()` raises when the calling thread already drives a loop, so a
    user calling depackr from their own async application would get an error
    from a library that never advertised itself as async. Owning a separate
    thread makes the question moot.
    """
    async def caller():
        # A synchronous depackr call, made from inside a running loop.
        def blocking_depackr_call():
            async def work():
                return "ok"
            with LoopThread() as loop:
                return loop.run(work())

        return await asyncio.get_running_loop().run_in_executor(
            None, blocking_depackr_call)

    assert asyncio.run(caller()) == "ok"


def test_the_loop_keeps_running_while_the_caller_blocks():
    """The deadlock proof, without a peer connection.

    A task scheduled on the loop must keep ticking while the caller sits in a
    blocking sleep — that is the whole reason for the extra thread.
    """
    ticks = []

    async def ticker():
        while True:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.01)

    with LoopThread() as loop:
        loop.spawn(ticker())
        time.sleep(0.3)          # the caller blocks, as `collect()` does
        during = len(ticks)

    assert during > 5, f"loop ticked {during} times while the caller blocked"


def test_close_is_idempotent_and_stops_the_thread():
    loop = LoopThread()
    loop.close()
    loop.close()

    assert not loop.is_running


def test_using_it_after_close_says_so():
    loop = LoopThread()
    loop.close()

    async def work():
        return 1

    with pytest.raises(RuntimeError, match="closed"):
        loop.run(work())


def test_close_cancels_work_still_in_flight():
    """Teardown must not hang on a task that never finishes — a WHEP session
    ends with a peer connection still receiving."""
    started = threading.Event()

    async def forever():
        started.set()
        await asyncio.sleep(3600)

    loop = LoopThread()
    loop.spawn(forever())
    assert started.wait(timeout=5)

    closed_at = time.monotonic()
    loop.close()

    assert time.monotonic() - closed_at < 5.0, "close() hung on a live task"
    assert not loop.is_running


# ── Against a real peer connection ───────────────────────────────────────────

def test_rtp_keeps_arriving_while_the_caller_blocks_in_collect():
    """The property the whole design turns on, end to end.

    Two loopback peers, real ICE/DTLS/SRTP, the tap feeding a `WhepCollector`,
    and the caller doing what depackr actually does: block in `collect()`. If
    the loop were on this thread, `collect()` would starve it and the byte
    count would be flat.
    """
    import av
    from aiortc import (
        RTCConfiguration,
        RTCPeerConnection,
        RTCSessionDescription,
    )
    from aiortc.mediastreams import VideoStreamTrack

    from depackr.transports._whep_collector import WhepCollector
    from depackr.transports._whep_tap import WhepTap

    class _Green(VideoStreamTrack):
        async def recv(self):
            pts, tb = await self.next_timestamp()
            frame = av.VideoFrame(160, 120, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            frame.pts, frame.time_base = pts, tb
            return frame

    no_stun = RTCConfiguration(iceServers=[])
    state = {}

    async def connect():
        sender = RTCPeerConnection(no_stun)
        receiver = RTCPeerConnection(no_stun)
        state["pcs"] = (sender, receiver)
        sender.addTrack(_Green())
        receiver.addTransceiver("video", direction="recvonly")

        offer = await receiver.createOffer()
        await receiver.setLocalDescription(offer)
        await sender.setRemoteDescription(RTCSessionDescription(
            receiver.localDescription.sdp, receiver.localDescription.type))
        answer = await sender.createAnswer()
        await sender.setLocalDescription(answer)

        rtp_receiver = receiver.getReceivers()[0]
        state["tap"] = WhepTap(rtp_receiver.transport,
                               state["collector"].feed).install()

        await receiver.setRemoteDescription(RTCSessionDescription(
            sender.localDescription.sdp, sender.localDescription.type))

    async def teardown():
        state["tap"].remove()
        for pc in state["pcs"]:
            await pc.close()

    # VP8 is what these two negotiate; the payload type is irrelevant here,
    # only that bytes keep flowing while this thread is blocked.
    collector = WhepCollector(payload_type=97)
    state["collector"] = collector

    with LoopThread() as loop:
        loop.run(connect(), timeout=20)

        before = collector.bytes_read
        collector.collect(1.0, allow_early_stop=False)   # the caller blocks
        after = collector.bytes_read

        loop.run(teardown(), timeout=10)

    assert after > before, (
        "no RTP arrived during a 1s blocking collect() — the event loop is "
        "starved while the caller waits, which is the WHEP-only deadlock"
    )
    assert collector.payload_types(), "nothing was bucketed at all"
