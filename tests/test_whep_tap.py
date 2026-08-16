"""The aiortc seam: does decrypted RTP actually reach us?

`docs/transports.md` §11a taps `RTCDtlsTransport._handle_rtp_data`, which is a
**private** method. That is the single riskiest dependency in the WHEP
transport, and its failure mode is the dangerous kind: if an aiortc upgrade
renames or reroutes it, our override is simply never called and the stream
reports zero packets. No exception, no traceback — a WHEP capture that just
returns nothing, indistinguishable from a dead camera.

So these tests are the tripwire, and they are deliberately of two kinds:

* **Shape** — the attribute exists, is a coroutine, and takes the arguments we
  rely on. Cheap, and pins the contract we read out of the source.
* **Behavior** — bytes pushed at the transport come out of our sink. This is
  the one that matters. A shape test passes against a method that is still
  present but no longer on the receive path.
"""
from __future__ import annotations

import asyncio
import inspect

import pytest

aiortc = pytest.importorskip("aiortc")

from depackr.transports._whep_tap import (
    SEAM_ATTR,
    WhepTap,
    require_whep,
    seam_is_intact,
)


def test_the_seam_exists_on_the_class_we_pinned():
    """If this fails, aiortc moved the tap. Read §11a before changing it —
    the fix is to find the new seam, not to loosen the check."""
    from aiortc.rtcdtlstransport import RTCDtlsTransport

    assert hasattr(RTCDtlsTransport, SEAM_ATTR), (
        f"aiortc {aiortc.__version__} has no RTCDtlsTransport.{SEAM_ATTR} — "
        f"the WHEP tap has moved"
    )


def test_the_seam_is_a_coroutine_taking_raw_bytes():
    """Two properties we depend on: it is awaited, and the first parameter is
    the decrypted payload rather than a parsed packet. Tapping a parsed object
    would make aiortc's parser authoritative for WHEP only."""
    from aiortc.rtcdtlstransport import RTCDtlsTransport

    method = getattr(RTCDtlsTransport, SEAM_ATTR)
    assert inspect.iscoroutinefunction(method)

    params = list(inspect.signature(method).parameters)
    assert params[:2] == ["self", "data"], params


def test_seam_is_intact_agrees_with_reality():
    assert seam_is_intact() is True


def test_require_whep_passes_in_this_environment():
    """Non-vacuity: the guard must not be one that always raises."""
    require_whep()


def test_require_whep_names_the_extra_when_aiortc_is_missing(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "aiortc", None)
    monkeypatch.setitem(sys.modules, "aiortc.rtcdtlstransport", None)
    with pytest.raises(RuntimeError, match=r"depackr\[whep\]"):
        require_whep()


def test_require_whep_fails_loudly_when_the_seam_moves(monkeypatch):
    """The whole point. A moved seam must be an error at setup, not silence
    at capture time."""
    from aiortc.rtcdtlstransport import RTCDtlsTransport

    monkeypatch.delattr(RTCDtlsTransport, SEAM_ATTR, raising=True)
    with pytest.raises(RuntimeError) as exc:
        require_whep()

    message = str(exc.value)
    assert SEAM_ATTR in message, "say which seam moved"
    assert aiortc.__version__ in message, "say which version moved it"


# ── Behavior: the part a shape test cannot cover ────────────────────────────

class _FakeTransport:
    """Stands in for RTCDtlsTransport: same seam, records delegation."""

    def __init__(self):
        self.delegated: list[bytes] = []

    async def _handle_rtp_data(self, data: bytes, arrival_time_ms: int) -> None:
        self.delegated.append(data)


def test_tapped_bytes_reach_the_sink():
    transport = _FakeTransport()
    got: list[bytes] = []
    WhepTap(transport, got.append).install()

    asyncio.run(transport._handle_rtp_data(b"\x80\x60rtp-one", 1))
    asyncio.run(transport._handle_rtp_data(b"\x80\x60rtp-two", 2))

    assert got == [b"\x80\x60rtp-one", b"\x80\x60rtp-two"]


def test_the_tap_does_not_delegate_to_aiortc():
    """§11a: overriding, not wrapping. Letting aiortc's receive path continue
    means it decodes every frame into two unbounded queues that nothing
    drains — a leak, not a slow drift."""
    transport = _FakeTransport()
    WhepTap(transport, [].append).install()

    asyncio.run(transport._handle_rtp_data(b"\x80\x60payload", 1))

    assert transport.delegated == [], (
        "delegated to aiortc's receive path — that starts the decoder and "
        "fills RemoteStreamTrack._queue with frames nobody reads"
    )


def test_the_tap_is_per_instance_not_per_class():
    """Two concurrent captures must not feed each other's sink, and the class
    must be left clean for anything else in the process."""
    from aiortc.rtcdtlstransport import RTCDtlsTransport

    original = getattr(RTCDtlsTransport, SEAM_ATTR)

    a, b = _FakeTransport(), _FakeTransport()
    got_a, got_b = [], []
    WhepTap(a, got_a.append).install()
    WhepTap(b, got_b.append).install()

    asyncio.run(a._handle_rtp_data(b"for-a", 1))
    asyncio.run(b._handle_rtp_data(b"for-b", 2))

    assert got_a == [b"for-a"]
    assert got_b == [b"for-b"]
    assert getattr(RTCDtlsTransport, SEAM_ATTR) is original, \
        "patched the class, not the instance"


def test_remove_restores_the_original_method():
    transport = _FakeTransport()
    got: list[bytes] = []
    tap = WhepTap(transport, got.append)
    tap.install()
    tap.remove()

    asyncio.run(transport._handle_rtp_data(b"after-removal", 1))

    assert got == [], "sink still receiving after remove()"
    assert transport.delegated == [b"after-removal"], "original not restored"


def test_installing_on_a_transport_without_the_seam_is_refused():
    class Bare:
        pass

    with pytest.raises(RuntimeError, match=SEAM_ATTR):
        WhepTap(Bare(), [].append).install()


# ── The seam against real aiortc, not a stand-in ─────────────────────────────
#
# Everything above either inspects the class or drives a fake with the same
# method name. Neither can catch the failure that actually matters: a seam that
# still *exists* but is no longer on the receive path. Only real ICE, real
# DTLS and real SRTP prove packets flow through it.
#
# Two loopback peer connections, offer/answer exchanged in-process with no
# signaling server. No external binaries and no network — the same standard as
# the UDP socketpair tests in test_rtp_wire.py. ~0.2s once ICE is told not
# to go looking for a STUN server it cannot use (§14a).

def _loopback_capture(packet_target: int = 5, deadline: float = 20.0):
    """Send video between two local peers; return (tapped, decoded_queued)."""
    import fractions  # noqa: F401  (kept: VideoStreamTrack timing contract)

    import av
    from aiortc import (
        RTCConfiguration,
        RTCPeerConnection,
        RTCSessionDescription,
    )
    from aiortc.mediastreams import VideoStreamTrack

    class _Green(VideoStreamTrack):
        async def recv(self):
            pts, time_base = await self.next_timestamp()
            frame = av.VideoFrame(160, 120, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            frame.pts, frame.time_base = pts, time_base
            return frame

    async def run():
        import time

        # No ICE servers. aiortc otherwise defaults to Google's public STUN
        # and blocks ~5s per peer gathering candidates it does not need on
        # loopback — 10.3s of setup versus 0.19s. See docs/transports.md §14a.
        no_stun = RTCConfiguration(iceServers=[])
        sender = RTCPeerConnection(no_stun)
        receiver = RTCPeerConnection(no_stun)
        tapped: list[bytes] = []
        tap = None
        try:
            sender.addTrack(_Green())
            receiver.addTransceiver("video", direction="recvonly")

            offer = await receiver.createOffer()
            await receiver.setLocalDescription(offer)
            await sender.setRemoteDescription(RTCSessionDescription(
                receiver.localDescription.sdp, receiver.localDescription.type))
            answer = await sender.createAnswer()
            await sender.setLocalDescription(answer)
            await receiver.setRemoteDescription(RTCSessionDescription(
                sender.localDescription.sdp, sender.localDescription.type))

            rtp_receiver = receiver.getReceivers()[0]
            tap = WhepTap(rtp_receiver.transport, tapped.append).install()

            started = time.monotonic()
            while len(tapped) < packet_target:
                if time.monotonic() - started > deadline:
                    break
                await asyncio.sleep(0.05)
            # Sampled here, while the session is live. Reading it after
            # close() sees the decoder worker's end-of-stream sentinel and
            # reports a queue depth of 1 that has nothing to do with frames.
            decoded_queued = rtp_receiver._track._queue.qsize()
            return tapped, decoded_queued
        finally:
            if tap is not None:
                tap.remove()
            await sender.close()
            await receiver.close()

    return asyncio.run(run())


def test_real_srtp_reaches_the_tap_as_parsable_rtp():
    """The tripwire that means something.

    Proves three things a shape test cannot: the seam is on the live receive
    path, the bytes arrive *decrypted*, and they are raw RTP rather than a
    parsed object — so `depacketize/packet.py` stays the one parser.
    """
    from depackr.depacketize.packet import parse_rtp_packet

    tapped, _ = _loopback_capture()

    assert tapped, (
        "no RTP reached the tap over a real peer connection — the seam exists "
        "but is no longer on the receive path"
    )
    packet = parse_rtp_packet(tapped[0])
    assert packet is not None, "tapped bytes are not RTP our own parser reads"
    assert packet.payload, "empty payload — tapped above SRTP decryption?"


def test_the_override_keeps_aiortcs_decoder_idle():
    """§11a's reason for overriding rather than wrapping, against real aiortc.

    If the receive path still ran, frames would decode into
    `RemoteStreamTrack._queue`, which has no maxsize and nothing draining it.
    An empty queue after real packets flowed is the proof it never started.
    """
    tapped, decoded_queued = _loopback_capture()

    assert tapped, "no packets flowed; the assertion below would be vacuous"
    assert decoded_queued == 0, (
        f"aiortc decoded {decoded_queued} frames despite the override — that "
        f"queue is unbounded and nothing drains it"
    )
