# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""WHEP transport entrypoints: POST an offer, tap the RTP, depacketize it.

The third transport, and the one where the genuinely new code is a handshake
rather than a depacketizer. Everything downstream of the tap is shared with
RTSP and RTP-direct: same sources, same access-unit assembly, same capture
loop, same counters.

The session, in order, because the order is load-bearing:

1. Parse the URL into an HTTP endpoint (:mod:`~depackr.net.url`).
2. Build a ``recvonly`` peer connection on a private event loop thread,
   constrained to the codecs depackr can actually read.
3. POST the offer, take ``201`` + ``Location`` + the answer
   (:mod:`._whep_wire`).
4. Read the **negotiated** payload type and codec out of the answer. The
   server chooses both; offering H.265 at 103 does not mean receiving it at
   103.
5. Install the tap **before** ``setRemoteDescription``, so no packet can
   arrive before something is listening for it.
6. Apply the remote description. Media starts.
7. Capture through the shared loop, then DELETE the resource.

Two things this module deliberately does not own: the private aiortc seam
(:mod:`._whep_tap`) and the sync/async boundary (:mod:`._whep_loop`). Both are
isolated so a break in either has one place to look.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..constants import DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT
from ..depacketize.codecs import audio_format_from_sdp
from ..net.sdp import parse_sdp
from ..net.url import parse_whep_url
from ._result import RtpDetail, StreamValidation, WhepDetail
from ._whep_codecs import (
    audio_codec_preferences,
    codec_preferences,
    register_offer_codecs,
)
from ._whep_collector import WhepCollector
from ._whep_loop import LoopThread
from ._whep_tap import WhepRtcpTap, WhepTap, require_whep
from ._whep_wire import delete_resource, post_offer

#: How long to wait for the peer connection to be built and for teardown.
#: Generous — exceeding it means something is wedged.
_SETUP_TIMEOUT = 30.0

#: Poll interval while waiting for the first packet. Short: the answer
#: usually arrives within a few of these, and the cost of asking is a
#: dictionary lookup behind a lock.
_MEDIA_POLL = 0.02


@dataclass
class _WhepSession:
    """A live WHEP session, or the reason there isn't one."""

    detail: WhepDetail = field(default_factory=WhepDetail)
    loop: LoopThread | None = None
    pc: Any = None
    tap: WhepTap | None = None
    collector: WhepCollector | None = None
    resource_url: str | None = None
    answer_sdp: dict = field(default_factory=dict)
    #: Every payload type the answer resolved to a depacketizable codec.
    #: Which one is real is decided by traffic, not by SDP order.
    candidates: dict = field(default_factory=dict)
    #: Resolved audio track, when one was asked for and the answer carried it.
    audio_format: Any = None
    error: str | None = None

    def audio_request(self):
        """The audio selection to hand a clip, or ``None``.

        The payload type comes from the *answer*, which is the only place it is
        knowable: the server assigns it, and offering Opus at 96 does not mean
        receiving it at 96.
        """
        from ..codec.audio_out import AudioRequest

        if self.audio_format is None:
            return None
        return AudioRequest(fmt=self.audio_format,
                            select=self.audio_format.payload_type)

    def resolve_codec(self) -> tuple[int | None, str | None]:
        """The payload type media actually arrived on, and its codec."""
        if self.collector is None:
            return None, None
        active = self.collector.active_payload_type()
        return active, self.candidates.get(active) if active else None

    @property
    def playing(self) -> bool:
        return self.error is None


class _Taps:
    """One or more installed taps, removed together.

    A list rather than a single tap because BUNDLE is negotiated, not
    guaranteed: with it there is one DTLS transport and one tap, without it
    there is one per media section. Teardown must not depend on which happened.
    """

    __slots__ = ("_taps",)

    def __init__(self, taps):
        self._taps = list(taps)

    def __len__(self) -> int:
        return len(self._taps)

    def remove(self) -> None:
        for tap in self._taps:
            tap.remove()


def install_taps(pc, sink, rtcp_sink=None, _tap=None) -> _Taps:
    """Tap every **distinct** DTLS transport the peer connection is receiving on.

    Not ``pc.getReceivers()[0].transport``, which is what a single-track session
    made look sufficient. With BUNDLE — which every WHEP server negotiates —
    audio and video share one transport and this installs exactly one tap. A
    server that declines BUNDLE gives each media section its own, and tapping
    only the first would collect one track and silently drop the other.

    Deduplicated by identity because with BUNDLE the *same object* is returned
    for both receivers, and installing twice would feed every packet to the
    collector twice — which reads downstream as a duplicate-heavy stream rather
    than as a bug here.

    Args:
        pc: The peer connection.
        sink: Called with each decrypted RTP datagram.
        rtcp_sink: Called with each decrypted RTCP datagram, if given.
        _tap: Tap factory, for tests. Defaults to :class:`WhepTap`.
    """
    factory = _tap or WhepTap
    seen: set[int] = set()
    taps = []
    for receiver in pc.getReceivers():
        transport = receiver.transport
        if id(transport) in seen:
            continue
        seen.add(id(transport))
        taps.append(factory(transport, sink).install())
        if rtcp_sink is not None and factory is WhepTap:
            # Chained rather than terminal — see WhepRtcpTap on why RTCP is the
            # opposite call from RTP. Optional because losing it costs exact
            # A/V sync, which falls back, rather than costing the capture.
            taps.append(WhepRtcpTap(transport, rtcp_sink).install())
    return _Taps(taps)


def _negotiated_codecs(answer_sdp: str) -> tuple[dict, dict[int, str]]:
    """Every payload type in the answer that depackr can depacketize.

    A mapping, not a single choice, and that distinction is the whole point.
    The server assigns payload types — MediaMTX echoes what it was offered,
    Pion renumbers — and it may list **one payload type per H.264 profile**,
    then transmit on whichever matches its publisher. Reading the m-line's
    first entry gave a payload type that was correctly reported and carried
    nothing: 4MB of RTP, zero access units.

    So every readable type is a candidate and traffic decides between them.
    Taken from ``a=rtpmap``, never the m-line: a pre-ICE answer carries
    ``m=video 0``, so the port says nothing.
    """
    from ..depacketize.codecs import SDP_TO_PYAV

    parsed = parse_sdp(answer_sdp)
    video = parsed.get("video") or {}
    candidates = {}
    for payload_type, entry in (video.get("rtpmaps") or {}).items():
        codec_format = SDP_TO_PYAV.get((entry.get("name") or "").upper())
        if codec_format:
            candidates[payload_type] = codec_format
    return parsed, candidates


def _establish(url: str, *, token: str | None, timeout: float,
               ice_servers: list | None,
               want_audio: bool = False) -> _WhepSession:
    """Run the WHEP handshake to the point where media is flowing."""
    out = _WhepSession()

    try:
        parsed_url = parse_whep_url(url)
    except ValueError as e:
        out.error = f"url_parse: {e}"
        return out

    require_whep()
    register_offer_codecs()

    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

    # No ICE servers by default. aiortc otherwise reaches for Google's public
    # STUN and blocks ~5s per peer gathering candidates that a reachable WHEP
    # server does not need — see docs/transports.md §14a, which is as much
    # about not phoning a third party as about the 54x.
    config = RTCConfiguration(iceServers=ice_servers if ice_servers else [])

    loop = LoopThread()
    out.loop = loop
    pc = None

    try:
        async def build_offer():
            nonlocal pc
            pc = RTCPeerConnection(config)
            transceiver = pc.addTransceiver("video", direction="recvonly")
            transceiver.setCodecPreferences(codec_preferences())
            if want_audio:
                audio = pc.addTransceiver("audio", direction="recvonly")
                audio.setCodecPreferences(audio_codec_preferences())
            offer = await pc.createOffer()
            # aiortc gathers candidates inside setLocalDescription, so the
            # description that comes back is already complete. The base WHEP
            # profile has no trickle, so a complete offer is required.
            await pc.setLocalDescription(offer)
            return pc.localDescription.sdp

        offer_sdp = loop.run(build_offer(), timeout=_SETUP_TIMEOUT)
        out.pc = pc

        posted = post_offer(parsed_url["endpoint"], offer_sdp,
                            token=token, timeout=timeout)
        out.detail.http_status = posted.status
        out.detail.redirect_to = posted.redirect_to
        out.resource_url = posted.resource_url
        out.detail.resource = posted.resource_url
        if posted.error:
            out.error = posted.error
            return out

        out.answer_sdp, candidates = _negotiated_codecs(posted.answer_sdp)
        out.candidates = candidates
        video = out.answer_sdp.get("video") or {}
        out.detail.codec = (video.get("codec") or {}).get("name")

        if not (video.get("rtpmaps") or {}):
            out.error = "whep_no_video_track"
            return out
        if not candidates:
            # The offer is constrained to codecs we can depacketize, so an
            # answer with none of them means the server ignored the
            # constraint. Reported rather than assumed away.
            out.error = "unsupported_codec"
            return out

        out.collector = WhepCollector(payload_type=set(candidates))
        if want_audio:
            out.audio_format = audio_format_from_sdp(out.answer_sdp)

        # Install before the remote description is applied. Media begins the
        # instant the DTLS handshake completes, and a tap fitted afterwards
        # races the first packets — which on a keyframe-first stream is the
        # difference between an immediate capture and waiting out a GOP.
        out.tap = install_taps(pc, out.collector.feed,
                               rtcp_sink=out.collector.feed_rtcp)

        async def apply_answer():
            await pc.setRemoteDescription(
                RTCSessionDescription(posted.answer_sdp, "answer"))
            return (pc.iceConnectionState, pc.connectionState)

        ice_state, dtls_state = loop.run(apply_answer(), timeout=_SETUP_TIMEOUT)
        out.detail.ice_state = ice_state
        out.detail.dtls_state = dtls_state
        return out

    except Exception as e:
        out.error = f"{type(e).__name__}: {str(e)[:120]}"
        return out


def _sdp_name_for(session: _WhepSession, payload_type: int | None) -> str | None:
    """The answer's own name for a payload type, e.g. ``"H265"``."""
    rtpmaps = ((session.answer_sdp.get("video") or {}).get("rtpmaps") or {})
    return (rtpmaps.get(payload_type) or {}).get("name")


def _wait_for_media(collector: WhepCollector, deadline: float) -> bool:
    """Return as soon as any RTP arrives, or when the budget runs out.

    The gate asks one question — did media actually flow — and the answer is
    known the moment the first packet lands. Spending the whole window anyway
    made every validation cost `read_timeout` regardless of how quickly the
    server responded, which on a healthy endpoint is seconds of waiting to
    learn something that was true in the first 100ms. The RTSP gate has always
    returned on first bytes; this now matches it.

    Capture is different and still spends its windows: it needs a keyframe,
    not a packet.
    """
    end_at = time.monotonic() + deadline
    while time.monotonic() < end_at:
        if collector.bytes_read > 0:
            return True
        time.sleep(_MEDIA_POLL)
    return collector.bytes_read > 0


def _release(session: _WhepSession, token: str | None) -> None:
    """Tear the session down. Best effort, and never raises.

    Ordering matters: stop feeding before closing the peer connection, close
    the connection before stopping its loop, and DELETE last so the server is
    released even if the local teardown misbehaves.
    """
    if session.tap is not None:
        session.tap.remove()
    if session.loop is not None:
        try:
            if session.pc is not None:
                session.loop.run(session.pc.close(), timeout=10.0)
        except Exception:
            pass
        session.loop.close()
    if session.resource_url:
        delete_resource(session.resource_url, token=token)


def validate_whep_stream(url: str, *,
                         token: str | None = None,
                         timeout: float = DEFAULT_CONNECT_TIMEOUT,
                         read_timeout: float = DEFAULT_READ_TIMEOUT,
                         ice_servers: list | None = None,
                         do_capture: bool = False) -> StreamValidation:
    """Validate a WHEP endpoint, optionally capturing a frame.

    Args:
        url: ``whep://`` or ``whep+http://``.
        token: Bearer token, if the service wants one (RFC 9725 §4).
        timeout: HTTP timeout for the offer exchange.
        read_timeout: How long to wait for media, and the capture budget.
        ice_servers: STUN/TURN for the NAT case. Empty by default — see §14a.
        do_capture: Also decode a keyframe to JPEG (``[capture]`` extra).

    Returns:
        :class:`StreamValidation` with ``ok=True`` only once RTP actually
        arrived. A negotiated session that sends nothing is a failure, the
        same standard the RTSP gate applies.
    """
    t0 = time.time()
    result = StreamValidation(url=url, ok=False, transport="whep",
                              whep=WhepDetail())

    session = _establish(url, token=token, timeout=timeout,
                         ice_servers=ice_servers)
    result.whep = session.detail
    result.sdp = session.answer_sdp
    try:
        if not session.playing:
            result.error = session.error
            return result

        collector = session.collector
        # Wait for traffic before deciding which payload type is real: the
        # answer's order does not say, and on a multi-profile answer it lies.
        arrived = _wait_for_media(collector, read_timeout)
        payload_type, codec_format = session.resolve_codec()
        result.whep.payload_type = payload_type
        if codec_format:
            result.whep.codec = _sdp_name_for(session, payload_type)

        if not arrived or payload_type is None:
            result.ok = False
            result.error = "whep_no_media"
            # Which tracks *did* arrive is the difference between "the server
            # sent nothing" and "the server sent something we did not select".
            result.whep.tracks_seen = collector.payload_types()
            return result

        if do_capture:
            from ..codec.capture import capture_frame
            cap = capture_frame(collector, codec_format,
                                read_timeout, sdp=session.answer_sdp)
            result.capture = cap
            if cap.stats is not None:
                result.rtp = RtpDetail.from_stats(cap.stats)
            result.ok = cap.rtp_bytes > 0
        else:
            result.ok = True
        result.whep.tracks_seen = collector.payload_types()
        return result
    finally:
        _release(session, token)
        result.elapsed_ms = int((time.time() - t0) * 1000)


def clip_whep_stream(url: str, out_path: str, seconds: float = 5.0, *,
                     token: str | None = None,
                     timeout: float = DEFAULT_CONNECT_TIMEOUT,
                     read_timeout: float = DEFAULT_READ_TIMEOUT,
                     ice_servers: list | None = None,
                     audio: bool = False,
                     auto: bool = False):
    """Capture a short clip from a WHEP endpoint. Requires ``[capture]``.

    Args:
        auto: Write a container the codec can actually go into when the
            requested one cannot carry it, instead of refusing (§26b). Lossless
            — substituting a container is a remux — and reported on
            ``ClipResult.substituted_from``. Never re-encodes. This is the
            transport where it matters most: WHEP negotiates VP8, which has no
            ``.mp4`` path at all.
        audio: Also carry the audio track. Off by default. The offer gains an
            audio transceiver constrained to the codecs depackr can read, and
            the track is selected out of the same collector the video came
            from — the seam the collector was built with, paying off as a
            second selection rather than a second ingest path.
    """
    from ..codec.clip import ClipResult, capture_clip

    session = _establish(url, token=token, timeout=timeout,
                         ice_servers=ice_servers, want_audio=audio)
    try:
        if not session.playing:
            return ClipResult(success=False, error=session.error)
        _wait_for_media(session.collector, read_timeout)
        payload_type, codec_format = session.resolve_codec()
        if payload_type is None:
            return ClipResult(success=False, error="whep_no_media")
        return capture_clip(session.collector, codec_format,
                            out_path, seconds=seconds,
                            sdp=session.answer_sdp,
                            read_timeout=read_timeout, auto=auto,
                            audio=session.audio_request())
    finally:
        _release(session, token)
