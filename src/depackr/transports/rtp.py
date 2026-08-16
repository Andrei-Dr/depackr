# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""RTP-direct transport: receive bare RTP over UDP, no signaling at all.

The sibling of :func:`~depackr.transports.rtsp.validate_rtsp_stream` with the
handshake removed. There is no DESCRIBE to ask what the stream is and no PLAY to
prove it started — a sender is already pushing datagrams at a port and the only
question is whether real frames come out.

That absence creates the one genuinely new problem here: **RTP carries no codec
advertisement.** The payload type is a number whose meaning is defined
out-of-band, so the codec comes from a caller-supplied SDP, a static payload
type (RFC 3551), or sniffing the first packets — in that order of trust.
"""
from __future__ import annotations

import os
import time

from ..constants import DEFAULT_READ_TIMEOUT, STATIC_VIDEO_PT_CODEC
from ..depacketize.bitstream import detect_codec_from_rtp
from ..depacketize.codecs import SDP_TO_PYAV
from ..depacketize.source import DEFAULT_REORDER_WINDOW
from ..depacketize.stats import DepackStats
from ..net.sdp import parse_sdp
from ..net.url import parse_rtp_url
from ._collect import DatagramCollector
from ._result import RtpDetail, StreamValidation
from ._rtp_wire import open_rtp_endpoint

# Packets to sniff before giving up on identifying the codec. A handful is
# plenty — the first payload byte of any recognizable video codec identifies it
# — but one packet may be a fragment continuation whose first byte says nothing.
_SNIFF_PACKETS = 8


def _load_sdp(sdp: str | dict | None) -> dict:
    """Accept a parsed dict, an SDP string, or a path to an SDP file.

    ffmpeg writes an ``.sdp`` file when it publishes plain RTP, so a path is the
    form callers most often already have.
    """
    if not sdp:
        return {}
    if isinstance(sdp, dict):
        return sdp
    text = sdp
    if "\n" not in sdp and "=" not in sdp:
        # No SDP line endings and no key=value: treat it as a filename.
        with open(sdp, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    elif os.path.sep in sdp and os.path.exists(sdp):
        with open(sdp, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
    return parse_sdp(text)


def _codec_from_sdp(sdp: dict) -> str | None:
    """Codec name from ``a=rtpmap``, or an RFC 3551 static payload type."""
    video = sdp.get("video") or {}
    name = (video.get("codec") or {}).get("name")
    if name:
        return SDP_TO_PYAV.get(name.upper())
    try:
        pt = int(video.get("payload_type", -1))
    except (TypeError, ValueError):
        return None
    static = STATIC_VIDEO_PT_CODEC.get(pt)
    return SDP_TO_PYAV.get(static.upper()) if static else None


def _sniff_codec(collector: DatagramCollector) -> str | None:
    """Identify the codec from the payloads themselves.

    Last resort, and genuinely necessary: with no SDP and a dynamic payload type
    there is nothing else to go on. Reads through several packets because the
    first one may be a fragment continuation, whose leading byte describes the
    fragmentation rather than the codec.
    """
    for i, packet in enumerate(collector.packets(DepackStats())):
        codec = detect_codec_from_rtp(packet.payload)
        if codec:
            return codec
        if i >= _SNIFF_PACKETS:
            break
    return None


def validate_rtp_stream(url: str,
                        sdp: str | dict | None = None,
                        read_timeout: float = DEFAULT_READ_TIMEOUT,
                        reorder_window: int = DEFAULT_REORDER_WINDOW,
                        ssrc: int | None = None,
                        do_capture: bool = False) -> StreamValidation:
    """Bind a UDP port and verify real RTP video arrives on it.

    Unlike RTSP there is nothing to negotiate, so "valid" means exactly one
    thing: packets arrived, they depacketized, and (with ``do_capture``) a frame
    decoded out of them.

    Args:
        url: ``rtp://`` URL naming the **local bind**, not a peer — see
            :func:`~depackr.net.url.parse_rtp_url`. A multicast address joins
            that group.
        sdp: Parsed SDP dict, SDP text, or a path to an ``.sdp`` file. Optional,
            but the only fully reliable way to know the codec: RTP has no
            in-band advertisement, so without it depackr falls back to a static
            payload type or sniffing.
        read_timeout: Seconds to wait for packets.
        reorder_window: Packets the source may hold back to repair reordering.
            Larger tolerates more jitter at the cost of latency.
        ssrc: Pin to one synchronization source. Defaults to locking onto the
            first seen, which matters because a single port can carry several.
        do_capture: Decode a JPEG snapshot (requires the ``[capture]`` extra).

    Returns:
        :class:`StreamValidation` with ``transport="rtp"``. ``ok`` is True only
        if RTP genuinely arrived and yielded a usable stream.
    """
    t0 = time.time()
    try:
        parsed = parse_rtp_url(url)
    except ValueError as e:
        return StreamValidation(url=url, ok=False, transport="rtp",
                                error=f"url_parse: {e}",
                                elapsed_ms=int((time.time() - t0) * 1000))

    result = StreamValidation(url=url, ok=False, transport="rtp",
                              host=parsed["host"], port=parsed["port"])
    parsed_sdp = {}
    try:
        parsed_sdp = _load_sdp(sdp)
    except OSError as e:
        result.error = f"sdp_read: {e}"
        result.elapsed_ms = int((time.time() - t0) * 1000)
        return result
    result.sdp = parsed_sdp

    try:
        with open_rtp_endpoint(parsed["host"], parsed["port"],
                               multicast=parsed["multicast"],
                               family=parsed["family"]) as endpoint:
            result.port = endpoint.port
            collector = DatagramCollector(endpoint.sock,
                                          reorder_window=reorder_window,
                                          ssrc=ssrc)
            collector.collect(read_timeout, allow_early_stop=True)

            if collector.bytes_read == 0:
                result.error = "no_rtp_data"
                result.elapsed_ms = int((time.time() - t0) * 1000)
                return result

            codec_fmt = _codec_from_sdp(parsed_sdp) or _sniff_codec(collector)
            if not codec_fmt:
                # Packets arrived but nothing identifies them. Without a codec
                # there is no depacketizer to run, so this is a failure rather
                # than a partial success — reporting ok=True here would mean
                # "something arrived", which is exactly the lie the liveness
                # gate exists to prevent.
                result.error = "unknown_codec"
                result.rtp = RtpDetail.from_stats(_drain_stats(collector))
                result.elapsed_ms = int((time.time() - t0) * 1000)
                return result

            if do_capture:
                from ..codec.capture import capture_frame
                cap = capture_frame(collector, codec_fmt, read_timeout,
                                    sdp=parsed_sdp)
                result.capture = cap
                if cap.stats is not None:
                    result.rtp = RtpDetail.from_stats(cap.stats)
                result.ok = cap.rtp_bytes > 0
            else:
                stats = DepackStats()
                units = _depacketize(collector, codec_fmt, stats, parsed_sdp)
                result.rtp = RtpDetail.from_stats(stats)
                result.ok = units > 0
                if not result.ok:
                    result.error = "no_access_units"
    except TimeoutError as e:
        result.error = f"timeout: {e}"
    except OSError as e:
        result.error = f"socket: {type(e).__name__}: {e}"
    except Exception as e:
        result.error = f"{type(e).__name__}: {str(e)[:120]}"

    result.elapsed_ms = int((time.time() - t0) * 1000)
    return result


def _depacketize(collector: DatagramCollector, codec_fmt: str,
                 stats: DepackStats, sdp: dict) -> int:
    """Count access units, draining the generator inside the socket's lifetime."""
    from ..depacketize.codecs import iter_access_units, sprop_max_don_diff
    return sum(1 for _ in iter_access_units(
        collector.packets(stats), codec_fmt, stats,
        sprop_max_don_diff=sprop_max_don_diff(sdp)))


def _drain_stats(collector: DatagramCollector) -> DepackStats:
    """Packet-level counters without a codec — the source runs regardless."""
    stats = DepackStats()
    for _ in collector.packets(stats):
        pass
    return stats


def clip_rtp_stream(url: str, out_path: str, seconds: float = 5.0,
                    sdp: str | dict | None = None,
                    read_timeout: float = DEFAULT_READ_TIMEOUT,
                    reorder_window: int = DEFAULT_REORDER_WINDOW,
                    ssrc: int | None = None,
                    audio: bool = False,
                    auto: bool = False):
    """Capture a short clip from a plain RTP/UDP feed.

    No handshake to run — bind, collect, remux. Requires the ``[capture]`` extra.

    Args:
        auto: Write a container the codec can actually go into when the
            requested one cannot carry it, instead of refusing (§26b). Lossless
            — substituting a container is a remux — and reported on
            ``ClipResult.substituted_from``. Never re-encodes.
        audio: Accepted so every clip entrypoint takes the same arguments, and
            always reported as dropped. Bare RTP is one stream per port with no
            signaling to describe a second, so there is no audio track to go
            and find — a property of the transport, not a gap here.

            **Requesting it does not cost the video.** This used to return
            ``success=False`` and write no file at all, which is precisely the
            failure depackr exists to not reproduce: ffmpeg's ``-c copy`` aborts
            the whole mux over an audio problem and loses the picture with it.
            The ladder already has the right rung for "no audio, and here is
            why", so this takes it.
    """
    from ..codec.audio_out import AudioTrack
    from ..codec.clip import ClipResult, capture_clip

    audio_track = AudioTrack(
        action="dropped",
        detail="rtp has no signaling for a second stream; use rtsp:// or "
               "whep:// for audio",
    ) if audio else None

    try:
        parsed = parse_rtp_url(url)
    except ValueError as e:
        return ClipResult(success=False, error=f"url_parse: {e}")
    try:
        parsed_sdp = _load_sdp(sdp)
    except OSError as e:
        return ClipResult(success=False, error=f"sdp_read: {e}")

    try:
        with open_rtp_endpoint(parsed["host"], parsed["port"],
                               multicast=parsed["multicast"],
                               family=parsed["family"]) as endpoint:
            collector = DatagramCollector(endpoint.sock,
                                          reorder_window=reorder_window,
                                          ssrc=ssrc)
            codec_fmt = _codec_from_sdp(parsed_sdp)
            if not codec_fmt:
                # Nothing has been read yet, so sniffing needs a first look.
                collector.collect(read_timeout, allow_early_stop=True)
                if collector.bytes_read == 0:
                    return ClipResult(success=False, error="no_rtp_data")
                codec_fmt = _sniff_codec(collector)
            if not codec_fmt:
                return ClipResult(success=False, error="unknown_codec")

            result = capture_clip(collector, codec_fmt, out_path,
                                  seconds=seconds, sdp=parsed_sdp,
                                  read_timeout=read_timeout, auto=auto)
            if audio_track is not None and result.success:
                result.audio = audio_track
            return result
    except OSError as e:
        return ClipResult(success=False, error=f"socket: {type(e).__name__}: {e}")
    except Exception as e:
        return ClipResult(success=False, error=f"{type(e).__name__}: {str(e)[:120]}")
