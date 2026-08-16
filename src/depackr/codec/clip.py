# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Short clip capture: RTP → access units → container, without re-encoding.

``snap`` grabs one keyframe and decodes it to a picture. ``clip`` collects a
window of frames and writes them to a container — and the important word is
*writes*, not *transcodes*. The access units coming out of the depacketizer are
already encoded; decoding them only to encode them again would cost time and
throw away quality for nothing. This is a remux: packets go in as they arrived
off the wire.

Two things Phase 0 built are what make it possible at all:

* ``AccessUnit.timestamp`` — the RTP timestamp that becomes a presentation
  timestamp. Without per-frame timing there is nothing to write into a
  container.
* ``AccessUnit.complete`` — units touched by packet loss are dropped rather than
  muxed. A damaged frame does not fail, it decodes to a smear, so writing one
  produces a file that plays and looks broken.

PyAV is imported lazily (the ``[capture]`` extra) so the pure-stdlib core is
unaffected.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..constants import DEFAULT_READ_TIMEOUT
from ..depacketize.access import AccessUnit
from ..depacketize.codecs import codec_supported, sprop_max_don_diff
from ..depacketize.stats import DepackStats
from ._collect_units import collect_access_units, has_usable_keyframe
from ._container import plan_container
from ._deps import require_capture
from .audio_out import align_origin

# RTP timestamps are 32-bit and wrap. At the 90 kHz video default that is once
# every ~13 hours, but a clip can straddle it, and an unhandled wrap turns into
# a ~13-hour backwards jump in the PTS.
_TS_MOD = 1 << 32
_TS_HALF = 1 << 31

# Video clock rate when SDP doesn't say. 90 kHz is the RTP convention.
DEFAULT_CLOCK_RATE = 90000

# Per-collect read window. Short enough to check progress often, long enough
# not to spin on the poll interval.
_COLLECT_SLICE = 1.0

# Encoder pixel formats. add_stream() opens an encoder even though nothing is
# ever encoded through it, and some encoders refuse to open on the default
# format — mjpeg wants the full-range J variant and returns EINVAL otherwise.
#
# Only codecs that actually need one are listed. libvpx opens fine on the
# default for both VP8 and VP9 (checked, not assumed), so adding rows for them
# would be an unverified guess dressed as thoroughness.
_PIX_FMT = {
    "h264": "yuv420p",
    "hevc": "yuv420p",
    "mpeg4": "yuv420p",
    "mjpeg": "yuvj420p",
}


@dataclass
class ClipResult:
    """Result of :func:`capture_clip`."""

    success: bool
    path: str | None = None
    codec: str | None = None
    #: Set when ``auto`` changed the output container (§26b): the path that
    #: was originally asked for, so the substitution is reported rather than
    #: buried. The full path rather than just the extension, because a request
    #: with no extension at all is still a substitution — the file moved — and
    #: an empty-string field would read as "nothing happened" to every caller
    #: that checks it for truthiness.
    substituted_from: str | None = None
    frames: int = 0
    duration_s: float = 0.0
    bytes_written: int = 0
    rtp_bytes: int = 0
    dropped_incomplete: int = 0   # units discarded because loss touched them
    skipped_pre_keyframe: int = 0  # units before the first decodable frame
    error: str | None = None
    stats: Any = None             # DepackStats | None
    #: Audio detail slot — ``None`` when no audio was asked for, otherwise an
    #: :class:`~depackr.codec.audio_out.AudioTrack` saying what happened to it,
    #: including when it was dropped and why.
    audio: Any = None

    def to_dict(self) -> dict:
        d: dict = {
            "success": self.success,
            "codec": self.codec,
            "frames": self.frames,
            "duration_s": round(self.duration_s, 3),
            "rtp_bytes": self.rtp_bytes,
        }
        if self.audio is not None:
            d["audio"] = self.audio.to_dict()
        if self.success:
            d["path"] = self.path
            d["bytes_written"] = self.bytes_written
        if self.substituted_from:
            d["substituted_from"] = self.substituted_from
        if self.dropped_incomplete:
            d["dropped_incomplete"] = self.dropped_incomplete
        if self.skipped_pre_keyframe:
            d["skipped_pre_keyframe"] = self.skipped_pre_keyframe
        if self.error:
            d["error"] = self.error
        return d


def clock_rate_from_sdp(sdp: dict[str, Any] | None) -> int:
    """Media clock rate from ``a=rtpmap``, defaulting to 90 kHz for video."""
    if not sdp:
        return DEFAULT_CLOCK_RATE
    codec = (sdp.get("video") or {}).get("codec") or {}
    rate = codec.get("clock_rate")
    return int(rate) if rate else DEFAULT_CLOCK_RATE


def unwrap_timestamps(units: list[AccessUnit]) -> list[int]:
    """Lift 32-bit RTP timestamps to a monotonic series.

    Without this a clip straddling the wrap gets a PTS that jumps backwards by
    the whole modulus, which muxers reject or silently mangle into a file whose
    timeline runs backwards.
    """
    out: list[int] = []
    cycles = 0
    previous: int | None = None
    last_out = 0
    for unit in units:
        ts = unit.timestamp
        if ts is None:
            # Defensive: AccessUnit.timestamp is typed int and the assembler
            # guarantees it, but a None here must not take down a whole clip
            # over one frame. A missing timestamp cannot advance the
            # media clock, so reuse the last value rather than crash the
            # `None >= int` comparison in _span() or reorder the series.
            out.append(last_out)
            continue
        if previous is not None and ts < previous and previous - ts > _TS_HALF:
            cycles += _TS_MOD
        last_out = cycles + ts
        out.append(last_out)
        previous = ts
    return out


# Out-of-band configuration that a decoder needs before any frame. Discarding
# it makes the clip undecodable even though every frame in it is intact.
_H264_PARAM_SETS = frozenset({7, 8})            # SPS, PPS
_HEVC_PARAM_SETS = frozenset({32, 33, 34})      # VPS, SPS, PPS
_MPEG4_VOP = b"\x00\x00\x01\xb6"


def _config_prefix(discarded: list[AccessUnit], codec: str) -> bytes:
    """Recover decoder configuration from the units the trim is about to drop.

    This is not a nicety. The MPEG-4 depacketizer attaches VOS/VOL/GOV headers
    to the *first* access unit, and that unit is usually a P-VOP — so trimming
    to the first keyframe throws the configuration away and the resulting file
    cannot be decoded at all, despite every frame in it being intact. H.264 and
    H.265 hit the same problem whenever parameter sets arrive in their own
    access unit ahead of the IDR rather than sharing its timestamp.
    """
    if codec == "mpeg4":
        for unit in discarded:
            head = unit.data.split(_MPEG4_VOP, 1)[0]
            if head:
                return head           # VOS/VOL/GOV precede the first VOP
        return b""

    if codec == "h264":
        wanted, type_of = _H264_PARAM_SETS, lambda n: n[0] & 0x1F
    elif codec == "hevc":
        wanted, type_of = _HEVC_PARAM_SETS, lambda n: (n[0] >> 1) & 0x3F
    else:
        return b""

    out = bytearray()
    seen: set[bytes] = set()
    for unit in discarded:
        for nal in unit.data.split(b"\x00\x00\x00\x01"):
            if nal and type_of(nal) in wanted and nal not in seen:
                seen.add(nal)
                out += b"\x00\x00\x00\x01" + nal
    return bytes(out)


def trim_to_first_keyframe(units: list[AccessUnit],
                           codec: str = "") -> tuple[list[AccessUnit], int]:
    """Drop everything before the first complete keyframe, keeping its config.

    A clip that starts mid-GOP has an undecodable head: the opening frames
    reference pictures that were never captured, so a player shows blocky
    garbage until the next keyframe. Starting at one costs a fraction of a
    second and produces a file that plays cleanly from frame zero.

    Configuration carried by the discarded units is preserved and prepended to
    the first kept frame — see :func:`_config_prefix` for why dropping it turns
    a clip of perfectly good frames into a file nothing can open.
    """
    for i, unit in enumerate(units):
        if unit.keyframe and unit.complete:
            kept = units[i:]
            prefix = _config_prefix(units[:i], codec) if i else b""
            if prefix and prefix not in kept[0].data:
                first = kept[0]
                kept = [AccessUnit(timestamp=first.timestamp,
                                   data=prefix + first.data,
                                   keyframe=first.keyframe,
                                   complete=first.complete), *kept[1:]]
            return kept, i
    return [], len(units)


def capture_clip(collector, codec_format: str, out_path: str,
                 seconds: float = 5.0,
                 sdp: dict[str, Any] | None = None,
                 read_timeout: float = DEFAULT_READ_TIMEOUT,
                 audio=None, auto: bool = False) -> ClipResult:
    """Collect a window of frames and remux them into a container.

    Args:
        collector: A packet collector bound to a live source (see
            ``transports/_collect.py``). Pumped until enough media is gathered.
        codec_format: PyAV codec name ("h264", "hevc", "mpeg4", "mjpeg").
        out_path: File to write. The extension picks the container; ``.mp4``
            suits the NAL codecs, ``.mkv`` is the safest for MJPEG and the only
            one VP8 can use. An incompatible pair is refused before the wire is
            read — see ``auto``.
        seconds: Media duration to capture, measured from the RTP timestamps
            rather than the wall clock, so a bursty source still yields the
            requested amount of video.
        sdp: Parsed SDP, used for the clock rate and parameter sets.
        read_timeout: Base keyframe-hunting budget, the same knob ``snap``
            takes. Not the clip length — ``seconds`` is that.
        auto: Substitute a working container instead of refusing an
            incompatible one — VP8 asked for as ``.mp4`` is written as
            ``.mkv``, reported on ``ClipResult.substituted_from``. Lossless by
            construction, because changing the container is a remux. It never
            re-encodes: a codec with no compatible container is still refused.
        audio: Optional :class:`~depackr.codec.audio_out.AudioRequest`. Audio is
            read out of the bytes the *video* collection already gathered — a
            second selection on one buffer, never a second pump — so it cannot
            lengthen, shorten or fail the capture. The worst it can do is not
            appear, which is reported on ``ClipResult.audio`` rather than raised.

    Returns:
        :class:`ClipResult`. ``success`` means a playable file was written.

    Raises:
        RuntimeError: The ``[capture]`` extra is missing or PyAV is below the
            supported floor. An out-of-spec PyAV fails at the very end of this
            function, inside the muxer, with an error about encoder contexts —
            so the check happens here instead, before the wire is read.
    """
    if not codec_supported(codec_format, kind="video"):
        return ClipResult(success=False, codec=codec_format,
                          error="unsupported_codec")

    # Before `require_capture()` and before the wire: both inputs are already
    # known, so an unwritable pairing is answered in milliseconds rather than
    # after a capture window, and reporting it does not require PyAV to be
    # installed to say so.
    plan = plan_container(codec_format, out_path, auto=auto)
    if not plan.ok:
        return ClipResult(success=False, codec=codec_format, error=plan.error)
    requested_path, out_path = out_path, plan.path

    require_capture()

    clock_rate = clock_rate_from_sdp(sdp)
    wanted_ticks = int(seconds * clock_rate)
    # clip wants what snap wants — a keyframe it can start from — plus enough
    # media time. Same collection machinery, one extra clause in the stop
    # condition. Duration alone is not sufficient: a stream whose GOP is longer
    # than the requested clip reaches the duration target mid-GOP with no IDR in
    # the window, and a remux that starts on a P-frame is undecodable.
    def _enough(units: list[AccessUnit]) -> bool:
        return _span(units) >= wanted_ticks and has_usable_keyframe(units)

    # read_timeout is the keyframe-hunting budget, NOT the clip length. Tying it
    # to `seconds` starved short clips: a 2 s clip got a 2 s base window where
    # snap gets 4 s, so a long-GOP or bursty stream whose next keyframe is 8-12 s
    # out — which snap waits for and catches — had clip give up first. The clip
    # is meant to be *at least* as patient as a snapshot at finding frames; the
    # requested duration only extends that, never shrinks it. Floor at snap's
    # default so clip inherits the full smart-wait budget.
    got = collect_access_units(
        collector, codec_format,
        is_satisfied=_enough,
        read_timeout=max(read_timeout, seconds),
        sprop_max_don_diff=sprop_max_don_diff(sdp))

    units, stats = got.units, got.stats

    rtp_bytes = collector.bytes_read
    if not units:
        return ClipResult(success=False, codec=codec_format,
                          rtp_bytes=rtp_bytes, error="no_access_units",
                          stats=stats)

    playable, skipped = trim_to_first_keyframe(units, codec_format)
    if not playable:
        return ClipResult(success=False, codec=codec_format,
                          rtp_bytes=rtp_bytes, skipped_pre_keyframe=skipped,
                          error="no_keyframe_in_window", stats=stats)

    dropped = sum(1 for u in playable if not u.complete)
    playable = [u for u in playable if u.complete]
    if not playable:
        return ClipResult(success=False, codec=codec_format,
                          rtp_bytes=rtp_bytes, dropped_incomplete=dropped,
                          error="all_units_damaged", stats=stats)

    # Trim to the requested duration rather than writing everything collected —
    # the last window usually overshoots.
    stamps = unwrap_timestamps(playable)
    # The earliest *presented* frame, which with B-frames is not the first
    # received — RTP carries presentation timestamps in decode order, so the
    # opening leading pictures of a GOP have lower timestamps than the
    # keyframe that arrived before them. Anchoring on stamps[0] would give
    # those frames negative timestamps.
    origin = min(stamps)
    keep = [(u, t - origin) for u, t in zip(playable, stamps, strict=True)
            if t - origin <= wanted_ticks]
    if not keep:
        keep = [(playable[0], 0)]

    prepared = _prepare_audio(collector, audio, origin, stamps[0], clock_rate,
                              out_path,
                              video_span=max(pts for _, pts in keep))

    try:
        written = _mux(keep, codec_format, out_path, clock_rate, sdp,
                       audio=prepared)
    except Exception as e:
        return ClipResult(success=False, codec=codec_format,
                          rtp_bytes=rtp_bytes, dropped_incomplete=dropped,
                          error=f"mux_failed: {type(e).__name__}: {str(e)[:120]}",
                          stats=stats)

    return ClipResult(
        success=True, path=out_path, codec=codec_format,
        substituted_from=requested_path if plan.substituted else None,
        frames=len(keep),
        duration_s=max(pts for _, pts in keep) / clock_rate,
        bytes_written=written,
        rtp_bytes=rtp_bytes,
        dropped_incomplete=dropped,
        skipped_pre_keyframe=skipped,
        stats=stats,
        audio=prepared.track if prepared is not None else None,
    )


def _prepare_audio(collector, request, video_origin: int, video_start: int,
                   clock_rate: int, out_path: str, video_span: int = 0):
    """Read the audio track out of the already-collected bytes and work it out.

    A *second read*, not a second collection: both tracks arrived on one
    connection into one buffer, so the video's stop condition is the only one
    there is. That is what keeps audio out of ``is_satisfied`` and so out of the
    snap/clip invariant — audio cannot make a clip wait longer, stop earlier or
    fail.
    """
    if request is None:
        return None

    from ..depacketize.codecs import iter_access_units
    from .audio_out import prepare_audio

    stats = DepackStats()
    units = list(iter_access_units(
        collector.packets(stats, request.select), request.fmt.codec, stats))

    origin_ts, sync_source, offset_ms = _audio_origin(
        collector, request, units, video_origin, video_start, clock_rate)

    # The collection window overshoots the requested duration, and the video is
    # already trimmed back to it. Audio has to be trimmed to the same span or
    # the file's sound outlasts its picture.
    max_samples = round(video_span / float(clock_rate or 1) * request.fmt.clock_rate)

    prepared = prepare_audio(units, request.fmt, origin_ts=origin_ts,
                             out_path=out_path, max_samples=max_samples or None)
    prepared.track.sync_source = sync_source
    prepared.track.sync_offset_ms = offset_ms
    return prepared


def _audio_origin(collector, request, units, video_origin: int,
                  video_start: int, clock_rate: int) -> tuple[int, str, float]:
    """The audio tick for video PTS 0, and how confidently it was found.

    RTCP sender reports are exact and preferred. They arrive on their own
    schedule though — every few seconds — so a short clip can legitimately
    finish before one lands on either track, and refusing the audio over that
    would be the strictness this whole path exists to avoid. The fallback
    anchors on each track's first collected unit, which is accurate to jitter
    plus a packet interval because both tracks came off one connection in one
    window.

    Either way the answer is reported rather than implied, on
    ``ClipResult.audio.sync_source``.
    """
    from .audio_out import align_origin_rtcp

    audio_start = units[0].timestamp if units else 0
    approximate = align_origin(
        video_origin=video_origin, video_start=video_start,
        video_rate=clock_rate, audio_start=audio_start,
        audio_rate=request.fmt.clock_rate)

    reports = getattr(collector, "sender_reports", None)
    if reports is not None:
        video_sr = next(iter(reports()), None)
        audio_sr = next(iter(reports(request.select)), None)
        exact = align_origin_rtcp(
            video_origin=video_origin, video_rate=clock_rate,
            video_sr=video_sr, audio_sr=audio_sr,
            audio_rate=request.fmt.clock_rate)
        if exact is not None:
            # Report what the reports actually changed. Without this a field
            # measurement is uncheckable: a real camera has no known-good A/V
            # edge, so an offset seen in the file can only be judged against
            # what the camera's own reports asked for.
            moved = (exact - approximate) / float(request.fmt.clock_rate or 1)
            return exact, "rtcp", moved * 1000.0

    return approximate, "arrival", 0.0


def _span(units: list[AccessUnit]) -> int:
    """Media ticks between the first and last unit collected."""
    if len(units) < 2:
        return 0
    stamps = unwrap_timestamps(units)
    return stamps[-1] - stamps[0]


def _dimensions(units, codec_format, sdp) -> tuple[int, int]:
    """Frame size, from SDP if it says, else decoded from the first keyframe.

    A container needs dimensions up front. Decoding exactly one frame to learn
    them is cheap next to re-encoding the whole clip, and it is the only
    reliable source when SDP omits ``a=framesize``.
    """
    import av

    res = ((sdp or {}).get("video") or {}).get("resolution") or {}
    if res.get("width") and res.get("height"):
        return int(res["width"]), int(res["height"])

    from ..depacketize.codecs import decoder_name
    from .capture import build_extradata_from_sprop

    ctx = av.CodecContext.create(decoder_name(codec_format), "r")
    extradata = build_extradata_from_sprop(sdp, codec_format)
    if extradata:
        ctx.extradata = extradata
    ctx.options = {"err_detect": "ignore_err"}

    # Feed a contiguous elementary stream rather than one access unit at a
    # time. Per-AU parsing looks tidier but hands the decoder a slice with no
    # preceding parameter sets, and HEVC and MPEG-4 reject that outright
    # (avcodec_send_packet -> EINVAL) where H.264 happens to tolerate it.
    # A handful of units is plenty and keeps this cheap.
    head = (extradata or b"") + b"".join(u.data for u, _ in units[:8])
    for packet in ctx.parse(head):
        try:
            for frame in ctx.decode(packet):
                return frame.width, frame.height
        except av.error.InvalidDataError:
            continue
    for packet in ctx.parse(b""):
        try:
            for frame in ctx.decode(packet):
                return frame.width, frame.height
        except av.error.InvalidDataError:
            continue
    raise RuntimeError("could not determine frame dimensions")


def _mux(keep, codec_format: str, out_path: str, clock_rate: int,
         sdp: dict[str, Any] | None, audio=None) -> int:
    """Write access units into a container as-is. No decode, no re-encode.

    Returns the bytes written, or 0 if the muxer produced no file (some
    vendor streams carry access units the container refuses to write; that is
    a clean "nothing muxed", not a crash). Raises only on a genuine mux error.

    ``audio`` is an already-prepared :class:`~depackr.codec.audio_out.PreparedAudio`
    or ``None``. **The video branch below does not know about it.** Everything
    audio needs — the plan, the decode, the anchoring — happened before this
    function was called, and writing it is a separate pass over a separate
    stream, so none of the video path's PTS/DTS reconstruction, reorder-lag
    arithmetic or extradata recovery is touched by its presence. If the audio
    cannot be written the track is marked dropped and the video is written
    regardless; the file is never sacrificed to it.
    """
    import os

    import av

    width, height = _dimensions(keep, codec_format, sdp)
    time_base = Fraction(1, clock_rate)

    # A stream-copy mux needs the codec's parameter sets as out-of-band
    # extradata (hvcC / avcC) — without it the container rejects the first
    # packet or writes an empty file. Decoding is tolerant where stream-copy
    # muxing is strict, which is why a stream that snapshots cleanly can still
    # fail to remux. Prefer SDP sprop; fall back to the parameter-set NALs
    # already present in the access units when SDP carried none.
    extradata = _muxer_extradata(keep, codec_format, sdp)

    container = av.open(out_path, "w")
    template = None
    try:
        stream, template = _video_stream(container, codec_format, keep,
                                         extradata, width, height, clock_rate)
        stream.time_base = time_base

        # Declared here, before a single packet is muxed, because libavformat
        # writes the container header on the first mux() and a stream added
        # after that segfaults rather than raising. It also means a container
        # that refuses the audio codec costs the video nothing.
        audio_stream = None
        if audio is not None and audio.writable:
            from .audio_out import add_audio_stream
            audio_stream = add_audio_stream(container, audio)

        # DTS must rise monotonically in decode order; PTS is the
        # presentation time and with B-frames it does not. RTP carries
        # presentation timestamps and delivers them in decode order, so a
        # B-frame stream arrives with the keyframe first and its leading
        # pictures — which display *before* it — following behind. Setting
        # DTS = PTS there produces a decreasing DTS and libavformat rejects
        # the packet outright (EINVAL), taking the whole clip with it.
        # Handing out the sorted timestamps in decode order reconstructs a
        # valid decode timeline: monotonic, and never ahead of its own PTS.
        decode_order = sorted(pts for _, pts in keep)

        # libavformat requires *strictly* increasing DTS, but some cameras emit
        # two access units at the same RTP timestamp (an IDR split across units,
        # or parameter sets sharing the frame's timestamp). Equal timestamps
        # would produce equal DTS and libavformat rejects the packet (EINVAL 22),
        # taking the whole clip. Nudge each DTS to at least one tick past the
        # previous so the decode timeline stays strictly monotonic; the shift is
        # sub-frame and does not affect PTS or playback.
        for i in range(1, len(decode_order)):
            if decode_order[i] <= decode_order[i - 1]:
                decode_order[i] = decode_order[i - 1] + 1

        # A container also requires dts <= pts on every packet, and the two
        # constraints fight: the frame presented first may arrive third, so its
        # decode slot is already past its own presentation time. Delaying
        # presentation by the largest such overshoot — the stream's reorder lag
        # — satisfies both at once, and shifting every PTS by the same amount
        # leaves the relative timing, and so the playback, untouched.
        lag = max(0, max(d - p for (_, p), d in zip(keep, decode_order, strict=True)))

        for (unit, pts), dts in zip(keep, decode_order, strict=True):
            packet = av.Packet(unit.data)
            packet.stream = stream
            packet.time_base = time_base
            packet.pts = pts + lag
            packet.dts = dts
            if unit.keyframe:
                packet.is_keyframe = True
            container.mux(packet)

        if audio_stream is not None:
            from .audio_out import write_audio
            write_audio(container, audio_stream, audio)
    finally:
        container.close()
        if template is not None:
            template.close()
    # The muxer does not always create the file (zero packets accepted). Stat
    # defensively — a missing file means "nothing was written", reported as 0,
    # not a FileNotFoundError that masquerades as a different failure.
    return os.path.getsize(out_path) if os.path.exists(out_path) else 0


#: Raw demuxer name per codec, for the template route below.
#:
#: **VP8, VP9 and AV1 are deliberately absent**, for two different reasons.
#:
#: VP8/VP9: libav has no raw elementary demuxer for either — IVF is a
#: container with its own file and per-frame headers, not the bare frames the
#: depacketizer produces — so there is nothing to build a template from. The
#: ``add_stream`` route is safe for them because neither carries out-of-band
#: configuration: no extradata exists for the encoder to overwrite.
#:
#: AV1 does **not** get off that lightly — it has an ``av1C``, and the
#: encoder-backed stream builds one from the dimensions declared below. That
#: is correct only because those dimensions come from :func:`_dimensions`,
#: which decodes a frame. Hand the muxer nothing and it writes an ``av1C``
#: claiming libsvtav1's 640x480 default over a bitstream of whatever size
#: arrived — a file that decodes cleanly with a lying container header, which
#: is the phase-4 extradata defect reproducing. (The template route is not an
#: option regardless: it raises ``UnknownCodecError: libdav1d``, the decoder
#: implementation name rather than the codec's.)
#:
#: All three are proven by read-back in ``test_muxer_extradata.py``, not
#: assumed — including a fixture that drives AV1's failure deliberately.
_ELEMENTARY_FORMAT = {"h264": "h264", "hevc": "hevc", "mpeg4": "m4v",
                      "mjpeg": "mjpeg"}


def _video_stream(container, codec_format: str, keep, extradata, width: int,
                  height: int, clock_rate: int):
    """Add the video stream, carrying the stream's own parameter sets.

    **``add_stream`` cannot be used to stream-copy H.264 or H.265.** It builds
    an *encoder* context, and an encoder overwrites ``extradata`` with its own
    when the container header is written — silently, after accepting the
    assignment without complaint. Every clip depackr wrote therefore carried
    libx264's default High-profile ``avcC`` (``0164000d…``) rather than the
    parameter sets belonging to the stream.

    That went unnoticed for two phases because most sources repeat their
    parameter sets in-band every GOP, so a decoder re-initializes from those and
    the wrong ``avcC`` never bites. A source that signals them only in SDP — no
    in-band SPS at all, which is legal and common on low-complexity encoders —
    has nothing to recover from, and decodes to hundreds of errors while
    reporting ``success=True``.

    The route that works is to let the elementary-stream demuxer parse a short
    Annex-B head and copy the stream parameters it derives. The demuxer reads
    the real SPS, so profile, level and dimensions are all correct by
    construction rather than by assignment.

    Returns ``(stream, template_container_or_None)``. The caller must close the
    template container after muxing. Falls back to the old ``add_stream`` path
    when the head cannot be parsed, so an exotic stream degrades to the previous
    behavior rather than failing outright.
    """
    import io

    import av

    elementary = _ELEMENTARY_FORMAT.get(codec_format)
    head = (extradata or b"") + b"".join(unit.data for unit, _ in keep[:8])
    if elementary and head:
        try:
            template = av.open(io.BytesIO(head), "r", format=elementary)
            source = template.streams.video[0]
            if source.codec_context.extradata:
                return container.add_stream_from_template(source), template
            template.close()
        except Exception:
            pass

    # Fallback: an encoder-backed stream. Its extradata is not ours, so this is
    # only correct for sources that repeat parameter sets in-band.
    stream = container.add_stream(codec_format, rate=_guess_rate(keep, clock_rate))
    stream.width, stream.height = width, height
    pix_fmt = _PIX_FMT.get(codec_format)
    if pix_fmt:
        stream.pix_fmt = pix_fmt
    if extradata:
        stream.codec_context.extradata = extradata
    return stream, None


def _muxer_extradata(keep, codec_format: str,
                     sdp: dict[str, Any] | None) -> bytes | None:
    """Annex-B parameter-set extradata for the muxer stream.

    **In-band wins over SDP when it is complete**, and that ordering is the
    whole point of this function. Both sources describe the codec, but only one
    of them is guaranteed to describe *these slices*: the parameter sets
    traveling with the stream are what the encoder is currently using, while
    ``sprop-parameter-sets`` is signaling captured at session setup, which can
    be stale, second-hand or simply wrong.

    Observed being simply wrong: MediaMTX relaying an ordinary H.264 publisher
    advertised a Baseline SPS (``6742c00d…``) in SDP while the in-band sets were
    High (``6764000d…``). Preferring SDP initialized the container with a
    profile the slices were never coded against — the mux succeeded, the file
    was written, ``success=True``, and only a decoder much further downstream
    complained, several hundred times.

    SDP stays the fallback rather than being dropped, because plenty of streams
    never repeat their parameter sets in-band; that is exactly why the attribute
    exists. It is also the fallback for an *incomplete* in-band set — an SPS
    with no PPS is not usable extradata, and shipping it would trade a
    wrong-but-complete answer for one the container rejects outright.
    """
    from .capture import build_extradata_from_sprop

    in_band, complete = _scrape_parameter_sets(keep, codec_format)
    if complete:
        return in_band
    return build_extradata_from_sprop(sdp, codec_format) or in_band


#: Parameter-set NAL types that together make a usable extradata block, per
#: codec, and how to read a type off a NAL.
_PARAMETER_SETS = {
    "h264": (frozenset({7, 8}), lambda b: b[0] & 0x1F),            # SPS, PPS
    "hevc": (frozenset({32, 33, 34}), lambda b: (b[0] >> 1) & 0x3F),  # VPS/SPS/PPS
}


def _scrape_parameter_sets(keep, codec_format: str) -> tuple[bytes | None, bool]:
    """Parameter sets carried in the access units, and whether they are a full set.

    Returns ``(annex_b, complete)``. ``complete`` is what licenses preferring
    these over SDP: a partial set is worse than the SDP copy, not better.
    """
    spec = _PARAMETER_SETS.get(codec_format)
    if spec is None:
        return None, False
    wanted, nal_type = spec

    seen: dict[int, bytes] = {}
    for unit, _ in keep:
        for nal in unit.data.split(b"\x00\x00\x00\x01"):
            if not nal:
                continue
            kind = nal_type(nal)
            if kind in wanted and kind not in seen:
                seen[kind] = nal
        if wanted <= seen.keys():
            break
    if not seen:
        return None, False
    out = bytearray()
    for kind in sorted(seen):
        out += b"\x00\x00\x00\x01" + seen[kind]
    return bytes(out), wanted <= seen.keys()


def _guess_rate(keep, clock_rate: int) -> int:
    """Nominal frame rate for the container header.

    Derived from the median inter-frame gap rather than a fixed guess, so a
    15 fps camera doesn't get a file claiming 25.
    """
    if len(keep) < 2:
        return 25
    gaps = sorted(b[1] - a[1] for a, b in itertools.pairwise(keep))
    median = gaps[len(gaps) // 2]
    if median <= 0:
        return 25
    return max(1, min(240, round(clock_rate / median)))
