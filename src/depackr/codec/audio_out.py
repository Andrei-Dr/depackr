# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Turning depacketized audio into something a container will accept.

**normalize and always write.** Camera audio is overwhelmingly G.711 (A-law /
µ-law), with AAC and G.726 comparatively rare — and PyAV will not put G.711
into an ``.mp4`` or an ``.mkv`` at all. ffmpeg's answer to that pairing is to
abort the mux, which loses the *video* as well over an audio problem. depackr
decodes whatever arrived and writes AAC, which fits all three containers, and
only gives up on the audio when it genuinely cannot be decoded — never on the
file.

That makes the output codec a fixed target rather than something negotiated per
container, and the container-compatibility matrix stops mattering. The one
exception is a source that is already container-native (AAC, Opus): re-encoding
those to AAC would be generation loss for nothing, so they are copied.

**The hole is the interesting part of the decode.** ``depacketize/audio.py``
goes to some trouble to leave a lost packet's duration in the timeline, because
a shortened audio track drifts from the video from the hole onwards and nothing
reports it. Closing the gap up here would undo all of that, so decoding works in
*runs* — contiguous stretches of packets — and reassembles them at their true
offsets with silence in between. Silence is also the right answer musically: a
lost packet was, from the listener's side, nothing.

Requires the ``[capture]`` extra. PyAV is imported inside the functions that
need it, like the rest of ``codec/``.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

from ..depacketize.access import AccessUnit
from ..depacketize.codecs import AudioFormat
from ..depacketize.packet import rtp_delta

#: What depackr normalizes to. AAC because it is the only audio codec PyAV will
#: mux into mp4, mkv *and* mov, and because every player reads it.
NORMALIZED_CODEC = "aac"

#: Ceiling on leading silence, in samples — an hour at 48 kHz. Nothing legible
#: can need more, and the number exists only so a bad origin cannot turn into an
#: allocation. See the wrap note in :func:`decode_to_pcm`.
_MAX_LEADING_SILENCE_SAMPLES = 48000 * 3600

#: Sources left alone. Both are container-native everywhere depackr writes, so
#: transcoding them would cost quality and CPU to reach a codec they already
#: interoperate as well as. Deliberately a policy list and not "whatever this
#: container happens to accept" — that rule would copy G.711 into a ``.mov``
#: and transcode it everywhere else, so one camera would produce two different
#: audio codecs depending on the file extension.
_ALREADY_UNIVERSAL = frozenset({"aac", "opus"})

#: Deliberately **not** in the set above. An RFC 6416 payload is an
#: AudioMuxElement, not a bare access unit — MP4 wants the latter, so copying
#: LATM through would write a track whose every packet is wrapped in framing the
#: decoder is not expecting. It has no decode route here either, so it takes the
#: ladder's third rung and says so, which is the honest outcome rather than a
#: silently unplayable track.
_LATM = "aac_latm"

#: PyAV's raw demuxer for each source codec, and whether it takes a code size.
#: This is the route around a PyAV gap rather than a preference: the G.726
#: decoder reads ``bits_per_coded_sample`` off the codec context, PyAV exposes
#: that attribute on the *video* context only, and the decoder has no AVOption
#: for it — so ``avcodec_open2`` fails with EINVAL and there is no way to
#: configure it directly. The raw demuxers do take ``code_size``.
_RAW_DEMUXER = {
    "pcm_mulaw": ("mulaw", False),
    "pcm_alaw": ("alaw", False),
    "adpcm_g726": ("g726", True),
    "adpcm_g726le": ("g726le", True),
}


@dataclass(frozen=True, slots=True)
class AudioRequest:
    """Ask a clip to carry audio, and say which track.

    Attributes:
        fmt: The resolved source format — codec, rate, channels, code size.
        select: Handed to ``collector.packets()`` to pick the track out of the
            bytes already collected. An interleaved channel for RTSP, a payload
            type for WHEP. Audio is a second *read* of one buffer, never a
            second collection, which is what keeps it out of ``is_satisfied``
            and so out of the snap/clip invariant.
    """

    fmt: AudioFormat
    select: object = None


@dataclass(slots=True)
class AudioTrack:
    """What happened to the audio, reported beside the clip.

    The diagnosis belongs in the result object, the same way
    ``whep.tracks_seen`` does — "why does my clip have AAC when the camera sent
    A-law" has to be answerable from what was returned rather than by
    reproducing the run.

    Attributes:
        codec: The SDP encoding name as the server sent it, e.g. ``"PCMA"``.
        output_codec: What actually went into the container. Differs from
            ``codec`` whenever ``action`` is ``"transcode"``.
        payload_type: The RTP payload type it arrived on.
        clock_rate: Source sample rate.
        channels: Source channel count.
        frames: Access units used.
        duration_s: Audio written, in seconds.
        action: ``"copy"``, ``"transcode"`` or ``"dropped"``.
        detail: Why, whenever that is not simply "it fitted".
        sync_source: How the audio was aligned to the video — ``"arrival"``
            while RTCP SR is not yet read, ``"rtcp"`` once it is.
    """

    codec: str | None = None
    output_codec: str | None = None
    payload_type: int | None = None
    clock_rate: int = 0
    channels: int = 0
    frames: int = 0
    duration_s: float = 0.0
    action: str = "dropped"
    detail: str | None = None
    sync_source: str = "arrival"
    #: How far the sender reports moved the audio, in milliseconds, relative to
    #: where arrival-order anchoring would have put it. ``0.0`` when the
    #: fallback was used, and also when the reports happened to agree with it.
    #:
    #: This is the number that makes a field measurement self-checking. A clip
    #: from a real camera has no known-good A/V edge to measure against, so an
    #: observed offset in the written file cannot be called right or wrong on
    #: its own — but it *can* be compared with what the camera's own sender
    #: reports asked for. When the two match, depackr is faithfully applying the
    #: alignment the camera published, and whether that alignment is honest
    #: stops being depackr's question.
    sync_offset_ms: float = 0.0

    def to_dict(self) -> dict:
        d = {
            "codec": self.codec,
            "output_codec": self.output_codec,
            "action": self.action,
            "frames": self.frames,
            "duration_s": round(self.duration_s, 3),
            "sync_source": self.sync_source,
            "sync_offset_ms": round(self.sync_offset_ms, 3),
        }
        if self.detail:
            d["detail"] = self.detail
        return d


def align_origin(*, video_origin: int, video_start: int, video_rate: int,
                 audio_start: int, audio_rate: int) -> int:
    """The audio timestamp that corresponds to video PTS 0.

    Two RTP tracks have independent, randomly based timestamp spaces on
    different clock rates, and nothing in the RTP headers relates them. RTCP SR
    is the only thing on the wire that does, and it arrives on its own schedule
    — every few seconds — so a short clip can legitimately finish before one
    lands. Refusing the audio over a missing SR would reproduce, in our own
    code, exactly the ffmpeg strictness this phase exists to avoid.

    The fallback used until SR is read: both tracks are collected from **one**
    connection over one window, so each track's first collected unit arrived at
    roughly the same instant. Measure the origin as an interval into the video
    track — well defined in the video's own clock, and correct even when
    ``trim_to_first_keyframe`` discarded seconds — then convert that interval to
    the audio clock.

    Accurate to network jitter plus one packet interval, so tens of
    milliseconds, and reported as ``sync_source="arrival"`` rather than passed
    off as exact.
    """
    elapsed = rtp_delta(video_origin, video_start) / float(video_rate or 1)
    return audio_start + round(elapsed * audio_rate)


def align_origin_rtcp(*, video_origin: int, video_rate: int,
                      video_sr, audio_sr, audio_rate: int) -> int | None:
    """The audio timestamp for video PTS 0, computed from two sender reports.

    The exact answer, and the reason ``docs/transports.md`` §9 named audio as
    the trigger for reading RTCP at all. Each report pairs its own stream's RTP
    timestamp with an NTP wallclock, so both media clocks can be placed on one
    timeline and the offset between them becomes arithmetic instead of an
    assumption:

    1. Convert the video origin to a wallclock instant, via the video report.
    2. Convert that instant back into audio ticks, via the audio report.

    The two reports are **not** simultaneous — each stream sends on its own
    schedule — so the NTP difference between them is load-bearing. Pairing the
    RTP timestamps directly and ignoring it makes RTCP sync no better than the
    arrival fallback while looking authoritative.

    Returns:
        The audio-clock origin, or ``None`` when either report is missing. A
        report arrives every few seconds, so a short clip can finish before one
        lands; the caller then falls back to :func:`align_origin` rather than
        refusing the audio, which would be the strictness this path exists to
        avoid.
    """
    if video_sr is None or audio_sr is None:
        return None
    into_video = rtp_delta(video_origin, video_sr.rtp_timestamp) / float(
        video_rate or 1)
    wallclock = video_sr.ntp_seconds + into_video
    return audio_sr.rtp_timestamp + round(
        (wallclock - audio_sr.ntp_seconds) * audio_rate)


@dataclass(frozen=True, slots=True)
class AudioPlan:
    """What will happen to the audio track, decided before anything is written.

    Attributes:
        action: ``"copy"``, ``"transcode"`` or ``"dropped"``.
        codec: PyAV codec name the output stream will carry, or ``None`` when
            dropped.
        detail: Why, in a form fit to put in front of a caller. Always set for
            anything but a plain copy, because a silent transcode is a quality
            change nobody asked about.
    """

    action: str
    codec: str | None
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class Run:
    """A contiguous stretch of audio, and where it belongs on the timeline.

    Attributes:
        start_ts: RTP timestamp of the first packet in the run.
        data: The packets' payloads concatenated. Safe to concatenate precisely
            *because* the run is contiguous — that is what a run is.
        samples: How many samples ``data`` decodes to.
    """

    start_ts: int
    data: bytes
    samples: int


def plan_audio(fmt: AudioFormat, out_path: str) -> AudioPlan:
    """Decide how to get this track into the container at ``out_path``.

    Args:
        fmt: The source track's resolved format.
        out_path: Output filename; only its extension is consulted, and only
            for the reported reason.

    Returns:
        An :class:`AudioPlan`. Never raises and never refuses outright — the
        worst outcome available here is ``"transcode"``, and ``"dropped"`` is
        decided later, by a decode that failed rather than by policy.
    """
    if fmt.codec in _ALREADY_UNIVERSAL:
        return AudioPlan(action="copy", codec=fmt.codec)
    suffix = out_path.rsplit(".", 1)[-1] if "." in out_path else out_path
    return AudioPlan(
        action="transcode",
        codec=NORMALIZED_CODEC,
        detail=(f"{fmt.codec} -> {NORMALIZED_CODEC}: {suffix} cannot carry "
                f"{fmt.codec}"),
    )


def samples_in(payload_len: int, fmt: AudioFormat) -> int | None:
    """How many samples a payload of this length holds, or ``None`` if unknown.

    Known for the fixed-bitrate codecs and unknowable for the rest: an Opus
    packet's duration is in its TOC byte, not its length. ``None`` propagates as
    "cannot detect gaps", which is harmless because the codecs it applies to are
    copied rather than decoded.
    """
    channels = max(1, fmt.channels)
    if fmt.codec in ("pcm_mulaw", "pcm_alaw"):
        return payload_len // channels
    if fmt.codec in ("adpcm_g726", "adpcm_g726le"):
        if not 2 <= fmt.code_size <= 5:
            return None
        return (payload_len * 8) // (fmt.code_size * channels)
    return None


def contiguous_runs(units: list[AccessUnit], fmt: AudioFormat) -> list[Run]:
    """Group units into stretches with no missing packets between them.

    A run break is a timestamp that is not where the previous packet's samples
    ended. That is the only reliable signal: the depacketizer deliberately does
    *not* mark a unit beside a hole as incomplete — nothing about it is damaged
    — so ``complete`` says nothing about gaps and the arithmetic has to.

    Codecs whose sample count cannot be derived from the payload length yield a
    single run covering everything. They are never decoded (see
    :data:`_ALREADY_UNIVERSAL`), so no gap goes unhandled as a result.
    """
    runs: list[Run] = []
    buf = bytearray()
    start_ts = 0
    run_samples = 0
    expected: int | None = None

    for unit in units:
        n = samples_in(len(unit.data), fmt)
        if buf and (expected is None or unit.timestamp != expected):
            runs.append(Run(start_ts, bytes(buf), run_samples))
            buf, run_samples = bytearray(), 0
        if not buf:
            start_ts = unit.timestamp
        buf.extend(unit.data)
        run_samples += n or 0
        expected = unit.timestamp + n if n is not None else None

    if buf:
        runs.append(Run(start_ts, bytes(buf), run_samples))
    return runs


def _decode_run(run: Run, fmt: AudioFormat) -> bytes:
    """Decode one run to interleaved signed 16-bit PCM.

    Each run is opened as its own tiny container. That is not just convenient:
    G.726 is an adaptive predictor with state, and a run boundary is exactly
    where that state must *not* carry over, because the samples that would have
    updated it were lost.
    """
    import av

    demuxer = _RAW_DEMUXER.get(fmt.codec)
    if demuxer is None:
        return b""
    name, wants_code_size = demuxer
    options = {"sample_rate": str(fmt.clock_rate)}
    if wants_code_size:
        options["code_size"] = str(fmt.code_size)

    out = bytearray()
    try:
        container = av.open(io.BytesIO(run.data), "r", format=name,
                            options=options)
    except Exception:
        return b""
    try:
        resampler = av.AudioResampler(format="s16",
                                      layout="mono" if fmt.channels < 2 else "stereo",
                                      rate=fmt.clock_rate)
        for frame in container.decode(container.streams.audio[0]):
            for resampled in resampler.resample(frame):
                out += bytes(resampled.planes[0])[:resampled.samples
                                                  * 2 * max(1, fmt.channels)]
        for resampled in resampler.resample(None):
            out += bytes(resampled.planes[0])[:resampled.samples
                                              * 2 * max(1, fmt.channels)]
    except Exception:
        return b""
    finally:
        container.close()
    return bytes(out)


def decode_to_pcm(units: list[AccessUnit], fmt: AudioFormat,
                  origin_ts: int) -> tuple[bytes, int]:
    """Decode an audio track to one continuous PCM buffer anchored at ``origin_ts``.

    Continuous is the operative word. Runs are placed at their true offsets and
    the space between them is silence, so a lost packet costs its own duration
    and nothing after it moves.

    Args:
        units: Audio access units, in order.
        fmt: The source track's resolved format.
        origin_ts: The audio-clock timestamp that becomes PTS 0 — derived from
            the *video* origin, not from the audio's own first packet. Audio
            before it is trimmed; audio starting after it is preceded by
            silence. Anchoring each track at its own first unit instead would
            slide the whole audio track forward by however much
            ``trim_to_first_keyframe`` discarded, which is a large, silent and
            entirely plausible-looking desync.

    Returns:
        ``(interleaved s16 bytes, sample count)``. ``(b"", 0)`` if nothing could
        be decoded — a reason for the caller to drop the track, never to fail
        the clip.
    """
    frame_bytes = 2 * max(1, fmt.channels)
    timeline = bytearray()

    for run in contiguous_runs(units, fmt):
        pcm = _decode_run(run, fmt)
        if not pcm:
            continue
        # Wrap-aware, because the 32-bit RTP timestamp can wrap between the
        # origin and a run, and this value scales an allocation: a plain
        # subtraction across the wrap asks for four billion samples of silence
        # and ends the process on memory rather than writing a wrong file.
        offset = rtp_delta(run.start_ts, origin_ts)
        if offset > _MAX_LEADING_SILENCE_SAMPLES:
            # Further from the origin than any clip could reach. Wrap handling
            # makes this unreachable arithmetic; it stays because the cost of
            # being wrong here is an allocation, not a glitch.
            continue
        if offset < 0:
            # Starts before the video does. Drop the overhang rather than the
            # run: the tail of it is still inside the clip.
            drop = min(len(pcm), -offset * frame_bytes)
            pcm, offset = pcm[drop:], 0
            if not pcm:
                continue
        start = offset * frame_bytes
        if start > len(timeline):
            timeline.extend(b"\x00" * (start - len(timeline)))
        timeline[start:start + len(pcm)] = pcm

    return bytes(timeline), len(timeline) // frame_bytes


def opus_extradata(fmt: AudioFormat) -> bytes:
    """Synthesize the OpusHead an Opus stream needs to be muxed.

    RTP carries no out-of-band configuration for Opus (RFC 7587) — the receiver
    is expected to build it from the SDP — but libavformat will not write Opus
    into an ``.mp4`` without it, because the ``dOps`` box is derived from it.
    Muxing without it fails at ``av.open`` with an unhelpful "invalid data".

    Nineteen bytes, per the Ogg Opus specification (RFC 7845 §5.1): the magic,
    version 1, the channel count, a pre-skip, the original sample rate, output
    gain and mapping family 0. Pre-skip is left at the 312-sample default the
    reference encoder uses; it is a decoder priming hint, not a timeline offset
    we are in a position to know.
    """
    import struct

    channels = max(1, min(2, fmt.channels))
    return (b"OpusHead" + bytes([1, channels])
            + struct.pack("<HIHB", 312, fmt.clock_rate or 48000, 0, 0))


@dataclass(slots=True)
class PreparedAudio:
    """An audio track worked out in full, before the container is opened.

    Everything that can fail — planning, decoding, building extradata — happens
    here, so by the time a stream is added to the container the only thing left
    is writing. That ordering is the degrade rung's guarantee: a failure cannot
    strand a half-written file, because nothing has been written yet.
    """

    track: AudioTrack
    codec: str | None = None
    rate: int = 0
    channels: int = 1
    extradata: bytes | None = None
    #: Transcode path: one continuous PCM buffer, already anchored.
    pcm: bytes = b""
    #: Copy path: ``(payload, pts)`` in the source clock, already anchored.
    packets: tuple = ()

    @property
    def writable(self) -> bool:
        return self.track.action != "dropped"


def _dropped(fmt: AudioFormat, reason: str) -> PreparedAudio:
    return PreparedAudio(track=AudioTrack(
        codec=fmt.name, payload_type=fmt.payload_type,
        clock_rate=fmt.clock_rate, channels=fmt.channels,
        action="dropped", detail=reason))


def _copy_extradata(fmt: AudioFormat) -> bytes | None:
    """Out-of-band configuration for a stream-copied track, or ``None``.

    ``None`` means the copy cannot go ahead — distinct from ``b""``, which means
    none is needed. Only AAC reaches the second case as a failure, and it is a
    real one: without an AudioSpecificConfig the container has nothing to
    describe the stream with and rejects every packet.

    Opus is synthesized rather than signaled; see :func:`opus_extradata`.
    """
    if fmt.codec == "opus":
        return opus_extradata(fmt)
    if fmt.codec == "aac":
        return fmt.config or None
    return b""


def prepare_audio(units: list[AccessUnit], fmt: AudioFormat, *,
                  origin_ts: int, out_path: str,
                  max_samples: int | None = None) -> PreparedAudio:
    """Plan and decode the audio track. Never raises; may decide to drop it.

    Dropping is a real outcome with a stated reason, not an error: the clip must
    be written either way. ffmpeg's ``-c copy`` on a pairing it cannot mux
    aborts and produces no file at all, losing the video to an audio problem,
    and not doing that is the point of this whole path.

    Args:
        units: Audio access units, in order.
        fmt: The source track's resolved format.
        origin_ts: Audio-clock timestamp that becomes PTS 0.
        out_path: Output filename, for the plan's stated reason.
        max_samples: Trim to this many samples. The video is trimmed to the
            requested duration and the audio has to be trimmed to match — the
            collection window overshoots, and an audio track that outruns the
            video by a fifth of a second is a file whose picture stops before
            its sound does.
    """
    if not units:
        return _dropped(fmt, "no audio access units arrived on the track")

    plan = plan_audio(fmt, out_path)
    track = AudioTrack(codec=fmt.name, output_codec=plan.codec,
                       payload_type=fmt.payload_type,
                       clock_rate=fmt.clock_rate, channels=fmt.channels,
                       frames=len(units), action=plan.action,
                       detail=plan.detail)

    if plan.action == "copy":
        extradata = _copy_extradata(fmt)
        if extradata is None:
            return _dropped(
                fmt, f"{fmt.name} carries no config= in its fmtp, so the "
                     f"container has nothing to initialize the decoder with")
        kept = [(u.data, u.timestamp - origin_ts) for u in units
                if u.timestamp >= origin_ts
                and (max_samples is None or u.timestamp - origin_ts <= max_samples)]
        if not kept:
            return _dropped(fmt, "every audio unit predates the video origin")
        track.frames = len(kept)
        track.duration_s = (kept[-1][1] - kept[0][1]) / float(fmt.clock_rate or 1)
        return PreparedAudio(
            track=track, codec=plan.codec, rate=fmt.clock_rate,
            channels=fmt.channels, packets=tuple(kept),
            extradata=extradata or None)

    pcm, samples = decode_to_pcm(units, fmt, origin_ts)
    if max_samples is not None and samples > max_samples:
        pcm = pcm[:max_samples * 2 * max(1, fmt.channels)]
        samples = max_samples
    if not samples:
        return _dropped(
            fmt, f"{fmt.codec} could not be decoded, so it could not be "
                 f"normalized to {NORMALIZED_CODEC}")
    track.duration_s = samples / float(fmt.clock_rate or 1)
    return PreparedAudio(track=track, codec=plan.codec, rate=fmt.clock_rate,
                         channels=fmt.channels, pcm=pcm)


def add_audio_stream(container, prepared: PreparedAudio):
    """Declare the audio stream. **Must run before any packet is muxed.**

    Not a style preference. libavformat writes the container header on the
    first ``mux()`` call, and adding a stream afterwards is undefined — in
    practice it segfaults the interpreter rather than raising, so there is no
    error to catch and degrade on. Every stream is declared up front, then
    packets flow.

    ``add_stream`` rather than ``add_mux_stream``: the latter is the natural fit
    for pre-encoded packets and cannot be used, because the stream it returns
    has no codec context and so nowhere to put extradata. Opus into an ``.mp4``
    needs that extradata and fails at open without it.

    Returns the stream, or ``None`` having marked the track dropped. Because
    this runs before the header, a refusal here costs nothing — the video is
    written exactly as it would have been.
    """
    from fractions import Fraction

    try:
        stream = container.add_stream(prepared.codec, rate=prepared.rate)
        stream.layout = "stereo" if prepared.channels >= 2 else "mono"
        stream.time_base = Fraction(1, prepared.rate or 48000)
        if prepared.extradata:
            stream.codec_context.extradata = prepared.extradata
        return stream
    except Exception as e:
        prepared.track.action = "dropped"
        prepared.track.detail = (f"container refused {prepared.codec}: "
                                 f"{type(e).__name__}: {str(e)[:80]}")
        return None


def write_audio(container, stream, prepared: PreparedAudio) -> None:
    """Write the prepared audio into a stream :func:`add_audio_stream` made."""
    from fractions import Fraction

    import av

    time_base = Fraction(1, prepared.rate or 48000)
    try:
        if prepared.packets:
            for data, pts in prepared.packets:
                packet = av.Packet(data)
                packet.stream = stream
                packet.time_base = time_base
                packet.pts = packet.dts = pts
                container.mux(packet)
        else:
            _encode_pcm(container, stream, prepared,
                        "stereo" if prepared.channels >= 2 else "mono")
    except Exception as e:
        # Some audio may already be in the file. Say so rather than claim a
        # clean transcode — but the clip itself still stands.
        prepared.track.action = "dropped"
        prepared.track.detail = (f"writing {prepared.codec} failed part-way: "
                                 f"{type(e).__name__}: {str(e)[:80]}")


def _encode_pcm(container, stream, prepared: PreparedAudio, layout: str) -> None:
    """Encode the anchored PCM buffer into the container's audio stream.

    A resampler because the AAC encoder wants planar float and the decoders
    hand back interleaved s16; a FIFO because AAC has a fixed frame size and the
    buffer will not divide evenly into it.
    """
    from fractions import Fraction

    import av

    context = stream.codec_context
    resampler = av.AudioResampler(format=context.format.name,
                                  layout=context.layout,
                                  rate=context.sample_rate)
    fifo = av.audio.fifo.AudioFifo()

    # Fed in fixed chunks rather than as one frame the length of the clip.
    # `AudioPlane.update()` requires *exactly* `buffer_size` bytes — the
    # allocation is padded for SIMD alignment, so it is not simply
    # samples x channels x 2 — and handing it anything else segfaults the
    # interpreter instead of raising. Hence the explicit pad below.
    frame_bytes = 2 * max(1, prepared.channels)
    chunk_samples = 1024
    step = chunk_samples * frame_bytes
    for offset in range(0, len(prepared.pcm), step):
        block = prepared.pcm[offset:offset + step]
        samples = len(block) // frame_bytes
        if not samples:
            break
        frame = av.AudioFrame(format="s16", layout=layout, samples=samples)
        plane = frame.planes[0]
        plane.update(block[:plane.buffer_size].ljust(plane.buffer_size, b"\x00"))
        frame.rate = prepared.rate
        for resampled in resampler.resample(frame):
            resampled.pts = None
            fifo.write(resampled)
    for resampled in resampler.resample(None):
        resampled.pts = None
        fifo.write(resampled)

    frame_size = context.frame_size or 1024
    pts = 0
    while True:
        chunk = fifo.read(frame_size)
        if chunk is None:
            break
        chunk.pts, chunk.time_base = pts, Fraction(1, context.sample_rate)
        pts += chunk.samples
        for packet in stream.encode(chunk):
            container.mux(packet)
    tail = fifo.read()
    if tail is not None:
        tail.pts, tail.time_base = pts, Fraction(1, context.sample_rate)
        for packet in stream.encode(tail):
            container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
