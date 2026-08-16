"""Which parameter sets the muxer initializes the container with.

A stream-copy remux hands the container the codec's parameter sets out of band,
and there are two places to get them: the SDP's ``sprop-parameter-sets``, and the
SPS/PPS carried in the stream itself. **When those disagree, only one of them
describes the slices actually being written.**

That is not hypothetical. MediaMTX relaying an ordinary H.264 publisher was
observed advertising a Baseline SPS (``6742c00d…``) in SDP while the in-band
parameter sets were High (``6764000d…``). depackr preferred the SDP copy, so the
container was initialized with a profile the slices were never coded against,
and the result decoded with hundreds of errors while ffmpeg's stream copy of the
same session decoded cleanly.

**In-band wins when it is complete.** The parameter sets traveling with the
slices are what the encoder is currently using; SDP is signaling captured at
session setup, which can be stale, second-hand or simply wrong. SDP remains the
fallback, because plenty of streams never repeat their parameter sets in-band —
that is the whole reason the sprop attribute exists.

The failure this prevents has no error at the depackr layer: the mux succeeds,
the file is written, `success=True`, and only a decoder further down complains.
"""
from __future__ import annotations

import base64

import pytest

pytest.importorskip("av")

from depackr.codec.clip import _muxer_extradata
from depackr.depacketize.access import AccessUnit

# Two genuinely different H.264 parameter sets, taken from the observed
# disagreement. The profile_idc is the second byte: 0x42 is Baseline, 0x64 High.
SDP_SPS = bytes.fromhex("6742c00dda0507ec0440000003004000000ca3c50aa8")
SDP_PPS = bytes.fromhex("68ce0fc8")
INBAND_SPS = bytes.fromhex("6764000dacd94141fa1000000300100000030320f1429960")
INBAND_PPS = bytes.fromhex("68ebe3cb22c0")

START = b"\x00\x00\x00\x01"


def _sdp_with_sprop(*nals: bytes) -> dict:
    joined = ",".join(base64.b64encode(n).decode() for n in nals)
    # `a=framesize` too, so the muxer never has to decode a frame to learn the
    # dimensions — these NALs are real parameter sets but the slice bytes are
    # synthetic and will not decode.
    return {"video": {"format_params": {"sprop-parameter-sets": joined},
                      "resolution": {"width": 320, "height": 240}}}


def _units(*, inband: bool) -> list[tuple[AccessUnit, int]]:
    """A keyframe access unit, optionally preceded by in-band parameter sets."""
    data = bytearray()
    if inband:
        data += START + INBAND_SPS + START + INBAND_PPS
    data += START + b"\x65" + b"\x11" * 40
    return [(AccessUnit(timestamp=0, data=bytes(data), keyframe=True,
                        complete=True), 0)]


def test_in_band_parameter_sets_win_over_a_disagreeing_sdp():
    """The regression. Both sources are present and they describe different
    profiles; the slices were coded against the in-band one."""
    sdp = _sdp_with_sprop(SDP_SPS, SDP_PPS)

    extradata = _muxer_extradata(_units(inband=True), "h264", sdp)

    assert INBAND_SPS in extradata, (
        "the container was initialized from SDP while the slices being written "
        "were coded against the in-band parameter sets"
    )
    assert SDP_SPS not in extradata


def test_sdp_is_still_used_when_the_stream_carries_no_parameter_sets():
    """The reason sprop exists at all. A stream that never repeats its
    parameter sets in-band has no other source, and preferring in-band must not
    turn into requiring it."""
    sdp = _sdp_with_sprop(SDP_SPS, SDP_PPS)

    extradata = _muxer_extradata(_units(inband=False), "h264", sdp)

    assert SDP_SPS in extradata
    assert SDP_PPS in extradata


def test_an_incomplete_in_band_set_falls_back_rather_than_shipping_half():
    """An SPS with no PPS is not usable extradata. Returning it because it was
    found in-band would replace a wrong-but-complete answer with an
    unusable one — the container rejects every packet and writes nothing."""
    partial = [(AccessUnit(timestamp=0,
                           data=START + INBAND_SPS + START + b"\x65" + b"\x11" * 40,
                           keyframe=True, complete=True), 0)]
    sdp = _sdp_with_sprop(SDP_SPS, SDP_PPS)

    extradata = _muxer_extradata(partial, "h264", sdp)

    assert SDP_SPS in extradata, "an SPS without its PPS is not a usable set"


def test_neither_source_yields_nothing():
    assert _muxer_extradata(_units(inband=False), "h264", None) is None


def test_agreement_is_unaffected():
    """The overwhelmingly common case: both sources say the same thing, and the
    change must be invisible."""
    sdp = _sdp_with_sprop(INBAND_SPS, INBAND_PPS)

    extradata = _muxer_extradata(_units(inband=True), "h264", sdp)

    assert INBAND_SPS in extradata
    assert INBAND_PPS in extradata


def test_hevc_prefers_in_band_too():
    """Same rule, and HEVC needs all three sets before in-band counts as
    complete — VPS, SPS and PPS."""
    vps = bytes.fromhex("40010c01ffff016000000300b0000003000003005d999809")
    sps = bytes.fromhex("420101016000000300b0000003000003005da0028080")
    pps = bytes.fromhex("4401c0f7c0cc90")
    data = (START + vps + START + sps + START + pps
            + START + b"\x26\x01" + b"\x11" * 40)
    units = [(AccessUnit(timestamp=0, data=data, keyframe=True, complete=True), 0)]
    sdp = {"video": {"format_params": {
        "sprop-vps": base64.b64encode(b"\x40\x01\xde\xad").decode(),
        "sprop-sps": base64.b64encode(b"\x42\x01\xbe\xef").decode(),
        "sprop-pps": base64.b64encode(b"\x44\x01\xfe\xed").decode(),
    }}}

    extradata = _muxer_extradata(units, "hevc", sdp)

    assert vps in extradata and sps in extradata and pps in extradata
    assert b"\xde\xad" not in extradata


# ── the parameter sets that actually reach the file ──────────────────────────

def _real_baseline_units():
    """Real Baseline H.264 access units with the parameter sets stripped out.

    Stripped deliberately: this reproduces a source that signals SPS/PPS only in
    SDP, which is what makes the encoder's leaked extradata fatal rather than
    merely wrong. Returns ``(units, sps, pps)``.
    """
    import fractions
    import io

    import av

    buf = io.BytesIO()
    out = av.open(buf, "w", format="h264")
    stream = out.add_stream("libx264", rate=15)
    stream.width, stream.height = 320, 240
    stream.pix_fmt = "yuv420p"
    stream.time_base = fractions.Fraction(1, 15)
    stream.codec_context.options = {"preset": "ultrafast", "profile": "baseline",
                                    "g": "4"}
    for i in range(8):
        frame = av.VideoFrame(320, 240, "yuv420p")
        for plane in frame.planes:
            plane.update(bytes([(i * 17) % 251]) * plane.buffer_size)
        frame.pts = i
        out.mux(stream.encode(frame))
    out.mux(stream.encode(None))
    out.close()

    sps = pps = None
    units = []
    for nal in buf.getvalue().split(START):
        if not nal:
            continue
        kind = nal[0] & 0x1F
        if kind == 7:
            sps = nal
        elif kind == 8:
            pps = nal
        else:
            units.append((AccessUnit(timestamp=len(units) * 6000,
                                     data=START + nal, keyframe=kind == 5,
                                     complete=True), len(units) * 6000))
    return units, sps, pps


def test_the_written_container_carries_the_streams_own_parameter_sets(tmp_path):
    """The bug this file exists for, checked where it bit: in the output.

    Setting ``codec_context.extradata`` on an ``add_stream`` result is accepted
    without complaint and then silently discarded — the encoder that
    ``add_stream`` builds writes its own when the header goes out. Asserting on
    what we *passed in* would pass forever; only reading it back catches this.

    Baseline (profile_idc 0x42) is chosen deliberately, because libx264's
    default is High (0x64): a regression shows up as the encoder's own value
    rather than as an absence.
    """
    import av

    from depackr.codec.clip import _mux

    units, sps, pps = _real_baseline_units()
    assert sps and pps and units, "fixture produced no parameter sets"
    assert sps[1] == 0x42, f"fixture is not Baseline: {sps[:4].hex()}"

    out = tmp_path / "extradata.mp4"
    _mux(units, "h264", str(out), 90000, _sdp_with_sprop(sps, pps))

    with av.open(str(out)) as container:
        written = container.streams.video[0].codec_context.extradata

    assert written, "no parameter sets reached the container"
    assert written[1] == 0x42, (
        f"container says profile 0x{written[1]:02x}; the stream's SPS says "
        f"0x42. The encoder's own extradata overwrote it: {written.hex()}"
    )


# ── the codec that escapes the trap, demonstrated rather than asserted ───────

#: The VPx codecs, their libvpx encoder, and how to read a keyframe off a bare
#: frame. Both take the `add_stream` route for the same reason, so both are
#: proven the same way rather than one being trusted on the other's evidence.
_VPX = {
    "vp8": ("libvpx", lambda d: not (d[0] & 0x01)),       # RFC 6386 §9.1
    "vp9": ("libvpx-vp9", lambda d: not (d[0] & 0x04)),   # frame_type bit
}


def _real_vpx_units(codec: str):
    """Real libvpx access units — bare frames, as the depacketizer emits.

    Built with `.webm` rather than an elementary format because **libav has no
    raw VP8 or VP9 demuxer**: it offers IVF, which is a container with its own
    file and per-frame headers, not the bare frames the RTP payload formats
    carry. That absence is why neither codec can use the
    `add_stream_from_template` route and both take the `add_stream` fallback.
    """
    import fractions
    import io

    import av

    encoder, _ = _VPX[codec]
    buf = io.BytesIO()
    out = av.open(buf, "w", format="webm")
    stream = out.add_stream(encoder, rate=25)
    stream.width, stream.height = 320, 240
    stream.pix_fmt = "yuv420p"
    stream.time_base = fractions.Fraction(1, 25)
    stream.codec_context.options = {"g": "4", "cpu-used": "8",
                                    "deadline": "realtime"}
    for i in range(8):
        frame = av.VideoFrame(320, 240, "yuv420p")
        for plane in frame.planes:
            plane.update(bytes([(i * 17) % 251]) * plane.buffer_size)
        frame.pts = i
        out.mux(stream.encode(frame))
    out.mux(stream.encode(None))
    out.close()

    buf.seek(0)
    units = []
    with av.open(buf, "r", format="webm") as demux:
        for packet in demux.demux(demux.streams.video[0]):
            data = bytes(packet)
            if not data:
                continue
            ts = len(units) * 3600
            units.append((AccessUnit(timestamp=ts, data=data,
                                     keyframe=_VPX[codec][1](data),
                                     complete=True), ts))
    return units


@pytest.mark.parametrize("codec", sorted(_VPX))
def test_the_vpx_codecs_need_no_extradata_and_the_written_file_proves_it(
        codec, tmp_path):
    """§26a claims VP8 and VP9 carry no out-of-band configuration, which is
    what licenses the `add_stream` fallback for them. Claimed is not proven.

    Opus is the cautionary case in this very file: it *looks* fine through the
    same encoder-backed path and survives only because `OpusHead` happens to
    be a pure function of rate and channel count. "No configuration" deserves
    the same read-back rather than the same optimism — so this writes a real
    clip for each and checks the file both lacks extradata and decodes.
    """
    import av

    from depackr.codec.clip import _mux

    units = _real_vpx_units(codec)
    assert units, f"fixture produced no {codec} access units"
    assert units[0][0].keyframe, "fixture does not start on a keyframe"

    out = tmp_path / f"{codec}.mkv"
    _mux(units, codec, str(out), 90000, None)

    with av.open(str(out)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.name == codec
        # The whole claim: nothing out-of-band, so there is nothing for an
        # encoder to overwrite with a wrong value.
        assert not stream.codec_context.extradata, (
            f"{codec} gained extradata: {stream.codec_context.extradata!r} — "
            f"if this codec now carries configuration, the add_stream "
            f"fallback is no longer safe for it"
        )
        decoded = len(list(container.decode(stream)))

    assert decoded, f"the written {codec} file decoded no frames"


# ── AV1: the codec that does NOT escape the trap, and the condition that
#    makes its route correct anyway ─────────────────────────────────────────

def _real_av1_units(width: int, height: int):
    """Real libsvtav1 temporal units at an arbitrary resolution.

    Deliberately parameterized. AV1's `av1C` is synthesized by the
    encoder-backed stream from the *declared* dimensions, so a fixture fixed
    at one size cannot tell a correct `av1C` from a defaulted one — and
    320x240 in particular hides the bug, because it is what a test would
    naturally also declare.
    """
    import fractions
    import io

    import av

    buf = io.BytesIO()
    out = av.open(buf, "w", format="mp4")
    stream = out.add_stream("libsvtav1", rate=25)
    stream.width, stream.height = width, height
    stream.pix_fmt = "yuv420p"
    stream.time_base = fractions.Fraction(1, 25)
    stream.codec_context.options = {"preset": "10", "g": "4"}
    for i in range(8):
        frame = av.VideoFrame(width, height, "yuv420p")
        for plane in frame.planes:
            plane.update(bytes([(i * 31) % 251]) * plane.buffer_size)
        frame.pts = i
        out.mux(stream.encode(frame))
    out.mux(stream.encode(None))
    out.close()

    buf.seek(0)
    units = []
    with av.open(buf, "r", format="mp4") as demux:
        source_av1c = demux.streams.video[0].codec_context.extradata
        for packet in demux.demux(demux.streams.video[0]):
            data = bytes(packet)
            if not data:
                continue
            ts = len(units) * 3600
            units.append((AccessUnit(timestamp=ts, data=data,
                                     keyframe=packet.is_keyframe,
                                     complete=True), ts))
    return units, source_av1c


def test_the_av1_clip_container_agrees_with_its_own_bitstream(tmp_path):
    """AV1's route is correct for a reason worth pinning precisely.

    `av1C` is **not** parsed from the in-band sequence header. The
    encoder-backed stream synthesizes it from the dimensions declared on the
    codec context, and `_video_stream` sets those from `_dimensions()`, which
    decodes a frame. So the whole correctness of AV1 clip rests on
    `_dimensions()` telling the truth — and when it does, the container
    matches the bitstream exactly.

    Asserted at **426x178**, not 320x240. A defaulted `av1C` claims 640x480
    and a test at 320x240 would be comparing against a number it also
    declared; either way the mismatch this exists to catch would be invisible.
    """
    import av

    from depackr.codec.clip import _mux

    units, source_av1c = _real_av1_units(426, 178)
    assert units and units[0][0].keyframe, "fixture does not start on a keyframe"

    out = tmp_path / "av1.mp4"
    _mux(units, "av1", str(out), 90000, None)

    with av.open(str(out)) as container:
        stream = container.streams.video[0]
        # Not asserted: `codec_context.name`. It reads back as `libdav1d`
        # rather than `av1` — the name-versus-implementation split from
        # DECODER_NAMES showing up a third time, on read-back. ffprobe says
        # `av1` because it names the codec; PyAV names the decoder it picked.
        # The `av1C` and the dimensions below are the load-bearing facts.
        #
        # The container's own claim, which is what every tool that does not
        # decode will believe.
        assert (stream.width, stream.height) == (426, 178), (
            f"container says {stream.width}x{stream.height}; the stream is "
            f"426x178. The av1C was synthesized from wrong dimensions — the "
            f"phase-4 extradata defect, reproducing on AV1."
        )
        assert stream.codec_context.extradata == source_av1c, (
            "the written av1C differs from the encoder's own for this stream"
        )
        frame = next(container.decode(stream))

    # And the bitstream agrees with the container, which is the property a
    # lying header breaks while still decoding cleanly.
    assert (frame.width, frame.height) == (426, 178)


def test_a_wrong_dimension_would_produce_a_lying_av1_container(tmp_path):
    """The non-vacuity guard for the test above, and the reason AV1 needs one.

    VP8 and VP9 escape the encoder-extradata trap outright — they carry no
    out-of-band configuration, so there is nothing to get wrong. AV1 does
    *not* escape it: it has an `av1C`, and the encoder will happily build one
    from whatever dimensions it is handed. This drives that failure
    deliberately, so "the container agrees" above is a real assertion rather
    than something no reachable input could break.

    The failure mode is the dangerous kind: the file still decodes cleanly,
    and only the container header lies.
    """
    import fractions

    import av

    units, _ = _real_av1_units(426, 178)

    out = tmp_path / "lying.mp4"
    container = av.open(str(out), "w")
    stream = container.add_stream("av1")
    stream.codec_context.width, stream.codec_context.height = 320, 240
    stream.time_base = fractions.Fraction(1, 90000)
    for unit, pts in units:
        packet = av.Packet(unit.data)
        packet.stream = stream
        packet.time_base = fractions.Fraction(1, 90000)
        packet.pts = packet.dts = pts
        if unit.keyframe:
            packet.is_keyframe = True
        container.mux(packet)
    container.close()

    with av.open(str(out)) as written:
        video = written.streams.video[0]
        header = (video.width, video.height)
        decoded = next(written.decode(video))

    assert header == (320, 240), "the fixture did not reproduce the defect"
    assert (decoded.width, decoded.height) == (426, 178)
    assert header != (decoded.width, decoded.height), (
        "container and bitstream agree, so this fixture proves nothing"
    )


# ── the same trap on the audio side ──────────────────────────────────────────

def test_a_copied_opus_track_carries_the_right_opus_head(tmp_path):
    """`add_stream("opus")` builds an encoder too, and it overwrites extradata
    exactly as the video one does — verified: assigning a deliberately wrong
    AudioSpecificConfig to an AAC stream comes back as the encoder's.

    depackr survives that for Opus only because OpusHead is a pure function of
    channel count and rate, so the head it synthesizes is byte-identical to the
    one libopus derives from the same values. That is correct by coincidence
    rather than by construction, which is exactly the kind of thing that drifts
    silently — so it is pinned by reading the file back rather than by trusting
    the assignment.
    """
    import av

    from depackr.codec.audio_out import (
        AudioTrack,
        PreparedAudio,
        add_audio_stream,
        opus_extradata,
        write_audio,
    )
    from depackr.depacketize.codecs import AudioFormat

    fmt = AudioFormat(codec="opus", name="opus", payload_type=111,
                      clock_rate=48000, channels=2)
    head = opus_extradata(fmt)
    prepared = PreparedAudio(
        track=AudioTrack(codec="opus", output_codec="opus", action="copy"),
        codec="opus", rate=48000, channels=2, extradata=head,
        packets=tuple((b"\xfc\xff\xfe" + b"\x00" * 20, i * 960)
                      for i in range(10)))

    out = tmp_path / "opus.mp4"
    container = av.open(str(out), "w")
    stream = add_audio_stream(container, prepared)
    assert stream is not None
    write_audio(container, stream, prepared)
    container.close()

    with av.open(str(out)) as written:
        got = written.streams.audio[0].codec_context.extradata

    assert got == head, (
        f"the OpusHead in the file is not the one depackr built. synthesized "
        f"{head.hex()}, file has {got.hex() if got else None} — the encoder's "
        f"defaults and ours have diverged"
    )
    assert got.startswith(b"OpusHead")
    assert got[9] == 2, "channel count must survive into the container"
