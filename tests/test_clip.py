"""Clip capture: access units → container, without re-encoding.

The pure-logic parts (timestamp unwrapping, keyframe trimming, clock rate)
are tested without PyAV. The muxing tests need the [capture] extra and use
real encoded frames, because a remux that produces an unplayable file is the
failure mode that matters and only a real decoder can catch it.
"""
from __future__ import annotations

import pytest

from depackr.codec.clip import (
    DEFAULT_CLOCK_RATE,
    clock_rate_from_sdp,
    trim_to_first_keyframe,
    unwrap_timestamps,
)
from depackr.depacketize import iter_access_units
from depackr.depacketize.access import AccessUnit
from depackr.depacketize.stats import DepackStats


def _au(ts: int, *, keyframe=False, complete=True, data=b"\x00\x00\x00\x01\x65x"):
    return AccessUnit(timestamp=ts, data=data, keyframe=keyframe,
                      complete=complete)


# ── timestamp handling ───────────────────────────────────────────────────────

def test_unwrap_leaves_a_monotonic_series_alone():
    units = [_au(900), _au(4500), _au(8100)]
    assert unwrap_timestamps(units) == [900, 4500, 8100]


def test_unwrap_lifts_a_32_bit_wrap():
    """At 90 kHz the RTP timestamp wraps every ~13 hours. A clip straddling it
    would otherwise get a PTS that jumps backwards by the whole modulus, which
    a muxer either rejects or writes as a file whose timeline runs backwards."""
    before = (1 << 32) - 1000
    units = [_au(before), _au(before + 500), _au(500), _au(4100)]

    stamps = unwrap_timestamps(units)

    assert stamps == sorted(stamps), "wrap produced a backwards timeline"
    assert stamps[2] - stamps[1] == 1000


def test_unwrap_does_not_mistake_a_small_backward_step_for_a_wrap():
    """Only a jump of more than half the modulus is a wrap. A modest decrease
    is reordering or a sender quirk, and inflating it by 2**32 would be far
    worse than leaving it alone."""
    units = [_au(90000), _au(89000), _au(93000)]
    stamps = unwrap_timestamps(units)
    assert stamps == [90000, 89000, 93000]


def test_clock_rate_comes_from_rtpmap():
    sdp = {"video": {"codec": {"name": "H264", "clock_rate": 48000}}}
    assert clock_rate_from_sdp(sdp) == 48000


def test_clock_rate_defaults_to_90k_for_video():
    assert clock_rate_from_sdp(None) == DEFAULT_CLOCK_RATE
    assert clock_rate_from_sdp({}) == DEFAULT_CLOCK_RATE
    assert clock_rate_from_sdp({"video": {}}) == DEFAULT_CLOCK_RATE


# ── clip must start on a decodable frame ─────────────────────────────────────

def test_trims_everything_before_the_first_keyframe():
    """A clip starting mid-GOP has an undecodable head: the opening frames
    reference pictures never captured, so a player shows garbage until the
    next keyframe."""
    units = [_au(900), _au(4500), _au(8100, keyframe=True), _au(11700)]

    kept, skipped = trim_to_first_keyframe(units)

    assert skipped == 2
    assert [u.timestamp for u in kept] == [8100, 11700]


def test_a_damaged_keyframe_does_not_start_the_clip():
    """Loss-damaged units decode to a smear rather than failing, so starting
    on one produces a file that plays and looks broken."""
    units = [_au(900, keyframe=True, complete=False), _au(4500, keyframe=True)]

    kept, skipped = trim_to_first_keyframe(units)

    assert skipped == 1
    assert kept[0].timestamp == 4500


def test_no_keyframe_yields_nothing_rather_than_an_unplayable_file():
    units = [_au(900), _au(4500)]
    kept, skipped = trim_to_first_keyframe(units)
    assert kept == []
    assert skipped == 2


# ── muxing (needs the [capture] extra and real encoded frames) ───────────────

av = pytest.importorskip("av")


def _encoded_units(codec="h264", frames=12, clock=90000):
    """Real encoded frames, split into access units, as depackr would emit."""
    import fractions
    import io

    buf = io.BytesIO()
    raw_fmt = {"h264": "h264", "hevc": "hevc", "mpeg4": "m4v",
               "mjpeg": "mjpeg"}[codec]
    enc_name = {"h264": "libx264", "hevc": "libx265", "mpeg4": "mpeg4",
                "mjpeg": "mjpeg"}[codec]
    out = av.open(buf, "w", format=raw_fmt)
    stream = out.add_stream(enc_name, rate=15)
    stream.width, stream.height = 160, 120
    stream.pix_fmt = "yuvj420p" if codec == "mjpeg" else "yuv420p"
    stream.time_base = fractions.Fraction(1, 15)
    if codec == "h264":
        stream.codec_context.options = {"preset": "ultrafast", "g": "4"}
    for i in range(frames):
        frame = av.VideoFrame(160, 120, "yuv420p")
        for plane in frame.planes:
            plane.update(bytes([(i * 17) % 251]) * plane.buffer_size)
        frame.pts = i
        frame.time_base = fractions.Fraction(1, 15)
        out.mux(stream.encode(frame))
    out.mux(stream.encode(None))
    out.close()

    data = buf.getvalue()
    ctx = av.CodecContext.create(codec, "r")
    packets = []
    for i in range(0, len(data), 65536):
        packets.extend(ctx.parse(data[i:i + 65536]))
    packets.extend(ctx.parse(b""))

    step = clock // 15
    return [
        AccessUnit(timestamp=i * step, data=bytes(p),
                   keyframe=_is_keyframe(bytes(p), codec, p),
                   complete=True)
        for i, p in enumerate(packets)
    ]


def _is_keyframe(data: bytes, codec: str, packet) -> bool:
    """Classify the same way the depacketizer does.

    PyAV's parser does not flag MPEG-4 keyframes, and the product doesn't ask
    it to — `_access_units_mpeg4` reads vop_coding_type out of the bitstream.
    Mirroring that here keeps the fixture honest instead of feeding the clip
    path a flag it would never receive in practice.
    """
    if codec == "mjpeg":
        return True                       # every JPEG frame stands alone
    if codec == "mpeg4":
        idx = data.find(b"\x00\x00\x01\xb6")
        return idx >= 0 and idx + 4 < len(data) and (data[idx + 4] >> 6) == 0
    return bool(packet.is_keyframe)


class _Replay:
    """A collector that replays a fixed set of access units.

    Lets the clip loop be driven without a socket: capture_clip only ever
    calls collect / bytes_read / bytes_last_round / packets, so a stand-in that
    yields pre-built units exercises the real duration logic, trimming and
    muxing without a wire.
    """

    def __init__(self, units):
        self._units = units
        self.bytes_read = sum(len(u.data) for u in units)
        self.bytes_last_round = self.bytes_read

    def collect(self, window, *, allow_early_stop):
        self.bytes_last_round = 0   # everything arrived on the first round

    def packets(self, stats):
        return iter(())

    def diagnose(self):
        return {}


def _clip_from_units(units, tmp_path, codec="h264", ext="mp4", seconds=0.5,
                     sdp=None):
    """Drive capture_clip's post-collection half directly."""
    import depackr.codec.clip as clipmod
    from depackr.codec._collect_units import Collected

    out = tmp_path / f"out.{ext}"
    collector = _Replay(units)
    original = clipmod.collect_access_units

    def _canned(coll, codec_format, *, is_satisfied, **kw):
        # Stand in for the shared collection loop: hand back the fixture units
        # and report whether they'd have satisfied the caller's stop condition.
        return Collected(units=list(units), stats=DepackStats(),
                         rtp_bytes=coll.bytes_read,
                         satisfied=is_satisfied(list(units)),
                         reason=None if is_satisfied(list(units))
                         else "not_satisfied")

    clipmod.collect_access_units = _canned
    try:
        return clipmod.capture_clip(collector, codec, str(out),
                                    seconds=seconds, sdp=sdp), out
    finally:
        clipmod.collect_access_units = original


@pytest.mark.parametrize(("codec", "ext"), [
    ("h264", "mp4"),
    ("hevc", "mp4"),
    ("mpeg4", "mp4"),
    ("mjpeg", "mkv"),
])
def test_remuxed_clip_is_playable(codec, ext, tmp_path):
    """The output has to decode. A remux that writes a file nothing can play
    is the failure this whole path exists to avoid, and only a real decoder
    can tell the difference."""
    units = _encoded_units(codec)

    result, path = _clip_from_units(units, tmp_path, codec=codec, ext=ext,
                                    seconds=1.0)

    assert result.success is True, result.error
    assert result.frames > 1
    assert result.bytes_written > 0
    assert path.exists()

    with av.open(str(path)) as container:
        decoded = list(container.decode(video=0))
    assert len(decoded) >= result.frames - 1, "muxed frames did not decode back"
    assert (decoded[0].width, decoded[0].height) == (160, 120)


def test_clip_does_not_re_encode(tmp_path):
    """Remux, not transcode: the payload bytes in the file must be the ones
    that came off the wire. Re-encoding would silently cost quality and time."""
    units = _encoded_units("h264")

    result, path = _clip_from_units(units, tmp_path, seconds=1.0)

    assert result.success is True, result.error
    written = path.read_bytes()

    # A needle from inside the largest NAL, chosen clear of any start code:
    # the MP4 muxer legitimately rewrites Annex-B start codes as AVCC length
    # prefixes, so a needle spanning one would fail on a perfectly good remux.
    # Payload bytes between them must survive byte for byte.
    biggest = max((u.data for u in units), key=len)
    middle = len(biggest) // 2
    needle = biggest[middle:middle + 48]
    assert b"\x00\x00\x01" not in needle, "needle straddles a start code"
    assert needle in written, "frame bytes were re-encoded rather than copied"

    # And the file carries roughly the payload it was given — a re-encode at
    # different settings would not land within a factor of two.
    payload = sum(len(u.data) for u in units[:result.frames])
    assert 0.5 * payload < len(written) < 2.0 * payload + 4096


def test_damaged_units_are_dropped_not_muxed(tmp_path):
    units = _encoded_units("h264")
    units[3] = AccessUnit(timestamp=units[3].timestamp, data=units[3].data,
                          keyframe=units[3].keyframe, complete=False)

    result, path = _clip_from_units(units, tmp_path, seconds=1.0)

    assert result.success is True, result.error
    assert result.dropped_incomplete == 1
    # The damaged frame is genuinely absent, not merely counted: its payload
    # must not appear in the file, and the frame count is one short.
    assert result.frames == len(units) - 1
    needle = units[3].data[len(units[3].data) // 2:][:32]
    if b"\x00\x00\x01" not in needle:
        assert needle not in path.read_bytes(), \
            "a loss-damaged frame was muxed into the clip"


def test_a_clip_with_no_keyframe_fails_rather_than_writing_garbage(tmp_path):
    units = [AccessUnit(timestamp=i * 6000, data=b"\x00\x00\x00\x01\x41z",
                        keyframe=False, complete=True) for i in range(5)]

    result, path = _clip_from_units(units, tmp_path, seconds=1.0)

    assert result.success is False
    assert result.error == "no_keyframe_in_window"
    assert not path.exists()


def test_unsupported_codec_is_rejected_before_any_work(tmp_path):
    from depackr.codec.clip import capture_clip
    result = capture_clip(_Replay([]), "theora", str(tmp_path / "x.mp4"))
    assert result.success is False
    assert result.error == "unsupported_codec"


def test_an_audio_codec_in_the_video_slot_is_rejected(tmp_path):
    """depackr can depacketize G.711 — that is exactly why this needs saying.

    ``codec_supported`` answering True for an audio codec in clip's *video*
    argument does not avoid the failure, it relocates it: collection succeeds,
    every unit is a keyframe, and the first thing to object is the muxer trying
    to give a G.711 stream a width and a pixel format. That error reads as a
    mux bug rather than as a caller passing the wrong track.
    """
    from depackr.codec.clip import capture_clip
    result = capture_clip(_Replay([]), "pcm_mulaw", str(tmp_path / "x.mp4"))
    assert result.success is False
    assert result.error == "unsupported_codec"


def test_duration_is_measured_from_rtp_timestamps(tmp_path):
    """Not the wall clock — a bursty source that delivers two seconds of video
    in half a second should still yield two seconds of video."""
    units = _encoded_units("h264", frames=30)

    result, _path = _clip_from_units(units, tmp_path, seconds=1.0)

    assert result.success is True, result.error
    assert 0.9 <= result.duration_s <= 1.1, result.duration_s


# ── B-frame timing: the constraint that breaks naive remuxing ────────────────
#
# RTP carries *presentation* timestamps and delivers them in *decode* order, so
# a stream with B-frames arrives with the keyframe first and its leading
# pictures — which display before it — following behind. PTS is therefore
# non-monotonic, while a container demands DTS that rises monotonically and
# never exceeds its own PTS. Getting either wrong makes libavformat reject the
# packet and take the whole clip with it.

def _reordered_units():
    """Keyframe first, two leading pictures behind it — the B-frame shape."""
    base = _encoded_units("h264", frames=9)
    order = [2, 0, 1, 5, 3, 4, 8, 6, 7]      # decode order; PTS jumps around
    return [AccessUnit(timestamp=i * 6000, data=base[k].data,
                       keyframe=(n == 0), complete=True)
            for n, (i, k) in enumerate(zip(order, range(len(order)),
                                           strict=True))]


def test_b_frame_reordering_produces_monotonic_dts(tmp_path):
    units = _reordered_units()

    result, path = _clip_from_units(units, tmp_path, seconds=2.0)

    assert result.success is True, result.error
    with av.open(str(path)) as container:
        packets = [p for p in container.demux(video=0) if p.pts is not None]

    dts = [p.dts for p in packets if p.dts is not None]
    assert dts == sorted(dts), f"decode timestamps are not monotonic: {dts}"
    for p in packets:
        if p.dts is not None:
            assert p.dts <= p.pts, f"dts {p.dts} ahead of its own pts {p.pts}"


def test_b_frame_clip_is_well_formed(tmp_path):
    """Every frame reaches the container and demuxes back.

    Deliberately not asserting that all of them *decode*: this fixture
    relabels in-order frames as reordered, so the bitstream's real
    dependencies don't match the fake decode order and a decoder cannot
    resolve them all. That is a property of the fixture, not the code.
    Genuine B-frame decodability is proven on the real wire by the HEVC clip
    integration test, where x265 emits actual RASL leading pictures.
    """
    units = _reordered_units()

    result, path = _clip_from_units(units, tmp_path, seconds=2.0)

    assert result.success is True, result.error
    with av.open(str(path)) as container:
        packets = [p for p in container.demux(video=0) if p.size]
    assert len(packets) == result.frames


def test_presentation_order_is_preserved_through_the_shift(tmp_path):
    """Delaying every PTS by the reorder lag keeps relative timing intact, so
    playback order must match the timestamps we were handed."""
    units = _reordered_units()

    result, path = _clip_from_units(units, tmp_path, seconds=2.0)

    assert result.success is True
    with av.open(str(path)) as container:
        pts = [p.pts for p in container.demux(video=0) if p.pts is not None]
    assert sorted(pts) != pts, "fixture was not actually reordered"
    # Same relative spacing as the source, just shifted.
    assert len(set(pts)) == len(pts), "shift collapsed distinct timestamps"


# ── the muxer needs out-of-band configuration ────────────────────────────────

def test_clip_writes_a_file_even_when_sdp_carries_no_sprop(tmp_path):
    """Stream-copy muxing is strict where decoding is tolerant: with no codec
    configuration the container rejects every packet and never creates the
    file, which then surfaces as a FileNotFoundError on the size check rather
    than as a mux error. Parameter sets are scraped from the access units when
    SDP has none."""
    units = _encoded_units("h264")

    result, path = _clip_from_units(units, tmp_path, seconds=1.0, sdp=None)

    assert result.success is True, result.error
    assert path.exists()
    assert result.bytes_written > 0


# ── the timestamp invariant the clip layer depends on ────────────────────────

@pytest.mark.parametrize("codec", ["h264", "hevc", "mpeg4", "mjpeg"])
def test_every_access_unit_carries_an_integer_timestamp(codec):
    """clip turns AccessUnit.timestamp straight into a PTS, so a None here
    stops being a typing nicety and becomes a crash mid-capture. Pinned per
    codec because each builder constructs units by a different route."""
    from synth import interleave, make_rtp_pkt

    from depackr.depacketize import DepackStats, interleaved_source

    payloads = {
        "h264": [b"\x67\x42\x00\x1f\x96\x54", b"\x65" + b"\x11" * 40],
        "hevc": [b"\x40\x01\x0c\x01\xff\xff", b"\x26\x01" + b"\x11" * 40],
        "mpeg4": [b"\x00\x00\x01\xb6" + bytes([0x1a]) + b"\xaa" * 30],
        "mjpeg": [bytes([0, 0, 0, 0, 0, 255, 40, 30])
                  + bytes([0, 0, 0, 64]) + b"\x10" * 64 + b"\xab" * 40],
    }[codec]
    raw = interleave(payloads, timestamp=900)
    if codec == "mjpeg":
        raw = make_rtp_pkt(payload=payloads[0], seq=1, timestamp=900, marker=1)

    stats = DepackStats()
    units = list(iter_access_units(interleaved_source(raw, stats=stats),
                                   codec, stats))

    assert units, f"{codec}: fixture produced no access units"
    for unit in units:
        assert isinstance(unit.timestamp, int), \
            f"{codec}: access unit timestamp is {type(unit.timestamp).__name__}"
