"""G.726 nibble packing, checked against a decoder that is known to be right.

This is the test that should have existed before the mapping was written, and
its absence let an inverted one ship. The failure mode is the worst shape there
is: **both packings decode without error**, at the correct length, with healthy
entropy and plausible silence runs. Nothing downstream can tell. Only a
comparison against a known-correct decode exposes it.

Two things make the check work, and both were arrived at by measurement:

**The oracle is ffmpeg's own encoder.** Encode a known signal with a known
packing, hand the bytes to depackr's full path as RTP, and see whether what
comes out is the signal that went in. depackr decodes via PyAV, so a correct
mapping reproduces the input almost exactly; a swapped one reproduces noise.

**The signal has to be broadband.** Measured separation between the right and
wrong packing, correlation against the original:

    pure 440 Hz tone   right 0.9995   wrong 0.9540   separation 0.05
    speech-like        right 0.9988   wrong 0.7885   separation 0.21
    white noise        right 0.9949   wrong 0.0051   separation 0.99

A tone survives the wrong nibble order almost intact, which is exactly how this
hid — a sine is so spectrally sparse that scrambling the codewords still leaves
something correlated with it. Noise has nowhere to hide.
"""
from __future__ import annotations

import io
import math
import random
import struct

import pytest

pytest.importorskip("av")
import av
from synth import make_rtp_pkt

from depackr.codec.audio_out import decode_to_pcm
from depackr.depacketize.codecs import audio_format_from_sdp, iter_access_units
from depackr.depacketize.source import interleaved_source
from depackr.depacketize.stats import DepackStats
from depackr.net.sdp import parse_sdp

RATE = 8000
SAMPLES = 8000            # one second
CODE_SIZE = 4             # G726-32: 4 bits per codeword
PTIME_SAMPLES = 160       # 20 ms
PTIME_BYTES = PTIME_SAMPLES * CODE_SIZE // 8

#: The two SDP encoding names and the ffmpeg raw format each one's wire packing
#: actually is. Confirmed against ffmpeg's own SDP handling on a live RTSP
#: session rather than read off the names, because the names invite the
#: opposite guess: RFC 3551's plain ``G726-32`` is the *little-endian*
#: (right-justified) packing, and it is ``AAL2-G726-32`` that uses the ITU
#: big-endian layout ffmpeg simply calls ``g726``.
PACKINGS = {
    "G726-32": "g726le",
    "AAL2-G726-32": "g726",
}


def _noise_pcm() -> bytes:
    """Broadband, seeded. See the module docstring for why not a tone."""
    rng = random.Random(7)
    return struct.pack(f"<{SAMPLES}h",
                       *[rng.randint(-9000, 9000) for _ in range(SAMPLES)])


def _encode(pcm: bytes, raw_format: str) -> bytes:
    """Encode PCM to G.726 with a specific packing. The oracle's half."""
    buf = io.BytesIO()
    container = av.open(buf, "w", format=raw_format)
    stream = container.add_stream(raw_format, rate=RATE)
    stream.layout = "mono"
    stream.codec_context.options = {"code_size": str(CODE_SIZE)}
    for offset in range(0, len(pcm), 2048):
        block = pcm[offset:offset + 2048]
        frame = av.AudioFrame(format="s16", layout="mono", samples=len(block) // 2)
        plane = frame.planes[0]
        plane.update(block[:plane.buffer_size].ljust(plane.buffer_size, b"\x00"))
        frame.rate = RATE
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()
    return buf.getvalue()


def _as_rtp(elementary: bytes, start_ts: int = 5000) -> bytes:
    """Frame G.726 bytes as an interleaved RTP audio track on an even cadence."""
    chunks = [elementary[i:i + PTIME_BYTES]
              for i in range(0, len(elementary), PTIME_BYTES)]
    return b"".join(
        make_rtp_pkt(channel=2, payload=chunk, seq=i + 1, pt=97,
                     timestamp=start_ts + i * PTIME_SAMPLES)
        for i, chunk in enumerate(chunks) if chunk)


def _sdp(encoding_name: str) -> dict:
    return parse_sdp(
        "v=0\r\no=- 0 0 IN IP4 198.51.100.23\r\ns=-\r\n"
        "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
        f"m=audio 0 RTP/AVP 97\r\na=rtpmap:97 {encoding_name}/8000\r\n")


def _through_depackr(raw: bytes, fmt) -> bytes:
    stats = DepackStats()
    units = list(iter_access_units(interleaved_source(raw, 2, stats=stats),
                                   fmt.codec, stats))
    assert units, "no audio access units — the fixture is broken, not the codec"
    pcm, samples = decode_to_pcm(units, fmt, origin_ts=units[0].timestamp)
    assert samples, "decode produced nothing"
    return pcm


def _correlation(a: bytes, b: bytes) -> float:
    n = min(len(a), len(b)) // 2
    x = struct.unpack(f"<{n}h", a[:n * 2])
    y = struct.unpack(f"<{n}h", b[:n * 2])
    mx, my = sum(x) / n, sum(y) / n
    num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y, strict=True))
    dx = math.sqrt(sum((xi - mx) ** 2 for xi in x))
    dy = math.sqrt(sum((yi - my) ** 2 for yi in y))
    return num / (dx * dy) if dx and dy else 0.0


# ── the mapping ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("encoding_name", sorted(PACKINGS))
def test_g726_decodes_to_the_audio_that_was_encoded(encoding_name):
    """End to end through depackr, against the signal that went in.

    A swapped mapping fails this at correlation ~0.005 — not marginally, and
    not as an error, which is the whole point.
    """
    original = _noise_pcm()
    wire = _encode(original, PACKINGS[encoding_name])
    fmt = audio_format_from_sdp(_sdp(encoding_name))

    decoded = _through_depackr(_as_rtp(wire), fmt)

    assert _correlation(original, decoded) > 0.98, (
        f"{encoding_name} decoded to something uncorrelated with what was "
        f"encoded — the nibble packing is wrong, and note that it did not "
        f"raise, produce the wrong length, or look statistically unusual"
    )


@pytest.mark.parametrize("encoding_name", sorted(PACKINGS))
def test_the_other_packing_is_measurably_wrong(encoding_name):
    """The non-vacuity guard, and the reason the threshold above means
    anything. If both packings scored well the first test would be satisfied by
    a coin flip."""
    original = _noise_pcm()
    swapped = "g726" if PACKINGS[encoding_name] == "g726le" else "g726le"
    wire = _encode(original, swapped)
    fmt = audio_format_from_sdp(_sdp(encoding_name))

    decoded = _through_depackr(_as_rtp(wire), fmt)

    assert _correlation(original, decoded) < 0.20, (
        "the two packings are not distinguishable by this fixture, so the "
        "test above proves nothing"
    )


@pytest.mark.parametrize(("encoding_name", "expected"), sorted(PACKINGS.items()))
def test_the_registry_maps_each_name_to_the_packing_it_really_is(
        encoding_name, expected):
    """Pinned separately from the decode so a regression names itself.

    Counter-intuitive on purpose, and the reason it is spelled out: the plain
    RFC 3551 name maps to ffmpeg's ``g726le``, and the AAL2 name to plain
    ``g726``. Reading the names the obvious way round produces audio that
    decodes cleanly and sounds wrong.
    """
    assert audio_format_from_sdp(_sdp(encoding_name)).codec == \
        f"adpcm_{expected}"


def test_a_tone_would_not_have_caught_this():
    """Documents why the fixture uses noise, as an executable note.

    A 440 Hz sine still correlates at ~0.95 through the wrong packing, which
    passes any reasonable threshold. Keeping this as a test means the next
    person to 'simplify' the fixture to a tone finds out here.
    """
    tone = struct.pack(f"<{SAMPLES}h",
                       *[int(9000 * math.sin(2 * math.pi * 440 * k / RATE))
                         for k in range(SAMPLES)])
    wire = _encode(tone, "g726")
    fmt = audio_format_from_sdp(_sdp("G726-32"))     # deliberately the wrong one

    decoded = _through_depackr(_as_rtp(wire), fmt)

    assert _correlation(tone, decoded) > 0.85, (
        "a tone no longer survives the wrong packing — if that is genuinely "
        "true the fixture could be simplified, but verify it rather than "
        "assuming it"
    )
