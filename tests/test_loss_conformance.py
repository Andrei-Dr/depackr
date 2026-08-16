"""Loss-contract conformance, over every codec depackr claims.

**There are two contracts, and every codec is held to exactly one of them.**
Which one is not a judgement call — it follows from whether the codec joins
bytes across packets, which the registry records as ``CodecSpec.reassembles``.

**Contract A — codecs that reassemble (h264, hevc, mpeg4, mjpeg): never splice.**
Concatenating the bytes either side of a lost packet fabricates a unit that was
never sent — byte-for-byte plausible, decodes to garbage or a green smear, and
nothing downstream can tell. Abandon the unit and say so in the counters.

**Contract B — packet-aligned codecs (G.711, G.726, Opus): keep the gap.**
These fragment nothing, so there is no splice to prevent and the unit boundary
is never ambiguous. The failure available to them instead is a *timeline* one:
drop a packet's duration from the track and the audio plays back short, drifting
further out of sync with the video after every hole. So the missing packet must
still occupy the timeline, and — the part that looks wrong until you follow it
through — the surviving neighbors must report themselves **complete**, because
nothing about them is damaged and ``capture_clip`` throws incomplete units away.

Contract B is not the weaker one. It is a different failure with the same
signature: plausible output, silently wrong, no error anywhere.

The two synthesizer tables are checked against the registry, so a codec cannot
end up in neither (untested), in both (contradictory), or in the one that
disagrees with its own ``reassembles`` flag.

Every case runs twice: once clean, once with a hole. The clean run is the
non-vacuity guard. Without it, a codec that emitted nothing at all would sail
through the damaged-run assertions — every "no AU contains both halves" check
passes trivially over an empty list. The clean run proves the synthesized stream
really does produce the unit whose absence the damaged run is about to assert.
"""
from __future__ import annotations

import struct

import pytest
from synth import make_rtp_pkt

from depackr.depacketize.codecs import (
    PYAV_CODEC_NAMES,
    codec_reassembles,
    iter_access_units,
)
from depackr.depacketize.source import interleaved_source
from depackr.depacketize.stats import DepackStats

# Distinctive payload markers, one per side of the hole. Splicing shows up as
# both landing in the same access unit.
HEAD = b"\xa1" * 80
MID = b"\xa5" * 80
TAIL = b"\xa2" * 80

TS = 900


def _frame(parts: list[tuple[bytes, int]], drop: int | None) -> bytes:
    """Frame (payload, marker) pairs, omitting ``parts[drop]``.

    Sequence numbers come from position in the *full* list, so a dropped packet
    leaves its number unused and the source sees a genuine gap. Renumbering the
    survivors would hide the loss and the whole test would prove nothing.

    ``drop`` must be a *continuation* fragment, never the start one: a hole
    before a fragmented unit begins does not damage that unit, so dropping the
    start packet tests nothing.
    """
    return b"".join(
        make_rtp_pkt(payload=payload, seq=i + 1, timestamp=TS, marker=marker)
        for i, (payload, marker) in enumerate(parts)
        if i != drop
    )


# ── per-codec fragmentation synthesis ────────────────────────────────────────
#
# Each codec fragments differently, so the streams differ; the invariant does
# not. H.264 uses FU-A, H.265 FU, MPEG-4 splits a VOP at arbitrary byte
# boundaries (RFC 3016 has no fragmentation header at all), MJPEG uses scan
# fragment offsets.

def _h264_stream(hole: bool) -> bytes:
    """SPS, then an IDR fragmented across three FU-A packets."""
    def fu(start: int, end: int, data: bytes) -> bytes:
        return bytes([0x7C, (start << 7) | (end << 6) | 5]) + data

    return _frame([(b"\x67\x42\x00\x1f\x96\x54", 0),
                   (fu(1, 0, HEAD), 0),
                   (fu(0, 0, MID), 0),
                   (fu(0, 1, TAIL), 1)], drop=2 if hole else None)


def _hevc_stream(hole: bool) -> bytes:
    """VPS, then an IDR_W_RADL fragmented across three FU packets."""
    def fu(start: int, end: int, data: bytes) -> bytes:
        return bytes([49 << 1, 0x01, (start << 7) | (end << 6) | 19]) + data

    return _frame([(b"\x40\x01\x0c\x01\xff\xff", 0),
                   (fu(1, 0, HEAD), 0),
                   (fu(0, 0, MID), 0),
                   (fu(0, 1, TAIL), 1)], drop=2 if hole else None)


def _mpeg4_stream(hole: bool) -> bytes:
    """One I-VOP split across three packets at arbitrary byte boundaries."""
    return _frame([(b"\x00\x00\x01\xb6" + bytes([0x1a]) + HEAD, 0),
                   (MID, 0),
                   (TAIL, 1)], drop=1 if hole else None)


def _mjpeg_stream(hole: bool) -> bytes:
    """One JPEG frame across three RFC 2435 scan fragments."""
    def jpeg(offset: int, scan: bytes, first: bool) -> bytes:
        hdr = bytes([0, (offset >> 16) & 0xFF, (offset >> 8) & 0xFF, offset & 0xFF,
                     0, 255, 80, 60])
        if first:
            hdr += bytes([0, 0]) + struct.pack(">H", 64) + b"\x10" * 64
        return hdr + scan

    return _frame([(jpeg(0, HEAD, True), 0),
                   (jpeg(len(HEAD), MID, False), 0),
                   (jpeg(len(HEAD) + len(MID), TAIL, False), 1)],
                  drop=1 if hole else None)



def _aac_stream(hole: bool) -> bytes:
    """One oversized AAC access unit across three RFC 3640 fragments.

    Every fragment's AU header repeats the size of the *whole* unit, which is
    what marks it as a fragment rather than as three small units.
    """
    whole = len(HEAD) + len(MID) + len(TAIL)
    header = struct.pack(">H", 16) + bytes(
        int((f"{whole:013b}" + "000")[i:i + 8], 2) for i in (0, 8))
    return _frame([(header + HEAD, 0),
                   (header + MID, 0),
                   (header + TAIL, 1)], drop=1 if hole else None)


def _latm_stream(hole: bool) -> bytes:
    """One AudioMuxElement across three packets, marker on the last."""
    return _frame([(HEAD, 0), (MID, 0), (TAIL, 1)], drop=1 if hole else None)


def _vp8_stream(hole: bool) -> bytes:
    """One VP8 frame across three packets — RFC 7741.

    No fragmentation header of its own: continuation packets carry a plain
    descriptor with S clear, so the fragments are distinguished only by that
    bit and the reassembler is the sole thing standing between a hole and a
    spliced frame that still decodes.
    """
    def start(data: bytes) -> bytes:
        return b"\x10" + data          # S=1, PartID=0

    def cont(data: bytes) -> bytes:
        return b"\x01" + data          # S=0, PartID=1

    # First bitstream byte with P clear, so the frame reads as a keyframe.
    return _frame([(start(b"\x10" + HEAD), 0),
                   (cont(MID), 0),
                   (cont(TAIL), 1)], drop=1 if hole else None)


def _vp9_stream(hole: bool) -> bytes:
    """One VP9 frame across three packets — draft-ietf-payload-vp9.

    The frame boundary is explicit here where VP8 infers it: `B` opens the
    frame and `E` closes it, so the middle packet carries neither and is
    identifiable only as a continuation. Same exposure as VP8 — the
    reassembler is all that stands between a hole and a frame that splices
    back together and decodes to the wrong picture.
    """
    def start(data: bytes) -> bytes:
        return b"\x08" + data          # B=1

    def cont(data: bytes) -> bytes:
        return b"\x00" + data          # neither B nor E

    def end(data: bytes) -> bytes:
        return b"\x04" + data          # E=1

    # First bitstream byte 0x82: frame marker set, show_existing clear,
    # frame_type clear — a keyframe, matching what libvpx emits.
    return _frame([(start(b"\x82" + HEAD), 0),
                   (cont(MID), 0),
                   (end(TAIL), 1)], drop=1 if hole else None)


def _av1_stream(hole: bool) -> bytes:
    """One AV1 temporal unit across three packets — AOMedia RTP payload spec.

    Fragmentation is `Z`/`Y` on an element list rather than a bit on a fixed
    header: the middle packet both continues the previous OBU and continues
    into the next, so it carries `Z=1, Y=1` and no length prefix of its own.
    """
    def agg(z: bool, y: bool) -> bytes:
        # W=1: one element, length implied by the packet's end.
        return bytes([(0x80 if z else 0) | (0x40 if y else 0) | 0x10])

    # OBU header: type 6 (frame), has_size clear — the wire form.
    return _frame([(agg(False, True) + b"\x30" + HEAD, 0),
                   (agg(True, True) + MID, 0),
                   (agg(True, False) + TAIL, 1)], drop=1 if hole else None)


_SPLICE_SYNTHESIZERS = {
    "h264": _h264_stream,
    "hevc": _hevc_stream,
    "mpeg4": _mpeg4_stream,
    "mjpeg": _mjpeg_stream,
    "vp8": _vp8_stream,
    "vp9": _vp9_stream,
    "av1": _av1_stream,
    "aac": _aac_stream,
    "aac_latm": _latm_stream,
}


# ── contract B synthesis: whole frames, one per packet ───────────────────────
#
# No fragmentation exists in these codecs, so the hole is a whole packet and the
# assertion is about the timeline rather than about splicing. 160 samples is the
# 20 ms ptime every camera ships at 8 kHz.

GAP_SAMPLES = 160


def _packet_aligned_stream(hole: bool) -> bytes:
    """Four whole audio frames, one per packet, optionally missing the third.

    Timestamps advance by the sample count, which is what makes the gap
    measurable: the survivor after the hole must still be 2x ptime past its
    predecessor, not 1x.
    """
    frames = [HEAD, MID, TAIL, MID]
    return b"".join(
        make_rtp_pkt(payload=payload, seq=i + 1, pt=0,
                     timestamp=TS + i * GAP_SAMPLES, marker=0)
        for i, payload in enumerate(frames)
        if not (hole and i == 2)
    )


_GAP_SYNTHESIZERS = {
    "pcm_mulaw": _packet_aligned_stream,
    "pcm_alaw": _packet_aligned_stream,
    "adpcm_g726": _packet_aligned_stream,
    "adpcm_g726le": _packet_aligned_stream,
    "opus": _packet_aligned_stream,
}


def _run(raw: bytes, codec: str):
    stats = DepackStats()
    aus = list(iter_access_units(interleaved_source(raw, stats=stats), codec,
                                 stats=stats))
    return aus, stats


# ── the registry guard ───────────────────────────────────────────────────────

@pytest.mark.parametrize("codec", sorted(PYAV_CODEC_NAMES))
def test_every_codec_is_held_to_exactly_one_loss_contract(codec):
    """No silent skips, and no codec judged against the wrong contract.

    A codec in neither table is untested for loss. A codec in both is a
    contradiction. A codec in the table that disagrees with its own
    ``reassembles`` flag is being tested for a failure mode it cannot have,
    while the one it *can* have goes unchecked — which is worse than no test,
    because it reports green.
    """
    key = PYAV_CODEC_NAMES[codec]
    splices, gaps = key in _SPLICE_SYNTHESIZERS, key in _GAP_SYNTHESIZERS

    assert splices or gaps, (
        f"{codec!r} is in PYAV_CODEC_NAMES but has no loss synthesizer — add "
        f"one to _SPLICE_SYNTHESIZERS or _GAP_SYNTHESIZERS rather than leaving "
        f"the codec unverified"
    )
    assert not (splices and gaps), f"{codec!r} claims both loss contracts"
    assert splices == codec_reassembles(codec), (
        f"{codec!r} is in the {'splice' if splices else 'gap'} table but its "
        f"registry entry says reassembles={codec_reassembles(codec)} — one of "
        f"the two is wrong, and the test is checking the wrong failure mode"
    )


# ── contract A: codecs that reassemble ───────────────────────────────────────

@pytest.mark.parametrize("codec", sorted(_SPLICE_SYNTHESIZERS))
def test_fragment_interrupted_by_loss_is_never_spliced(codec):
    synth = _SPLICE_SYNTHESIZERS[PYAV_CODEC_NAMES[codec]]

    # ── control: the same stream, intact ─────────────────────────────────────
    # This is the non-vacuity guard. It proves the synthesized stream really
    # does reassemble a fragmented unit, so the damaged run's absence means
    # something.
    clean, clean_stats = _run(synth(hole=False), codec)

    assert clean, f"{codec}: synthesizer produced no access unit even intact"
    assert any(HEAD in au.data and TAIL in au.data for au in clean), (
        f"{codec}: the intact stream never reassembled across packets, so the "
        f"hole-punch below would prove nothing"
    )
    assert all(au.complete for au in clean), \
        f"{codec}: an undamaged access unit reported itself incomplete"
    assert clean_stats.fragments_dropped_on_loss == 0

    # ── the same stream with a packet missing mid-fragment ───────────────────
    damaged, stats = _run(synth(hole=True), codec)

    assert stats.packets_lost >= 1, f"{codec}: the hole was not even detected"
    assert stats.fragments_dropped_on_loss >= 1, (
        f"{codec}: loss mid-fragment did not abandon the unit — this codec is "
        f"not routed through FragmentReassembler"
    )
    assert not any(HEAD in au.data and TAIL in au.data for au in damaged), (
        f"{codec}: spliced the bytes either side of a hole into one unit"
    )
    assert all(au.complete is False for au in damaged if HEAD in au.data), (
        f"{codec}: an access unit a dropped fragment touched claimed to be "
        f"complete"
    )


# ── contract B: packet-aligned codecs ────────────────────────────────────────

@pytest.mark.parametrize("codec", sorted(_GAP_SYNTHESIZERS))
def test_a_lost_packet_leaves_a_gap_and_damages_nothing(codec):
    synth = _GAP_SYNTHESIZERS[PYAV_CODEC_NAMES[codec]]

    # ── control: the same stream, intact ─────────────────────────────────────
    # The non-vacuity guard, in the shape this contract needs: it proves the
    # synthesizer really does produce one unit per packet on an even cadence,
    # so the damaged run's *missing* one and its widened gap mean something.
    clean, clean_stats = _run(synth(hole=False), codec)

    assert len(clean) == 4, f"{codec}: synthesizer did not yield one unit/packet"
    assert [au.timestamp for au in clean] == [TS + i * GAP_SAMPLES for i in range(4)]
    assert all(au.complete for au in clean)
    assert clean_stats.packets_lost == 0

    # ── the same stream with a whole packet missing ──────────────────────────
    damaged, stats = _run(synth(hole=True), codec)

    assert stats.packets_lost == 1, f"{codec}: the hole was not even detected"
    assert len(damaged) == 3, (
        f"{codec}: expected the three survivors, unmerged — a packet-aligned "
        f"codec must not fuse across a hole any more than a fragmenting one"
    )
    assert all(au.complete for au in damaged), (
        f"{codec}: reported a unit beside a hole as damaged. Nothing about it "
        f"is — and capture_clip drops incomplete units, so this costs two "
        f"intact frames for every one that was actually lost"
    )
    stamps = [au.timestamp for au in damaged]
    assert stamps == [TS, TS + GAP_SAMPLES, TS + 3 * GAP_SAMPLES], (
        f"{codec}: the lost packet's duration left the timeline. The track now "
        f"plays back short and drifts from the video at every hole"
    )
    assert stamps[2] - stamps[1] == 2 * GAP_SAMPLES
