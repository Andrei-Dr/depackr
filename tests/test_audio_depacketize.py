"""Audio depacketization — the packet-aligned shape.

Video codecs fragment one frame across many packets, so their whole loss story
is "never splice across a hole". G.711, G.726 and Opus do the opposite: one
packet carries whole frames and nothing is ever reassembled. That makes their
contract a *different* one, not a weaker one, and these tests pin it:

* one packet in, one access unit out, carrying that packet's own timestamp;
* a lost packet leaves a **timestamp gap**, and does not make its neighbors
  look damaged — nothing about them is;
* the gap is the exact duration of what went missing, because a shortened audio
  track is the audio equivalent of a spliced NAL: plausible, playable, and
  drifting further out of sync with the video from the hole onwards.
"""
from __future__ import annotations

import pytest
from synth import make_rtp_pkt

from depackr.depacketize.codecs import iter_access_units
from depackr.depacketize.source import interleaved_source
from depackr.depacketize.stats import DepackStats

# 20 ms of 8 kHz G.711 is 160 samples, one byte each — the ptime every camera
# ships by default, and the RTP timestamp advances by the sample count.
PTIME_SAMPLES = 160
PACKET_AUDIO = ["pcm_mulaw", "pcm_alaw"]


def _stream(payloads, *, start_ts=4000, drop=None, pt=0):
    """Frame audio payloads one per packet, advancing ts by the sample count.

    Sequence numbers come from position in the *full* list, so a dropped packet
    leaves its number unused and the source sees a real gap rather than a
    renumbered stream that hides one.
    """
    return b"".join(
        make_rtp_pkt(payload=payload, seq=i + 1, pt=pt,
                     timestamp=start_ts + i * PTIME_SAMPLES, marker=0)
        for i, payload in enumerate(payloads)
        if i != drop
    )


def _run(raw, codec):
    stats = DepackStats()
    units = list(iter_access_units(interleaved_source(raw, stats=stats), codec,
                                   stats=stats))
    return units, stats


@pytest.mark.parametrize("codec", PACKET_AUDIO)
def test_one_packet_becomes_one_access_unit(codec):
    payloads = [bytes([0x55 + i]) * PTIME_SAMPLES for i in range(4)]

    units, stats = _run(_stream(payloads), codec)

    assert [u.data for u in units] == payloads
    assert [u.timestamp for u in units] == [4000, 4160, 4320, 4480]
    assert stats.access_units == 4


@pytest.mark.parametrize("codec", PACKET_AUDIO)
def test_every_audio_unit_is_a_keyframe(codec):
    """Not a convenience: G.711 has no inter-frame prediction, so any packet is
    a valid place to start decoding. `trim_to_first_keyframe` must never throw
    audio away looking for one."""
    units, _ = _run(_stream([b"\x55" * PTIME_SAMPLES] * 3), codec)

    assert units and all(u.keyframe for u in units)


@pytest.mark.parametrize("codec", PACKET_AUDIO)
def test_a_hole_leaves_a_gap_and_does_not_damage_its_neighbors(codec):
    """The packet-aligned loss contract, which is the whole point of this file.

    Marking the neighbors incomplete would be the conservative-looking choice
    and it is wrong here: `capture_clip` drops incomplete units, so a single
    lost packet would cost three frames instead of one. Nothing about the
    survivors is damaged — the boundary is unambiguous, unlike a video AU.
    """
    payloads = [bytes([0x40 + i]) * PTIME_SAMPLES for i in range(4)]

    units, stats = _run(_stream(payloads, drop=2), codec)

    assert stats.packets_lost == 1, "the hole was not even detected"
    assert len(units) == 3
    assert all(u.complete for u in units), (
        "a packet-aligned audio unit next to a hole is not damaged by it — "
        "reporting it incomplete throws away audio that arrived intact"
    )


@pytest.mark.parametrize("codec", PACKET_AUDIO)
def test_the_gap_is_exactly_the_duration_that_went_missing(codec):
    """Concatenating across the hole would play back short and drift.

    This is the assertion that makes the timestamp load-bearing: it has to come
    off the packet, never from a running sample count, or the track silently
    shortens by one ptime per lost packet.
    """
    payloads = [bytes([0x40 + i]) * PTIME_SAMPLES for i in range(4)]

    units, _ = _run(_stream(payloads, drop=2), codec)

    stamps = [u.timestamp for u in units]
    assert stamps == [4000, 4160, 4480], (
        "the missing packet's 160 samples must still occupy the timeline"
    )
    assert stamps[2] - stamps[1] == 2 * PTIME_SAMPLES


@pytest.mark.parametrize("codec", PACKET_AUDIO)
def test_an_empty_payload_yields_no_unit(codec):
    """A zero-length payload is legal RTP and carries no audio. Emitting an
    empty access unit for it would put a zero-byte packet into the muxer."""
    raw = (make_rtp_pkt(payload=b"", seq=1, pt=0, timestamp=4000)
           + make_rtp_pkt(payload=b"\x55" * PTIME_SAMPLES, seq=2, pt=0,
                          timestamp=4160))

    units, _ = _run(raw, codec)

    assert len(units) == 1
    assert units[0].timestamp == 4160
