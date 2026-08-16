# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""VP9 over RTP — ``draft-ietf-payload-vp9``.

VP8's descriptor is four optional fields; VP9's is the same idea with three
additional ways to miscount, and every one of them moves where the bitstream
begins:

* **TL0PICIDX is gated by two flags, not one.** Present when ``L`` is set *and*
  ``F`` is clear. Treating ``L`` as sufficient overshoots by a byte on every
  flexible-mode packet, and VP9 tolerates a byte of leading garbage well enough
  that the picture merely degrades.
* **P_DIFF is a loop.** Each byte's low bit announces another, to a maximum of
  three. Reading exactly one is right on the common stream and wrong on any
  that names more than one reference.
* **The scalability structure nests.** Optional per-layer resolutions, then an
  optional picture group whose every entry carries its own reference count. It
  rides on keyframes, which are exactly the packets `snap` and `clip` cannot
  afford to mis-read.

Keyframes are read from the *bitstream*, not the descriptor: the ``P`` bit
describes references and is not the frame type. `frame_type` is bit 2 of the
first byte after the descriptor, clear for a keyframe, and only meaningful on
a ``B``-flagged packet.
"""
from __future__ import annotations

import pytest
from synth import make_rtp_datagram

from depackr.depacketize import DepackStats, datagram_source
from depackr.depacketize.codecs import iter_access_units
from depackr.depacketize.vp9 import _descriptor_length

#: First bitstream byte as libvpx writes it: frame marker set, profile 0,
#: show_existing_frame clear. Bit 2 carries the frame type.
KEYFRAME_BYTE = 0x82        # frame_type = 0
INTERFRAME_BYTE = 0x86      # frame_type = 1
SHOW_EXISTING_BYTE = 0x8A   # show_existing_frame set: replays, codes nothing


def descriptor(*, start: bool = True, end: bool = False,
               picture_id: int | None = None, wide: bool = False,
               layers: tuple[int, int, int] | None = None,
               flexible: bool = False, tl0picidx: int | None = None,
               p_diffs: tuple[int, ...] = (),
               scalability: bytes = b"") -> bytes:
    """Build a VP9 payload descriptor from flags rather than canned bytes.

    Assembled from the semantics so a fixture can express "this field is
    absent", which is the axis the parser has to get right and a hard-coded
    byte string cannot vary.
    """
    first = ((0x80 if picture_id is not None else 0)
             | (0x40 if p_diffs else 0)
             | (0x20 if layers is not None else 0)
             | (0x10 if flexible else 0)
             | (0x08 if start else 0)
             | (0x04 if end else 0)
             | (0x02 if scalability else 0))
    out = bytearray([first])

    if picture_id is not None:
        if wide:
            out.append(0x80 | ((picture_id >> 8) & 0x7F))
            out.append(picture_id & 0xFF)
        else:
            out.append(picture_id & 0x7F)

    if layers is not None:
        tid, sid, dep = layers
        out.append(((tid & 0x07) << 5) | ((sid & 0x07) << 1) | (dep & 0x01))
        # The cross-field rule: the TL0PICIDX byte rides with the layer index
        # only in non-flexible mode.
        if not flexible:
            out.append((tl0picidx or 0) & 0xFF)

    for i, diff in enumerate(p_diffs):
        more = 1 if i + 1 < len(p_diffs) else 0
        out.append(((diff & 0x7F) << 1) | more)

    out += scalability
    return bytes(out)


def ss_block(*, spatial_layers: int = 1, resolutions: bool = False,
             picture_group: tuple[int, ...] = ()) -> bytes:
    """A scalability structure. ``picture_group`` gives each entry's ref count."""
    control = (((spatial_layers - 1) & 0x07) << 5)
    if resolutions:
        control |= 0x10
    if picture_group:
        control |= 0x08
    out = bytearray([control])
    if resolutions:
        for _ in range(spatial_layers):
            out += (320).to_bytes(2, "big") + (240).to_bytes(2, "big")
    if picture_group:
        out.append(len(picture_group))
        for refs in picture_group:
            out.append((refs & 0x03) << 2)
            out += bytes(refs)
    return bytes(out)


def _units(payloads, *, marker_on_last: bool = True, timestamp: int = 9000):
    """Run payloads through the real source and depacketizer.

    One timestamp for every payload by default, which is right for the
    fragmented cases these tests are mostly about. Tests that send two
    *separate* frames pass distinct timestamps themselves.
    """
    stats = DepackStats()
    datagrams = []
    for i, payload in enumerate(payloads):
        last = i == len(payloads) - 1
        datagrams.append(make_rtp_datagram(
            payload=payload, seq=1000 + i, timestamp=timestamp, pt=98,
            marker=1 if (last and marker_on_last) else 0))
    units = list(iter_access_units(
        datagram_source(datagrams, stats=stats), "vp9", stats))
    return units, stats


# ── descriptor arithmetic ────────────────────────────────────────────────────

@pytest.mark.parametrize("kwargs,expected", [
    ({}, 1),
    ({"picture_id": 5}, 2),
    ({"picture_id": 300, "wide": True}, 3),
    ({"layers": (1, 0, 0)}, 3),                       # L + TL0PICIDX
    ({"layers": (1, 0, 0), "flexible": True}, 2),     # L, no TL0PICIDX
    ({"picture_id": 5, "layers": (1, 0, 0)}, 4),
    ({"p_diffs": (4,), "flexible": True}, 2),
    ({"p_diffs": (4, 8), "flexible": True}, 3),
    ({"p_diffs": (4, 8, 12), "flexible": True}, 4),
    ({"scalability": ss_block()}, 2),
    ({"scalability": ss_block(spatial_layers=2, resolutions=True)}, 10),
])
def test_the_payload_starts_after_a_variable_length_descriptor(kwargs, expected):
    """The whole format's difficulty in one assertion: where does the
    bitstream begin. Every combination shifts it, and being wrong by one byte
    does not raise — it degrades the picture."""
    head = descriptor(**kwargs)

    assert _descriptor_length(head + b"\xff\xff") == expected
    assert len(head) == expected, "the fixture disagrees with the parser"


def test_tl0picidx_is_gated_by_the_flexible_bit_not_just_the_layer_bit():
    """The one field in either VPx format whose presence needs two flags read
    together. `L` alone is not sufficient, and assuming it is overshoots by a
    byte on every flexible-mode packet."""
    non_flexible = descriptor(layers=(1, 0, 0), tl0picidx=7)
    flexible = descriptor(layers=(1, 0, 0), flexible=True)

    assert _descriptor_length(non_flexible + b"\xff") == 3
    assert _descriptor_length(flexible + b"\xff") == 2


def test_the_p_diff_list_is_walked_not_counted():
    """Each entry's low bit chains to the next. A parser reading a fixed one
    entry is correct on the common case and silently wrong past it."""
    one = descriptor(p_diffs=(4,), flexible=True)
    three = descriptor(p_diffs=(4, 8, 12), flexible=True)

    assert _descriptor_length(one + b"\xff") == 2
    assert _descriptor_length(three + b"\xff") == 4


def test_a_fourth_p_diff_is_refused_rather_than_walked_forever():
    """Three is the format's maximum. A stream still setting N on the third
    is malformed, and continuing would read reference bytes as bitstream."""
    runaway = bytes([0x40 | 0x10 | 0x08]) + bytes([0x09, 0x09, 0x09])

    assert _descriptor_length(runaway + b"\xff") is None


def test_the_scalability_structure_walks_its_nested_picture_group():
    """Entries are variable-length: each names between zero and three
    references, one byte apiece, so the block cannot be sized from N_G alone.
    """
    head = descriptor(scalability=ss_block(picture_group=(0, 2, 1)))
    # 1 descriptor + 1 control + 1 N_G + (1+0) + (1+2) + (1+1)
    assert _descriptor_length(head + b"\xff") == 9


def test_a_truncated_descriptor_yields_nothing_rather_than_a_guess():
    """Claiming a field the packet does not carry makes the bitstream start
    unknowable, and guessing hands the decoder a frame beginning mid-field."""
    assert _descriptor_length(b"") is None
    assert _descriptor_length(bytes([0x80])) is None                  # I, no ID
    assert _descriptor_length(bytes([0x80, 0x80])) is None            # wide, cut
    assert _descriptor_length(bytes([0x02])) is None                  # V, no SS


def test_a_descriptor_with_no_bitstream_behind_it_is_skipped():
    """A well-formed descriptor and nothing else contributes no bytes; it must
    not open an access unit that never closes."""
    units, _ = _units([descriptor(start=True, end=True)])

    assert units == []


# ── keyframe classification ──────────────────────────────────────────────────

def test_the_keyframe_flag_comes_from_the_bitstream_not_the_p_bit():
    """`P` describes references, not frame type, and the two disagree: this
    packet has P clear (predicts nothing) and an inter-frame header. Reading
    the descriptor bit would call it a keyframe."""
    units, _ = _units([descriptor(start=True, end=True)
                       + bytes([INTERFRAME_BYTE]) + b"payload"])

    assert len(units) == 1
    assert units[0].keyframe is False


def test_a_keyframe_is_recognized():
    units, _ = _units([descriptor(start=True, end=True)
                       + bytes([KEYFRAME_BYTE]) + b"payload"])

    assert len(units) == 1
    assert units[0].keyframe is True


def test_show_existing_frame_is_not_a_keyframe():
    """It replays an already-decoded frame and codes nothing, so the frame-type
    bit beside it is not describing a picture in this packet. Starting a clip
    here would start it on no frame at all."""
    units, _ = _units([descriptor(start=True, end=True)
                       + bytes([SHOW_EXISTING_BYTE]) + b"payload"])

    assert len(units) == 1
    assert units[0].keyframe is False


def test_the_frame_type_is_read_only_on_a_packet_that_starts_a_frame():
    """On a continuation the same offset is ordinary bitstream. Reading it
    there classifies frames from coefficient data that happens to sit there."""
    units, _ = _units([
        descriptor(start=True) + bytes([KEYFRAME_BYTE]) + b"head",
        # This byte would read as an inter frame if it were consulted.
        descriptor(start=False, end=True) + bytes([INTERFRAME_BYTE]) + b"tail",
    ])

    assert len(units) == 1
    assert units[0].keyframe is True, (
        "the continuation packet's first byte overrode the frame's own type"
    )


# ── framing ──────────────────────────────────────────────────────────────────

def test_a_frame_spanning_three_packets_reassembles_in_order():
    units, _ = _units([
        descriptor(start=True) + bytes([KEYFRAME_BYTE]) + b"aaa",
        descriptor(start=False) + b"bbb",
        descriptor(start=False, end=True) + b"ccc",
    ])

    assert len(units) == 1
    assert units[0].data == bytes([KEYFRAME_BYTE]) + b"aaabbbccc"


def test_the_e_flag_closes_a_frame_without_the_marker_bit():
    """`E` is the format's own end-of-frame signal, and senders exist that set
    it while leaving the marker alone."""
    units, _ = _units([
        descriptor(start=True) + bytes([KEYFRAME_BYTE]) + b"aaa",
        descriptor(start=False, end=True) + b"bbb",
    ], marker_on_last=False)

    assert len(units) == 1
    assert units[0].data.endswith(b"bbb")


def test_the_marker_bit_closes_a_frame_without_the_e_flag():
    """And the converse sender: marker set, `E` never used."""
    units, _ = _units([
        descriptor(start=True) + bytes([KEYFRAME_BYTE]) + b"aaa",
        descriptor(start=False) + b"bbb",
    ])

    assert len(units) == 1
    assert units[0].data.endswith(b"bbb")


def test_a_new_b_flag_closes_the_frame_still_in_flight():
    """Neither signal arrived for the first frame. The next `B` is the only
    evidence it ended, and dropping it would fuse two frames into one."""
    units, _ = _units([
        descriptor(start=True) + bytes([KEYFRAME_BYTE]) + b"one",
        descriptor(start=True) + bytes([INTERFRAME_BYTE]) + b"two",
    ], marker_on_last=False)

    assert len(units) == 2
    assert units[0].data.endswith(b"one")
    assert units[1].data.endswith(b"two")
    assert [u.keyframe for u in units] == [True, False]


def test_two_complete_frames_are_two_units():
    units, _ = _units([
        descriptor(start=True, end=True) + bytes([KEYFRAME_BYTE]) + b"one",
        descriptor(start=True, end=True) + bytes([INTERFRAME_BYTE]) + b"two",
    ])

    assert len(units) == 2
    assert [u.keyframe for u in units] == [True, False]


# ── the oracle: a real libvpx stream, packetized and recovered ───────────────

def _libvpx_frames(count: int = 20):
    """Real VP9 frames from libvpx, with libvpx's own keyframe verdict.

    An external reading of the format. Hand-built fixtures share this parser's
    interpretation of the spec, so they cannot catch a misreading of it —
    only a stream produced by an encoder that never saw this code can.
    """
    av = pytest.importorskip("av")
    import io

    buf = io.BytesIO()
    with av.open(buf, "w", format="webm") as out:
        stream = out.add_stream("libvpx-vp9", rate=25)
        stream.width, stream.height = 320, 240
        stream.pix_fmt = "yuv420p"
        stream.codec_context.options = {"g": "5", "cpu-used": "8",
                                        "deadline": "realtime"}
        for i in range(count):
            frame = av.VideoFrame(320, 240, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes([(i * 23) % 251]) * plane.buffer_size)
            frame.pts = i
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))

    buf.seek(0)
    frames = []
    with av.open(buf, "r", format="webm") as demux:
        for packet in demux.demux(demux.streams.video[0]):
            data = bytes(packet)
            if data:
                frames.append((data, packet.is_keyframe))
    return frames


def _packetize(frame: bytes, *, mtu: int = 1100, picture_id: int = 0):
    """Split one frame into RTP payloads with full-width descriptors.

    Deliberately exercises the *widest* descriptor available in non-flexible
    mode — 15-bit PictureID, layer indices, and therefore TL0PICIDX — so the
    oracle covers the multi-byte path rather than the one-byte minimum a
    simple packetizer would emit.
    """
    chunks = [frame[i:i + mtu] for i in range(0, len(frame), mtu)] or [b""]
    out = []
    for i, chunk in enumerate(chunks):
        out.append(descriptor(start=i == 0, end=i == len(chunks) - 1,
                              picture_id=picture_id, wide=True,
                              layers=(0, 0, 0), tl0picidx=picture_id & 0xFF)
                   + chunk)
    return out


def test_real_libvpx_frames_survive_a_packetize_depacketize_round_trip():
    """The oracle. Byte-identical recovery of frames this code never encoded,
    through the widest non-flexible descriptor the format allows."""
    frames = _libvpx_frames()
    assert len(frames) >= 10, "fixture produced too few frames to be meaningful"

    payloads = []
    for n, (data, _) in enumerate(frames):
        payloads.extend(_packetize(data, picture_id=n))

    stats = DepackStats()
    datagrams = [
        make_rtp_datagram(payload=p, seq=2000 + i, timestamp=9000, pt=98,
                          marker=0)
        for i, p in enumerate(payloads)
    ]
    units = list(iter_access_units(
        datagram_source(datagrams, stats=stats), "vp9", stats))

    assert len(units) == len(frames), (
        f"recovered {len(units)} frames from {len(frames)} packetized"
    )
    for i, (unit, (original, _)) in enumerate(zip(units, frames, strict=True)):
        assert unit.data == original, f"frame {i} did not survive the round trip"


def test_the_keyframe_flags_agree_with_libvpx():
    """depackr's frame-type reading against the encoder's own verdict.

    The check that cannot be faked by a self-consistent fixture: libvpx says
    which frames are keyframes, and the bit this parser reads has to agree on
    every one of them.
    """
    frames = _libvpx_frames()
    payloads = []
    for n, (data, _) in enumerate(frames):
        payloads.extend(_packetize(data, picture_id=n))

    stats = DepackStats()
    datagrams = [
        make_rtp_datagram(payload=p, seq=3000 + i, timestamp=9000, pt=98,
                          marker=0)
        for i, p in enumerate(payloads)
    ]
    units = list(iter_access_units(
        datagram_source(datagrams, stats=stats), "vp9", stats))

    expected = [kf for _, kf in frames]
    assert [u.keyframe for u in units] == expected
    assert any(expected), "fixture contains no keyframe — the check is vacuous"
    assert not all(expected), "fixture is all keyframes — the check is vacuous"


def test_the_recovered_frames_decode():
    """Byte-identical is necessary, not sufficient — this proves the bytes are
    a decodable stream and not merely a faithful copy of the wrong thing."""
    av = pytest.importorskip("av")

    frames = _libvpx_frames()
    payloads = []
    for n, (data, _) in enumerate(frames):
        payloads.extend(_packetize(data, picture_id=n))

    stats = DepackStats()
    datagrams = [
        make_rtp_datagram(payload=p, seq=4000 + i, timestamp=9000, pt=98,
                          marker=0)
        for i, p in enumerate(payloads)
    ]
    units = list(iter_access_units(
        datagram_source(datagrams, stats=stats), "vp9", stats))

    ctx = av.CodecContext.create("vp9", "r")
    decoded = 0
    for unit in units:
        for packet in ctx.parse(unit.data):
            decoded += len(ctx.decode(packet))

    assert decoded > 0, "no recovered frame decoded"


# ── loss ─────────────────────────────────────────────────────────────────────

def test_a_frame_interrupted_by_loss_is_abandoned_not_spliced():
    """VP9 reassembles, so it takes the splice-prevention contract: a hole in
    the middle of a frame discards it rather than joining the ends, because
    the joined result stays structurally valid and decodes to a wrong picture.
    """
    stats = DepackStats()
    datagrams = [
        make_rtp_datagram(payload=descriptor(start=True)
                          + bytes([KEYFRAME_BYTE]) + b"aaa",
                          seq=10, timestamp=9000, pt=98),
        # seq 11 lost
        make_rtp_datagram(payload=descriptor(start=False, end=True) + b"ccc",
                          seq=12, timestamp=9000, pt=98, marker=1),
    ]
    units = list(iter_access_units(
        datagram_source(datagrams, stats=stats), "vp9", stats))

    assert units == []
    assert stats.packets_lost == 1
