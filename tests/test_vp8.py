# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""VP8 over RTP — RFC 7741.

A simpler payload format than H.264's, with its traps in different places. The
payload is a *descriptor* of variable length followed by raw VP8 bitstream, and
almost everything that can go wrong is a length miscalculation: the descriptor's
size depends on four optional fields whose presence is signaled by bits inside
the fields that precede them, and PictureID is the one that changes width.

What the format actually gives us, and what each is used for:

* **S bit + PartID** — the start of a partition. ``S=1, PartID=0`` is the first
  packet of a frame, which is the only frame-boundary signal that does not
  depend on the marker bit arriving.
* **M bit inside PictureID** — the extension whose *own* length is variable:
  clear means 7-bit ID in one byte, set means 15-bit in two. Reading it as
  fixed-width slides every subsequent byte, and the result is a payload that
  still decodes to *something* for a while, which is the failure worth pinning.
* **P bit in the first payload byte** — inverse keyframe flag, and it lives in
  the VP8 bitstream rather than in the descriptor. `P=0` is a keyframe. Getting
  the sense backwards makes every frame look like a keyframe, and `clip` would
  happily start on an inter frame that decodes to garbage.

Frames are reassembled through :class:`FragmentReassembler` — VP8 splits a frame
across packets, so it takes the splice-prevention contract rather than the
packet-aligned one.
"""
from __future__ import annotations

import pytest
from synth import make_rtp_datagram

from depackr.depacketize import DepackStats, datagram_source
from depackr.depacketize.codecs import iter_access_units

# A VP8 keyframe's first payload byte has P (bit 0) clear; an inter frame sets
# it. The remaining bits are frame-header fields the depacketizer does not read.
KEYFRAME_BYTE = 0x10        # P=0
INTERFRAME_BYTE = 0x11      # P=1


def descriptor(*, start: bool = True, part_id: int = 0,
               picture_id: int | None = None, wide: bool = False,
               tl0picidx: int | None = None, tid: int | None = None,
               keyidx: int | None = None) -> bytes:
    """Build an RFC 7741 payload descriptor.

    Deliberately assembled from the flags rather than from canned byte strings:
    a fixture that hard-codes the bytes cannot express "this optional field is
    absent", which is exactly the axis the parser has to get right.
    """
    extended = any(v is not None for v in (picture_id, tl0picidx, tid, keyidx))
    first = (0x80 if extended else 0) | (0x10 if start else 0) | (part_id & 0x07)
    out = bytearray([first])
    if not extended:
        return bytes(out)

    x = ((0x80 if picture_id is not None else 0)
         | (0x40 if tl0picidx is not None else 0)
         | (0x20 if tid is not None else 0)
         | (0x10 if keyidx is not None else 0))
    out.append(x)
    if picture_id is not None:
        if wide:
            out.append(0x80 | ((picture_id >> 8) & 0x7F))
            out.append(picture_id & 0xFF)
        else:
            out.append(picture_id & 0x7F)
    if tl0picidx is not None:
        out.append(tl0picidx & 0xFF)
    if tid is not None or keyidx is not None:
        # TID/Y share a byte with KEYIDX when both are present.
        byte = ((tid or 0) & 0x03) << 6
        byte |= (keyidx or 0) & 0x1F
        out.append(byte)
    return bytes(out)


def packet(payload: bytes, *, seq: int, ts: int = 0, marker: int = 0,
           **desc) -> bytes:
    return make_rtp_datagram(seq=seq, timestamp=ts, marker=marker, pt=96,
                             payload=descriptor(**desc) + payload)


def units(datagrams, stats=None):
    stats = stats or DepackStats()
    return list(iter_access_units(datagram_source(datagrams, stats=stats),
                                  "vp8", stats)), stats


# ── The descriptor, field by field ───────────────────────────────────────────

def test_a_minimal_descriptor_is_one_byte():
    """No X bit: the descriptor is a single byte and the frame starts at 1."""
    got, _ = units([packet(bytes([KEYFRAME_BYTE, 0xAA]), seq=1, marker=1)])

    assert len(got) == 1
    assert got[0].data == bytes([KEYFRAME_BYTE, 0xAA])


@pytest.mark.parametrize("kwargs,size", [
    ({}, 1),
    ({"picture_id": 5}, 3),                       # X + I + 7-bit
    ({"picture_id": 300, "wide": True}, 4),       # X + I + 15-bit
    ({"tl0picidx": 7}, 3),                        # X + L
    ({"tid": 1}, 3),                              # X + T
    ({"picture_id": 5, "tl0picidx": 7, "tid": 1, "keyidx": 2}, 5),
])
def test_the_payload_starts_after_a_variable_length_descriptor(kwargs, size):
    """Every optional field shifts where the bitstream begins.

    An off-by-one here does not raise — it hands the decoder a frame whose
    first byte is a descriptor byte, so the assertion is on the *bytes* rather
    than on a unit merely existing.
    """
    body = bytes([KEYFRAME_BYTE, 0xDE, 0xAD, 0xBE, 0xEF])
    desc = descriptor(**kwargs)
    assert len(desc) == size, "fixture disagrees with itself"

    got, _ = units([packet(body, seq=1, marker=1, **kwargs)])

    assert len(got) == 1
    assert got[0].data == body, "payload sliced at the wrong offset"


def test_a_wide_picture_id_is_two_bytes_not_one():
    """The M bit inside PictureID is the one extension whose own length varies.

    Reading it as 7-bit when it is 15-bit leaves one descriptor byte at the
    head of the frame — which still decodes for a while, so nothing downstream
    complains.
    """
    body = bytes([KEYFRAME_BYTE, 0x11, 0x22])

    got, _ = units([packet(body, seq=1, marker=1, picture_id=300, wide=True)])

    assert got[0].data == body


# ── Keyframes ────────────────────────────────────────────────────────────────

def test_p_bit_clear_is_a_keyframe():
    got, _ = units([packet(bytes([KEYFRAME_BYTE, 0x00]), seq=1, marker=1)])

    assert got[0].keyframe is True


def test_p_bit_set_is_not_a_keyframe():
    """The sense is inverted relative to every other codec here. Backwards,
    every frame looks like a keyframe and `clip` starts on an inter frame."""
    got, _ = units([packet(bytes([INTERFRAME_BYTE, 0x00]), seq=1, marker=1)])

    assert got[0].keyframe is False


def test_the_keyframe_flag_comes_from_the_first_partition_only():
    """A continuation packet's first byte is bitstream, not a frame header.
    Reading P from it would classify frames at random."""
    first = packet(bytes([INTERFRAME_BYTE, 0x01]), seq=1)
    # A continuation whose first payload byte would read as P=0 if misparsed.
    cont = packet(bytes([KEYFRAME_BYTE, 0x02]), seq=2, marker=1, start=False,
                  part_id=1)

    got, _ = units([first, cont])

    assert len(got) == 1
    assert got[0].keyframe is False


# ── Fragmentation ────────────────────────────────────────────────────────────

def test_a_frame_split_across_packets_is_rejoined():
    got, _ = units([
        packet(b"\x10AAA", seq=1),
        packet(b"BBB", seq=2, start=False, part_id=1),
        packet(b"CCC", seq=3, marker=1, start=False, part_id=1),
    ])

    assert len(got) == 1
    assert got[0].data == b"\x10AAABBBCCC"
    assert got[0].complete is True


def test_a_new_frame_starts_on_s_bit_even_without_a_marker():
    """Some senders never set the marker bit. `S=1, PartID=0` is the other
    boundary signal, and it has to be sufficient on its own."""
    got, _ = units([
        packet(b"\x10one", seq=1, ts=0),
        packet(b"\x10two", seq=2, ts=3000),
    ])

    assert [u.data for u in got] == [b"\x10one", b"\x10two"]


def test_a_frame_interrupted_by_loss_is_abandoned_not_spliced():
    """VP8 reassembles, so it takes the splice-prevention contract: a frame
    with a hole in the middle is dropped rather than closed up. A spliced VP8
    frame is structurally valid and decodes to the wrong picture."""
    got, stats = units([
        packet(b"\x10AAA", seq=1),
        # seq 2 lost
        packet(b"CCC", seq=3, marker=1, start=False, part_id=1),
        packet(b"\x10next", seq=4, ts=3000, marker=1),
    ])

    assert [u.data for u in got] == [b"\x10next"]
    # `packets_lost` is the internal counter; `RtpDetail.packets_missing` is
    # the name it is published under.
    assert stats.packets_lost == 1
    assert stats.fragments_dropped_on_loss == 1


def test_a_continuation_with_no_start_is_dropped():
    """Joining mid-frame: the reassembler never saw a start bit, so the
    fragments belong to a frame whose head is gone."""
    got, _ = units([
        packet(b"orphan", seq=1, start=False, part_id=1),
        packet(b"more", seq=2, marker=1, start=False, part_id=1),
        packet(b"\x10real", seq=3, ts=3000, marker=1),
    ])

    assert [u.data for u in got] == [b"\x10real"]


# ── Degenerate input ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("payload", [
    b"",                      # descriptor only, no bitstream
    b"\x80",                  # X set, truncated before the extension byte
    b"\x80\x80",              # I set, truncated before PictureID
    b"\x80\x80\x80",          # M set, truncated mid 15-bit PictureID
])
def test_a_truncated_descriptor_is_skipped_not_crashed(payload):
    """Whatever the wire delivers has to be survivable — the depacketizer runs
    on the caller's thread but a raise here aborts the whole capture."""
    got, _ = units([
        make_rtp_datagram(seq=1, pt=96, payload=payload, marker=1),
        packet(b"\x10good", seq=2, ts=3000, marker=1),
    ])

    assert [u.data for u in got] == [b"\x10good"]


def test_timestamps_are_carried_through():
    got, _ = units([
        packet(b"\x10a", seq=1, ts=1000, marker=1),
        packet(b"\x10b", seq=2, ts=4000, marker=1),
    ])

    assert [u.timestamp for u in got] == [1000, 4000]


# ── Against a real encoder, not our own reading of the RFC ───────────────────

def _libvpx_frames(tmp_path, count_hint: int = 20):
    """Encode with libvpx and return [(frame_bytes, is_keyframe), ...]."""
    import subprocess

    av = pytest.importorskip("av")
    src = tmp_path / "src.webm"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
             "-i", "testsrc2=size=320x240:rate=10", "-t", "2",
             "-c:v", "libvpx", "-b:v", "300k", "-g", "10",
             "-pix_fmt", "yuv420p", str(src)],
            check=True, capture_output=True)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"libvpx encode unavailable: {exc}")

    frames = []
    with av.open(str(src)) as container:
        stream = container.streams.video[0]
        for pkt in container.demux(stream):
            if pkt.dts is None or not bytes(pkt):
                continue
            frames.append((bytes(pkt), pkt.is_keyframe))
    return frames


def _packetize(frames, mtu: int = 1100):
    """RFC 7741 with a 15-bit PictureID, fragmenting anything over the MTU.

    The wide PictureID is deliberate: it puts the four-byte descriptor on every
    packet, so the round trip exercises the variable-length path rather than
    the one-byte one the hand-written fixtures mostly use.
    """
    datagrams, seq = [], 1
    for idx, (frame, _) in enumerate(frames):
        chunks = [frame[i:i + mtu] for i in range(0, len(frame), mtu)] or [b""]
        for n, chunk in enumerate(chunks):
            desc = bytes([0x80 | (0x10 if n == 0 else 0) | (0 if n == 0 else 1),
                          0x80,
                          0x80 | ((idx >> 8) & 0x7F),
                          idx & 0xFF])
            datagrams.append(make_rtp_datagram(
                seq=seq, timestamp=idx * 9000, pt=96,
                marker=1 if n == len(chunks) - 1 else 0,
                payload=desc + chunk))
            seq += 1
    return datagrams


def test_a_real_libvpx_stream_survives_the_round_trip(tmp_path):
    """The oracle that does not share the parser's assumptions.

    Everything above is built from the same reading of RFC 7741 that the
    parser uses, so a misreading would be consistent on both sides and pass.
    This packetizes what libvpx actually produced and requires the frames back
    byte-for-byte, with the keyframe flags libvpx assigned.
    """
    frames = _libvpx_frames(tmp_path)
    assert len(frames) > 1 and any(k for _, k in frames), "bad fixture"

    got, _ = units(_packetize(frames))

    assert len(got) == len(frames)
    assert [u.data for u in got] == [f for f, _ in frames], \
        "frames did not survive packetize -> depacketize byte-for-byte"
    assert [u.keyframe for u in got] == [k for _, k in frames], \
        "keyframe flags disagree with libvpx"


def test_the_round_tripped_frames_decode(tmp_path):
    """Byte-equality could still be a shared misreading if the packetizer and
    the depacketizer were both wrong in the same direction. A decoder is the
    check that cannot be."""
    av = pytest.importorskip("av")
    frames = _libvpx_frames(tmp_path)

    got, _ = units(_packetize(frames))

    decoder = av.CodecContext.create("vp8", "r")
    pictures = sum(len(decoder.decode(av.Packet(u.data))) for u in got)
    assert pictures == len(frames), \
        f"decoded {pictures} pictures from {len(frames)} frames"
