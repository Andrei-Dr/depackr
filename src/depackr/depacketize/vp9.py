# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""VP9 over RTP — ``draft-ietf-payload-vp9``.

VP8's descriptor has four optional fields; VP9's has the same idea taken
considerably further, and one field whose length depends on a *different*
field's flag::

    0 1 2 3 4 5 6 7
   +-+-+-+-+-+-+-+-+
   |I|P|L|F|B|E|V|Z| I: PictureID present   B: start of frame
   +-+-+-+-+-+-+-+-+ P: inter-picture pred  E: end of frame
   |M| PictureID   | L: layer indices       V: scalability structure
   +-+-+-+-+-+-+-+-+ F: flexible mode       Z: not a base-layer reference
   |   PictureID   | (only when I and M)
   +-+-+-+-+-+-+-+-+
   |T|U| S |D|     | (only when L)  T: temporal id  S: spatial id
   +-+-+-+-+-+-+-+-+                D: inter-layer dependency
   |   TL0PICIDX   | (only when L and NOT F)   <-- the cross-field length
   +-+-+-+-+-+-+-+-+
   |P_DIFF     |N|  (only when P and F, up to 3 times)
   +-+-+-+-+-+-+-+-+
   | SS fields ... | (only when V)
   +-+-+-+-+-+-+-+-+

Three things make this harder than VP8, and each is a place to get the
bitstream start wrong by a byte or two:

* **TL0PICIDX is present only when ``L`` is set and ``F`` is clear.** The byte
  is governed by one flag and gated by another, which is the only field in
  either format whose presence needs two bits read together. Treating ``L`` as
  sufficient overshoots by a byte on every flexible-mode packet.
* **The P_DIFF list is a loop, not a field.** In flexible mode with ``P`` set,
  reference diffs continue while each byte's low bit says another follows, up
  to three. A parser that reads exactly one is wrong on any stream using more.
* **The scalability structure is nested and variable.** ``N_S`` spatial layers,
  optional resolutions, and an optional picture group whose every entry has its
  own reference count. It appears on keyframes, so getting it wrong breaks
  precisely the packets ``clip`` and ``snap`` must not mis-read.

**Keyframes are not signaled in the descriptor.** The ``P`` bit means
inter-picture *prediction is used*, which is close enough to invite the
mistake: it describes the frame's references, and its absence on a packet
means only that this packet's frame does not predict. The authoritative flag
is ``frame_type`` in the uncompressed header — bit 2 of the first payload byte
after the descriptor, clear for a keyframe — read only on a ``B``-flagged
packet, since on a continuation that offset is ordinary bitstream. The
descriptor's ``P`` bit is used as a cross-check and never as the answer.

**VP9 reassembles**, so it takes the splice-prevention half of the loss
contract (``docs/transports.md`` §3), for the same reason VP8 does: a spliced
frame stays structurally valid and decodes to the wrong picture.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

from .access import AccessUnit
from .packet import RtpPacket
from .reassembly import FragmentReassembler
from .stats import DepackStats

#: Descriptor byte 0.
_I_BIT = 0x80        # PictureID present
_P_BIT = 0x40        # inter-picture predicted frame
_L_BIT = 0x20        # layer indices present
_F_BIT = 0x10        # flexible mode
_B_BIT = 0x08        # start of a frame
_E_BIT = 0x04        # end of a frame
_V_BIT = 0x02        # scalability structure present

#: Inside PictureID: 15 bits over two bytes rather than 7 over one.
_M_BIT = 0x80

#: Low bit of a P_DIFF byte — another reference diff follows.
_N_BIT = 0x01

#: RFC 9628 §4.2 caps the reference list at three entries. A malformed stream
#: that keeps setting N must not spin.
_MAX_P_DIFF = 3

#: Uncompressed header, VP9 spec §6.2: after the 2-bit frame marker and two
#: profile bits (plus a reserved bit at profile 3), `show_existing_frame` then
#: `frame_type`. For profiles 0-2 that lands frame_type at bit 2 of byte 0,
#: counting from the MSB, and it is clear for a keyframe.
_SHOW_EXISTING_BIT = 0x08
_FRAME_TYPE_BIT = 0x04


def _descriptor_length(payload: bytes) -> int | None:
    """Bytes of VP9 payload descriptor at the head of ``payload``.

    Returns ``None`` when the descriptor is truncated or self-inconsistent:
    the packet claims fields it does not carry, so where the bitstream starts
    is unknowable and a guess hands the decoder a frame beginning mid-field.
    """
    if not payload:
        return None

    first = payload[0]
    pos = 1

    if first & _I_BIT:
        if pos >= len(payload):
            return None
        # Same trick as VP8: this field's own width is announced inside it.
        pos += 2 if payload[pos] & _M_BIT else 1

    if first & _L_BIT:
        pos += 1                       # T/U/S/D
        # TL0PICIDX rides along ONLY in non-flexible mode. Reading it whenever
        # L is set overshoots by one byte on every flexible-mode packet, and
        # VP9 tolerates a byte of leading garbage well enough that the symptom
        # is a subtly wrong picture rather than a decode error.
        if not first & _F_BIT:
            pos += 1

    if (first & _P_BIT) and (first & _F_BIT):
        # A loop, not a field: each P_DIFF byte's low bit says whether another
        # follows, to a maximum of three. A fourth is unrepresentable, so a
        # stream still asking for one is malformed rather than merely long —
        # refused, because continuing would read reference bytes as bitstream.
        more = True
        for _ in range(_MAX_P_DIFF):
            if pos >= len(payload):
                return None
            more = bool(payload[pos] & _N_BIT)
            pos += 1
            if not more:
                break
        if more:
            return None

    if first & _V_BIT:
        consumed = _scalability_structure_length(payload, pos)
        if consumed is None:
            return None
        pos = consumed

    return pos if pos <= len(payload) else None


def _scalability_structure_length(payload: bytes, pos: int) -> int | None:
    """End offset of the SS block that starts at ``pos``.

    Layout (draft §4.2.1): a control byte carrying ``N_S`` (spatial layer
    count minus one), ``Y`` (resolutions present) and ``G`` (picture group
    present), then optionally 4 bytes of width/height per spatial layer, then
    optionally a picture group whose entries are each a byte plus one byte per
    reference it names.
    """
    if pos >= len(payload):
        return None
    control = payload[pos]
    pos += 1

    n_s = (control >> 5) & 0x07          # spatial layers, minus one
    resolutions = bool(control & 0x10)   # Y
    picture_group = bool(control & 0x08)  # G

    if resolutions:
        pos += 4 * (n_s + 1)             # width + height, 2 bytes each
        if pos > len(payload):
            return None

    if picture_group:
        if pos >= len(payload):
            return None
        n_g = payload[pos]
        pos += 1
        for _ in range(n_g):
            if pos >= len(payload):
                return None
            # Each entry: T/U/R/- byte, then R reference diffs of one byte.
            refs = (payload[pos] >> 2) & 0x03
            pos += 1 + refs
            if pos > len(payload):
                return None

    return pos if pos <= len(payload) else None


def _is_keyframe(body: bytes) -> bool:
    """Read ``frame_type`` out of the VP9 uncompressed header.

    Only meaningful on a packet that starts a frame. ``show_existing_frame``
    set means the packet carries no coded frame at all — it replays one
    already decoded — so it is not a keyframe whatever the following bit says.
    """
    if not body:
        return False
    if body[0] & _SHOW_EXISTING_BIT:
        return False
    return not (body[0] & _FRAME_TYPE_BIT)


def access_units_vp9(packets: Iterable[RtpPacket],
                     stats: DepackStats) -> Iterator[AccessUnit]:
    """Yield one :class:`AccessUnit` per VP9 frame.

    Args:
        packets: Ordered :class:`RtpPacket` stream from a source.
        stats: Caller-owned counters.

    Yields:
        Complete frames only. A frame is closed by its ``E`` flag, by the
        marker bit, or by the next packet that starts one; a frame interrupted
        by loss is abandoned rather than spliced.
    """
    frag = FragmentReassembler(stats)
    timestamp = 0
    keyframe = False
    collecting = False

    def flush() -> AccessUnit | None:
        data = frag.finish()
        if not data:
            return None
        stats.access_units += 1
        return AccessUnit(timestamp=timestamp, data=data,
                          keyframe=keyframe, complete=True)

    for pkt in packets:
        header_len = _descriptor_length(pkt.payload)
        if header_len is None or header_len >= len(pkt.payload):
            # Truncated descriptor, or one with no bitstream behind it. A unit
            # already in flight is left alone rather than corrupted by a guess.
            # Skipped silently, as VP8 and MJPEG do — there is no counter for a
            # malformed payload and adding one here would give `RtpDetail` a
            # field only these codecs ever set.
            continue

        body = pkt.payload[header_len:]

        if pkt.payload[0] & _B_BIT:
            # A new frame while one is in flight means the previous never got
            # its E flag or marker. Emit what is complete first.
            if collecting:
                unit = flush()
                if unit is not None:
                    yield unit
            timestamp = pkt.timestamp
            keyframe = _is_keyframe(body)
            frag.start(b"")
            frag.append(body, pkt.lost_before)
            collecting = True
        else:
            frag.append(body, pkt.lost_before)

        # E is the format's own end-of-frame signal and is preferred; the
        # marker bit is the fallback for senders that set one and not the
        # other, which both exist.
        if collecting and (pkt.payload[0] & _E_BIT or pkt.marker):
            unit = flush()
            collecting = False
            if unit is not None:
                yield unit

    if collecting:
        unit = flush()
        if unit is not None:
            yield unit
