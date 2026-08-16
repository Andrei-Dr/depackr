# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""VP8 over RTP — RFC 7741.

Structurally the simplest video payload format depackr handles: a **payload
descriptor** of variable length, then raw VP8 bitstream. There is no in-band
parameter set to reconstruct and no aggregation mode — a frame is one or more
partitions, split across packets when it does not fit.

Which puts every trap in the descriptor's *length*::

    0 1 2 3 4 5 6 7
   +-+-+-+-+-+-+-+-+
   |X|R|N|S|R| PID | X: extended fields follow   S: start of partition
   +-+-+-+-+-+-+-+-+ PID: partition index
   |I|L|T|K| RSV   | (only when X)   I: PictureID  L: TL0PICIDX
   +-+-+-+-+-+-+-+-+                 T: TID/Y      K: KEYIDX
   |M| PictureID   | (only when I)   M: 15-bit ID follows, not 7-bit
   +-+-+-+-+-+-+-+-+
   |   PictureID   | (only when I and M)
   +-+-+-+-+-+-+-+-+
   |   TL0PICIDX   | (only when L)
   +-+-+-+-+-+-+-+-+
   |TID|Y|  KEYIDX | (only when T or K)
   +-+-+-+-+-+-+-+-+

Four optional fields, each signaled by a bit in the field before it, and one —
PictureID — whose own width is signaled by a bit inside itself. Get any of it
wrong and the frame handed to the decoder begins one or two bytes late. That
does not raise: VP8 tolerates a surprising amount of leading garbage before the
picture visibly degrades, so the symptom is a slightly wrong image rather than
an error, which is the failure mode this module is written defensively against.

**Keyframes are signaled outside the descriptor.** The inverse-keyframe flag is
bit 0 of the *first byte of the VP8 bitstream* (RFC 6386 §9.1), so it is only
readable on a packet that starts a frame — ``P == 0`` means keyframe. Reading it
from a continuation packet would classify frames from bitstream data that
happens to sit at that offset.

**VP8 reassembles**, so it takes the splice-prevention half of the loss contract
(``docs/transports.md`` §3): a frame with a hole in the middle is abandoned, not
closed up. A spliced VP8 frame stays structurally valid and decodes to the wrong
picture, which is exactly the corruption with no other symptom.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

from .access import AccessUnit
from .packet import RtpPacket
from .reassembly import FragmentReassembler
from .stats import DepackStats

#: Descriptor byte 0.
_X_BIT = 0x80        # extended control fields present
_S_BIT = 0x10        # start of a partition
_PID_MASK = 0x07     # partition index

#: Descriptor byte 1, present only when X is set.
_I_BIT = 0x80        # PictureID present
_L_BIT = 0x40        # TL0PICIDX present
_T_BIT = 0x20        # TID present
_K_BIT = 0x10        # KEYIDX present

#: Inside PictureID: the ID is 15 bits over two bytes rather than 7 over one.
_M_BIT = 0x80

#: Bit 0 of the first bitstream byte. Clear means keyframe (RFC 6386 §9.1) —
#: inverted relative to every other codec here, so it is named for what it is.
_INVERSE_KEYFRAME_BIT = 0x01


def _descriptor_length(payload: bytes) -> int | None:
    """Bytes of RFC 7741 descriptor at the head of ``payload``.

    Returns ``None`` when the descriptor is truncated — the packet claims
    fields it does not carry, so where the bitstream begins is unknowable and
    guessing would hand the decoder a frame starting at the wrong offset.
    """
    if not payload:
        return None
    if not payload[0] & _X_BIT:
        return 1
    if len(payload) < 2:
        return None

    extensions = payload[1]
    pos = 2
    if extensions & _I_BIT:
        if pos >= len(payload):
            return None
        # The M bit decides this field's own width, which is the one length
        # in the format that cannot be read from the flags byte alone.
        pos += 2 if payload[pos] & _M_BIT else 1
    if extensions & _L_BIT:
        pos += 1
    if extensions & (_T_BIT | _K_BIT):
        # TID/Y and KEYIDX share one byte, so either flag costs the same byte
        # and both together still cost only one.
        pos += 1
    return pos if pos <= len(payload) else None


def access_units_vp8(packets: Iterable[RtpPacket],
                     stats: DepackStats) -> Iterator[AccessUnit]:
    """Yield one :class:`AccessUnit` per VP8 frame.

    Args:
        packets: Ordered :class:`RtpPacket` stream from a source.
        stats: Caller-owned counters.

    Yields:
        Complete frames only. A frame is closed by the marker bit or by the
        next packet that starts one; a frame interrupted by loss is abandoned.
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
            # Truncated descriptor, or a descriptor with no bitstream after
            # it. Either way there is nothing to contribute; a unit already in
            # flight is left alone rather than being corrupted by a guess.
            # Skipped silently, as MJPEG does for a short header — there is no
            # counter for a malformed payload and inventing one here would give
            # `RtpDetail` a field only this codec ever sets.
            continue

        body = pkt.payload[header_len:]
        starts_frame = bool(pkt.payload[0] & _S_BIT) and not (
            pkt.payload[0] & _PID_MASK)

        if starts_frame:
            # A new frame arriving while one is in flight means the previous
            # frame never got its marker. Emit what is complete first — the S
            # bit is the boundary signal for senders that never set the marker
            # bit at all, which is common enough to be the primary path.
            if collecting:
                unit = flush()
                if unit is not None:
                    yield unit
            timestamp = pkt.timestamp
            # Only readable here: on a continuation this offset is bitstream.
            keyframe = not (body[0] & _INVERSE_KEYFRAME_BIT)
            frag.start(b"")
            frag.append(body, pkt.lost_before)
            collecting = True
        else:
            frag.append(body, pkt.lost_before)

        if pkt.marker and collecting:
            unit = flush()
            collecting = False
            if unit is not None:
                yield unit

    if collecting:
        unit = flush()
        if unit is not None:
            yield unit
