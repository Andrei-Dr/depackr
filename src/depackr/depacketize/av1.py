# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""AV1 over RTP — the AOMedia RTP Payload Specification.

The odd one out in this tree. VP8 and VP9 put a *descriptor* in front of an
opaque bitstream; AV1 puts a one-byte **aggregation header** in front of a list
of OBUs, and the depacketizer has to understand the OBU framing itself — not
just skip past a header to find where the payload starts::

    0 1 2 3 4 5 6 7
   +-+-+-+-+-+-+-+-+
   |Z|Y| W |N|-|-|-|  Z: first element continues an OBU from the last packet
   +-+-+-+-+-+-+-+-+  Y: last element continues into the next packet
                      W: element count, or 0 meaning "all length-prefixed"
                      N: this is the first packet of a coded video sequence

Then ``W`` elements, each a LEB128 length followed by that many bytes — except
the last, which omits its length when ``W`` is non-zero and simply runs to the
end of the packet.

Three things are genuinely different here:

* **Fragmentation is not a bit on a fixed header, it is ``Z``/``Y`` on a list.**
  A packet can simultaneously finish one OBU, carry two whole ones, and start a
  third. VP8's "S bit" model has no equivalent — the unit of fragmentation is
  the element, not the packet.
* **LEB128 is variable-length and unvalidated by the format.** Each byte
  contributes seven bits and the high bit chains. A length that runs off the
  end of the packet, or one padded past the eight bytes a 64-bit value can
  occupy, is malformed rather than merely large — and reading it as though it
  were fine walks the parser into the next OBU's payload.
* **The OBUs on the wire are not the OBUs a decoder wants.** RTP strips the
  ``obu_size`` field (``has_size_field`` clear) because the element length
  already carries it. A decoder fed those bytes cannot find the next OBU, so
  reassembly has to *re-insert* the size field it was sent without. This is the
  step with no analogue anywhere else in this tree, and skipping it produces a
  bitstream that looks plausible and decodes to nothing.

**Keyframes are structural, not a flag.** A temporal unit that carries a
sequence-header OBU (type 1) begins a coded video sequence; every other unit
does not. Verified against libsvtav1 across a full stream — the agreement is
exact, and unlike VP8's inverted P bit or VP9's frame-type offset there is no
bit position to get wrong. The ``N`` bit says the same thing and is *not* used
as the answer: it describes the packet, so a temporal unit whose first packet
was lost would lose the signal with it, where the sequence header travels with
the data that needs it.

**AV1 reassembles**, so it takes the splice-prevention half of the loss
contract (``docs/transports.md`` §3).
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

from .access import AccessUnit
from .packet import RtpPacket
from .reassembly import FragmentReassembler
from .stats import DepackStats

#: Aggregation header bits.
_Z_BIT = 0x80        # first element continues an OBU from the previous packet
_Y_BIT = 0x40        # last element continues into the next packet
_W_MASK = 0x30       # element count, 0 = every element is length-prefixed
_W_SHIFT = 4
_N_BIT = 0x08        # first packet of a coded video sequence

#: OBU header bits.
_OBU_TYPE_MASK = 0x78
_OBU_TYPE_SHIFT = 3
_OBU_EXTENSION_BIT = 0x04
_OBU_HAS_SIZE_BIT = 0x02

#: A sequence header starts a coded video sequence — the keyframe signal.
_OBU_SEQUENCE_HEADER = 1

#: A temporal delimiter with its size field present and a zero-length body.
#: The payload format **strips these before transmission** (§5: the sender
#: must not send them), because RTP timestamps already delimit temporal
#: units. A low-overhead bitstream has no such outer framing, so one must be
#: synthesized at the head of every unit — without it neither libav nor PyAV
#: can find a temporal-unit boundary and the whole stream fails to parse,
#: despite every OBU inside it being byte-perfect.
_TEMPORAL_DELIMITER = bytes([0x12, 0x00])

#: A LEB128 value wider than this cannot be a real OBU length — 8 bytes is the
#: most the specification permits, and a longer run is a malformed stream
#: rather than a big frame.
_MAX_LEB128_BYTES = 8


def _read_leb128(data: bytes, pos: int) -> tuple[int, int] | None:
    """Read a LEB128 at ``pos``. Returns ``(value, next_pos)`` or ``None``.

    ``None`` for a truncated or over-long encoding. Both are malformed, and
    both have the same consequence if waved through: the length is wrong, so
    the parser resumes inside another OBU's payload.
    """
    value = 0
    for i in range(_MAX_LEB128_BYTES):
        if pos + i >= len(data):
            return None
        byte = data[pos + i]
        value |= (byte & 0x7F) << (i * 7)
        if not byte & 0x80:
            return value, pos + i + 1
    return None


def _encode_leb128(value: int) -> bytes:
    """LEB128-encode ``value`` — used to restore a stripped ``obu_size``."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _split_elements(payload: bytes) -> list[bytes] | None:
    """The OBU elements carried by one packet, in order.

    Returns ``None`` when the aggregation header and the payload disagree —
    a length that overruns the packet, or fewer elements present than ``W``
    promised. Guessing past either reads one OBU's payload as another's
    header.
    """
    if not payload:
        return None

    count = (payload[0] & _W_MASK) >> _W_SHIFT
    pos = 1
    elements: list[bytes] = []

    while pos < len(payload):
        # With W set, the final element omits its length and runs to the end
        # of the packet. With W zero, every element carries one.
        if count and len(elements) == count - 1:
            elements.append(payload[pos:])
            return elements

        read = _read_leb128(payload, pos)
        if read is None:
            return None
        length, pos = read
        if pos + length > len(payload):
            return None
        elements.append(payload[pos:pos + length])
        pos += length

    # W promised more elements than the packet held.
    if count and len(elements) != count:
        return None
    return elements or None


def _restore_size_field(obu: bytes) -> bytes | None:
    """Put back the ``obu_size`` field RTP strips, so a decoder can parse it.

    The payload format clears ``has_size_field`` because the element length
    already delimits the OBU. An annex-B/low-overhead bitstream has no such
    outer framing, so without this the decoder cannot find where one OBU ends
    and the next begins — and the result is a stream that looks well-formed
    and yields no frames.
    """
    if not obu:
        return None

    header = obu[0]
    header_len = 2 if header & _OBU_EXTENSION_BIT else 1
    if len(obu) < header_len:
        return None

    if header & _OBU_HAS_SIZE_BIT:
        return obu                      # already carries one; leave it alone

    body = obu[header_len:]
    return (bytes([header | _OBU_HAS_SIZE_BIT]) + obu[1:header_len]
            + _encode_leb128(len(body)) + body)


def _obu_type(obu: bytes) -> int:
    return (obu[0] & _OBU_TYPE_MASK) >> _OBU_TYPE_SHIFT if obu else -1


def access_units_av1(packets: Iterable[RtpPacket],
                     stats: DepackStats) -> Iterator[AccessUnit]:
    """Yield one :class:`AccessUnit` per AV1 temporal unit.

    Args:
        packets: Ordered :class:`RtpPacket` stream from a source.
        stats: Caller-owned counters.

    Yields:
        Complete temporal units only, as a low-overhead OBU stream with
        ``obu_size`` restored. A unit interrupted by loss is abandoned.
    """
    frag = FragmentReassembler(stats)
    timestamp = 0
    collecting = False
    keyframe = False
    # An OBU split across packets, held until its last fragment arrives. The
    # size field can only be written once the whole length is known.
    pending = bytearray()

    def emit_obu(obu: bytes) -> None:
        restored = _restore_size_field(obu)
        if restored:
            frag.append(restored, False)

    def flush() -> AccessUnit | None:
        data = frag.finish()
        if not data:
            return None
        stats.access_units += 1
        return AccessUnit(timestamp=timestamp, data=data,
                          keyframe=keyframe, complete=True)

    for pkt in packets:
        elements = _split_elements(pkt.payload)
        if elements is None:
            # Malformed aggregation. A unit in flight is left alone rather
            # than corrupted by a guess. Skipped silently, as the VPx codecs
            # and MJPEG do — there is no counter for a malformed payload.
            continue

        starts_unit = pkt.timestamp != timestamp or not collecting
        if starts_unit:
            if collecting:
                unit = flush()
                if unit is not None:
                    yield unit
            timestamp = pkt.timestamp
            keyframe = False
            pending.clear()
            # Every temporal unit opens with a delimiter the sender stripped.
            frag.start(_TEMPORAL_DELIMITER)
            collecting = True

        if pkt.lost_before and pending:
            # The continuation of a fragmented OBU is gone. Its length is
            # unknowable, so the OBU cannot be closed and the unit is
            # abandoned rather than completed around the hole.
            pending.clear()
            frag.append(b"", True)

        for index, element in enumerate(elements):
            continues_previous = index == 0 and pkt.payload[0] & _Z_BIT
            continues_after = (index == len(elements) - 1
                               and pkt.payload[0] & _Y_BIT)

            if continues_previous:
                pending += element
            else:
                pending[:] = element

            if _obu_type(pending) == _OBU_SEQUENCE_HEADER:
                # Structural, not a flag: a temporal unit carrying a sequence
                # header starts a coded video sequence.
                keyframe = True

            if not continues_after:
                emit_obu(bytes(pending))
                pending.clear()

        if pkt.marker and collecting:
            unit = flush()
            collecting = False
            if unit is not None:
                yield unit

    if collecting:
        unit = flush()
        if unit is not None:
            yield unit
