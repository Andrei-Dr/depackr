# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""The RTP packet model — the unit of exchange between sources and depacketizers.

This is the single wire-level parser. Every source (RTSP interleaved TCP, UDP
datagrams, decrypted SRTP from a WebRTC receiver) produces :class:`RtpPacket`
through :func:`parse_rtp_packet`, so no two transports can disagree about where
a payload starts.

RFC 3550 §5.1 fixed header, 12 bytes::

     0                   1                   2                   3
     0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
    |V=2|P|X|  CC   |M|     PT      |       sequence number         |
    |                           timestamp                           |
    |                             SSRC                              |

followed by ``CC`` × 4 bytes of CSRC, an optional extension header when ``X``
is set, the payload, and optional trailing padding when ``P`` is set.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

RTP_HEADER_LEN = 12

# A packet must carry a full fixed header plus at least one payload byte.
MIN_RTP_PACKET_LEN = RTP_HEADER_LEN + 1

_UNPACK_SEQ_TS_SSRC = struct.Struct(">HII").unpack_from
_UNPACK_U16 = struct.Struct(">H").unpack_from


@dataclass(frozen=True, slots=True)
class RtpPacket:
    """One parsed RTP packet.

    Frozen so a packet buffered by a reordering source can't be mutated out
    from under it by a later layer.

    Attributes:
        seq: 16-bit sequence number, as sent (wraparound is the source's job).
        timestamp: 32-bit RTP timestamp on the media clock. The clock rate is
            not carried on the wire — it comes from SDP ``a=rtpmap``.
        ssrc: 32-bit synchronization source identifier.
        payload_type: 7-bit PT.
        marker: RTP marker bit. For video this generally means "last packet of
            an access unit", though plenty of cameras never set it.
        payload: Payload with CSRC list, extension header and padding already
            removed. Always a ``bytes`` copy, never a view into a receive
            buffer — sources hold packets across reads while reordering.

            **Invariant: never empty.** Depacketizers index ``payload[0]``
            unguarded to read the NAL/FU header, so a zero-length payload is a
            crash, not a no-op. :func:`parse_rtp_packet` is the only way to
            construct a packet and rejects anything that strips to nothing, so
            every source inherits the guarantee. A future source that builds
            packets by another route must preserve it.
        lost_before: How many packets the source determined were missing
            immediately before this one. Set by sources only; the parser never
            invents loss. Honored by
            :class:`~depackr.depacketize.reassembly.FragmentReassembler`, which
            is the one place cross-packet reassembly is allowed to happen.
    """

    seq: int
    timestamp: int
    ssrc: int
    payload_type: int
    marker: bool
    payload: bytes
    lost_before: int = 0


def parse_rtp_packet(datagram: bytes) -> RtpPacket | None:
    """Parse one bare RTP packet. Returns ``None`` if it isn't a valid one.

    Rejects (rather than best-effort salvaging) anything whose declared
    structure doesn't fit inside the packet: a wrong version, a CSRC count or
    extension length that overruns the buffer, or nothing left over for a
    payload. Salvaging those produces a plausible-looking payload made of
    header bytes, which is worse than a clean drop — it pollutes the
    depacketizer and the diagnostics with garbage that looks like data.

    Args:
        datagram: A single RTP packet with no transport framing around it.

    Returns:
        The parsed packet, or ``None`` if the buffer is not a valid RTP packet.
    """
    n = len(datagram)
    if n < MIN_RTP_PACKET_LEN:
        return None

    b0 = datagram[0]
    if (b0 >> 6) != 2:  # RFC 3550 §5.1 — V is always 2
        return None

    csrc_count = b0 & 0x0F
    has_extension = (b0 >> 4) & 1
    has_padding = (b0 >> 5) & 1

    b1 = datagram[1]
    marker = bool(b1 >> 7)
    payload_type = b1 & 0x7F
    seq, timestamp, ssrc = _UNPACK_SEQ_TS_SSRC(datagram, 2)

    start = RTP_HEADER_LEN + csrc_count * 4
    if start > n:
        return None

    if has_extension:
        # RFC 3550 §5.3.1: 16-bit profile ID + 16-bit length in 32-bit words.
        if start + 4 > n:
            return None
        ext_words = _UNPACK_U16(datagram, start + 2)[0]
        start += 4 + ext_words * 4
        if start > n:
            return None

    end = n
    if has_padding and end > start:
        # Last byte of the packet counts the padding, itself included.
        pad_len = datagram[end - 1]
        if 0 < pad_len <= end - start:
            end -= pad_len

    # Enforces the never-empty payload invariant RtpPacket documents and every
    # depacketizer relies on when it reads payload[0] unguarded.
    if start >= end:
        return None

    return RtpPacket(
        seq=seq,
        timestamp=timestamp,
        ssrc=ssrc,
        payload_type=payload_type,
        marker=marker,
        payload=bytes(datagram[start:end]),
    )


# RTP timestamps are 32-bit and wrap — at 90 kHz roughly every 13 hours, at
# 8 kHz roughly every 6 days.
_TS_MOD = 1 << 32
_TS_HALF = 1 << 31


def rtp_delta(later: int, earlier: int) -> int:
    """Signed distance between two RTP timestamps, wrap-aware.

    A plain subtraction is wrong across the 32-bit wrap by the whole modulus,
    and the consequences are not subtle: this value scales a media offset, so a
    2**32 error in it asks for four billion samples of silence and takes the
    process out on memory rather than producing a wrong file. The interpretation
    is the usual one — the shorter way round the circle wins.
    """
    delta = (later - earlier) & (_TS_MOD - 1)
    return delta - _TS_MOD if delta >= _TS_HALF else delta
