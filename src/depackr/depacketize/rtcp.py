# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""RTCP sender reports, and nothing else.

**Why this exists at all.** Two RTP tracks have independent, randomly based
timestamp spaces on different clock rates, and nothing in the RTP headers
relates them. A sender report (RFC 3550 §6.4.1) pairs one stream's RTP timestamp
with an NTP wallclock; two of them, one per track, give the offset between the
tracks. That is the only exact route to A/V sync, and `docs/transports.md` §9
named the day `clip` grew audio as the trigger to build it.

**Only SR is parsed.** Reception reports, SDES, BYE and APP are walked past, not
interpreted — depackr does not send RTCP (§11b) and has no use for the rest.
Parsing less is not laziness here: every field understood is a field that can be
misread.

Pure stdlib, and deliberately total — a malformed datagram yields no reports
rather than raising. RTCP shares a transport with media and comes off a network;
a short read must cost the sync hint, never the capture.
"""
from __future__ import annotations

import struct
from collections.abc import Iterator
from dataclasses import dataclass

#: RFC 3550 §12.1 packet types. Only the first is interpreted.
_PT_SENDER_REPORT = 200

#: Common RTCP header: V/P/RC byte, PT byte, 16-bit length in words minus one.
_HEADER_LEN = 4

#: SSRC + NTP(8) + RTP timestamp + packet count + octet count.
_SR_BODY_LEN = 24

#: A reception report block, of which the header's RC field counts some.
_REPORT_BLOCK_LEN = 24

_NTP_FRACTION = 1 << 32


@dataclass(frozen=True, slots=True)
class SenderReport:
    """One sender report's timestamp correspondence.

    Attributes:
        ssrc: The sending source this report describes.
        ntp_seconds: The report's NTP timestamp as float seconds. The 1900
            epoch is kept as-is and never converted: every use is a
            *difference* between two reports, where the epoch cancels, and
            converting would only introduce a chance to get it wrong.
        rtp_timestamp: The RTP timestamp that corresponds to ``ntp_seconds``
            on this stream's own media clock.
    """

    ssrc: int
    ntp_seconds: float
    rtp_timestamp: int


def ntp_to_seconds(msw: int, lsw: int) -> float:
    """Combine the two halves of a 64-bit NTP timestamp into float seconds.

    The low word is the sub-second fraction. Discarding it — which is easy to
    do, because the high word alone already looks like a plausible timestamp —
    rounds every synchronization to the nearest whole second, or 25 frames of
    video.
    """
    return msw + lsw / _NTP_FRACTION


def iter_sender_reports(datagram: bytes) -> Iterator[SenderReport]:
    """Yield every sender report in one RTCP datagram.

    **Compound by default.** RFC 3550 §6.1 requires each RTCP datagram to be a
    compound packet, so a sender report is routinely preceded by a reception
    report and followed by an SDES. A parser that reads only the first packet
    works against servers that happen to lead with SR and finds nothing on the
    rest — which downstream is indistinguishable from a camera that sends no SR
    at all, and quietly costs exact sync instead of failing.

    Malformed input yields nothing rather than raising, and the walk is
    required to advance, so a zero or lying length field cannot spin.
    """
    pos, end = 0, len(datagram)
    while pos + _HEADER_LEN <= end:
        first, packet_type, words = struct.unpack_from(">BBH", datagram, pos)
        if (first >> 6) != 2:
            return                      # not RTCP; stop rather than resync
        length = (words + 1) * _HEADER_LEN
        if length <= _HEADER_LEN or pos + length > end:
            # Zero-length would not advance, and an over-long one would read
            # past the datagram. Either way there is nothing more to trust.
            return
        if packet_type == _PT_SENDER_REPORT:
            report = _parse_sender_report(datagram, pos, length, first & 0x1F)
            if report is not None:
                yield report
        pos += length


def _parse_sender_report(datagram: bytes, pos: int, length: int,
                         report_count: int) -> SenderReport | None:
    """Read one SR, or ``None`` if it does not hold up.

    ``report_count`` is checked against the declared length rather than
    ignored. It counts 24-byte reception blocks that the length field already
    accounts for, so the two must agree; when they do not, the packet is not
    what it claims and reading its fixed fields anyway would report a
    confident, wrong timestamp pair.
    """
    body = pos + _HEADER_LEN
    needed = _SR_BODY_LEN + report_count * _REPORT_BLOCK_LEN
    if length - _HEADER_LEN < needed:
        return None
    ssrc, msw, lsw, rtp_timestamp = struct.unpack_from(">IIII", datagram, body)
    return SenderReport(ssrc=ssrc,
                        ntp_seconds=ntp_to_seconds(msw, lsw),
                        rtp_timestamp=rtp_timestamp)
