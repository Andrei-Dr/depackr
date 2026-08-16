"""RTCP sender reports — the only thing on the wire that relates two tracks.

Audio and video have independent, randomly based RTP timestamp spaces on
different clock rates. Nothing in the RTP headers connects them. A sender report
pairs one stream's RTP timestamp with an NTP wallclock, and two of them give the
offset between the streams — which is the whole reason this parser exists.

The parsing itself is unremarkable; the ways it can go wrong are not. RTCP
arrives as *compound* packets (RFC 3550 §6.1), so a sender report is normally
followed by an SDES and sometimes preceded by nothing else at all. A parser that
reads only the first packet in the datagram works on some servers and silently
finds nothing on others — which downstream looks identical to "this camera does
not send SR", and quietly costs exact sync rather than erroring.
"""
from __future__ import annotations

import struct

from depackr.depacketize.rtcp import iter_sender_reports, ntp_to_seconds


def _sr(ssrc=0x11223344, ntp_msw=3900000000, ntp_lsw=0x80000000,
        rtp_ts=123456, packets=10, octets=2000, blocks=b"", rc=0) -> bytes:
    body = struct.pack(">IIIIII", ssrc, ntp_msw, ntp_lsw, rtp_ts, packets,
                       octets) + blocks
    length = (4 + len(body)) // 4 - 1
    return struct.pack(">BBH", 0x80 | rc, 200, length) + body


def _sdes(ssrc=0x11223344) -> bytes:
    # One chunk: SSRC + CNAME item + terminator, padded to a 4-byte boundary.
    item = b"\x01\x05hello"
    chunk = struct.pack(">I", ssrc) + item + b"\x00"
    chunk += b"\x00" * (-len(chunk) % 4)
    length = (4 + len(chunk)) // 4 - 1
    return struct.pack(">BBH", 0x81, 202, length) + chunk


def _rr(ssrc=0x55667788) -> bytes:
    body = struct.pack(">I", ssrc)
    length = (4 + len(body)) // 4 - 1
    return struct.pack(">BBH", 0x80, 201, length) + body


# ── the numbers ──────────────────────────────────────────────────────────────

def test_a_sender_report_yields_its_timestamp_pair():
    reports = list(iter_sender_reports(_sr(rtp_ts=98765)))

    assert len(reports) == 1
    assert reports[0].ssrc == 0x11223344
    assert reports[0].rtp_timestamp == 98765


def test_the_ntp_fraction_is_not_discarded():
    """The low word is sub-second, and dropping it rounds every sync to the
    nearest whole second — which is 25 frames of video."""
    whole = next(iter_sender_reports(_sr(ntp_msw=3900000000, ntp_lsw=0)))
    half = next(iter_sender_reports(_sr(ntp_msw=3900000000,
                                        ntp_lsw=0x80000000)))

    assert half.ntp_seconds - whole.ntp_seconds == 0.5


def test_ntp_conversion_keeps_millisecond_resolution():
    assert ntp_to_seconds(0, 0) == 0.0
    assert ntp_to_seconds(5, 1 << 31) == 5.5
    # 1/1024 s is well inside what A/V sync cares about.
    assert abs(ntp_to_seconds(0, (1 << 32) // 1024) - 1 / 1024) < 1e-9


# ── compound packets, which is how RTCP actually arrives ─────────────────────

def test_a_report_after_another_packet_is_still_found():
    """RFC 3550 §6.1 makes every RTCP datagram compound. Reading only the first
    packet finds the SR on servers that lead with it and silently finds nothing
    on the rest — indistinguishable downstream from a camera that sends none."""
    reports = list(iter_sender_reports(_rr() + _sr(rtp_ts=4242)))

    assert [r.rtp_timestamp for r in reports] == [4242]


def test_a_report_before_an_sdes_does_not_swallow_it():
    reports = list(iter_sender_reports(_sr(rtp_ts=7) + _sdes()))

    assert [r.rtp_timestamp for r in reports] == [7]


def test_two_reports_in_one_datagram_both_come_out():
    reports = list(iter_sender_reports(_sr(ssrc=1, rtp_ts=10)
                                       + _sr(ssrc=2, rtp_ts=20)))

    assert [(r.ssrc, r.rtp_timestamp) for r in reports] == [(1, 10), (2, 20)]


def test_report_blocks_do_not_shift_the_walk():
    """A sender report carries one 24-byte reception block per RC. The length
    field accounts for them; a parser that assumes RC=0 lands mid-packet on the
    next iteration and reads garbage as a header."""
    blocks = b"\xAA" * 24
    datagram = _sr(rtp_ts=555, blocks=blocks, rc=1) + _sr(ssrc=9, rtp_ts=666)

    reports = list(iter_sender_reports(datagram))

    assert [(r.ssrc, r.rtp_timestamp) for r in reports] == [
        (0x11223344, 555), (9, 666)]


# ── nothing to report is not an error ────────────────────────────────────────

def test_a_receiver_report_only_datagram_yields_nothing():
    assert list(iter_sender_reports(_rr())) == []


def test_a_truncated_report_is_skipped_rather_than_raising():
    """RTCP shares a transport with media and arrives from the network. A short
    read must cost the sync hint, never the capture."""
    assert list(iter_sender_reports(_sr()[:20])) == []


def test_garbage_yields_nothing():
    assert list(iter_sender_reports(b"")) == []
    assert list(iter_sender_reports(b"\x00" * 40)) == []
    assert list(iter_sender_reports(b"\xff" * 8)) == []


def test_a_lying_length_field_cannot_loop_forever():
    """A zero-length header advances nothing unless the walk enforces progress,
    and a hostile or corrupt datagram would spin the capture thread."""
    assert list(iter_sender_reports(b"\x80\xc8\x00\x00" + b"\x00" * 24)) == []


# ── reaching the reports through the collector ───────────────────────────────

def test_the_interleaved_collector_reads_rtcp_from_the_channel_above():
    """RTSP puts a track's RTCP on the channel above its RTP (RFC 2326 §10.12),
    so video's reports are on 1 and an audio track SETUP onto 2 has its own on
    3. Reading the wrong channel finds nothing, which is indistinguishable from
    a server that sends no reports — it costs exact sync silently.

    Measured against MediaMTX: reports arrive on both channels together, every
    10 seconds. That interval is why the fallback in §23 is required rather than
    optional — a 4-second clip finishes long before the first one lands.
    """
    import socket

    from synth import make_rtp_pkt

    from depackr.transports._collect import InterleavedCollector

    def framed(channel: int, payload: bytes) -> bytes:
        return b"\x24" + bytes([channel]) + struct.pack(">H", len(payload)) + payload

    raw = (make_rtp_pkt(channel=0, payload=b"\x67\x42\x00\x1f", seq=1)
           + framed(1, _sr(ssrc=0xAAAA, rtp_ts=111))
           + make_rtp_pkt(channel=2, payload=b"\xd5" * 160, seq=2, pt=8)
           + framed(3, _sr(ssrc=0xBBBB, rtp_ts=222)))

    collector = InterleavedCollector(socket.socket(), prebuf=raw)

    assert [r.rtp_timestamp for r in collector.sender_reports()] == [111]
    assert [r.rtp_timestamp for r in collector.sender_reports(2)] == [222]


def test_no_rtcp_on_the_wire_is_an_empty_list_not_a_failure():
    import socket

    from synth import make_rtp_pkt

    from depackr.transports._collect import InterleavedCollector

    collector = InterleavedCollector(
        socket.socket(), prebuf=make_rtp_pkt(channel=0, payload=b"\x67\x42", seq=1))

    assert collector.sender_reports() == []
    assert collector.sender_reports(2) == []
