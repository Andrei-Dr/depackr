"""RtpPacket header parsing — the single wire-level parser every source uses.

All CSRC / X-bit extension / P-bit padding stripping lives here now, so a
datagram source and the interleaved TCP source cannot disagree about what a
payload is.
"""
from __future__ import annotations

import dataclasses

import pytest
from synth import make_rtp_datagram

from depackr.depacketize.packet import RtpPacket, parse_rtp_packet


def test_parses_header_fields():
    pkt = parse_rtp_packet(make_rtp_datagram(
        seq=4242, timestamp=90000, ssrc=0xDEADBEEF, pt=97, marker=1,
        payload=b"\x67\x42\x00\x1f"))
    assert pkt == RtpPacket(seq=4242, timestamp=90000, ssrc=0xDEADBEEF,
                            payload_type=97, marker=True,
                            payload=b"\x67\x42\x00\x1f")


def test_marker_defaults_false():
    assert parse_rtp_packet(make_rtp_datagram()).marker is False


def test_lost_before_defaults_to_zero():
    """Sources set lost_before; the parser never invents loss."""
    assert parse_rtp_packet(make_rtp_datagram()).lost_before == 0


def test_is_immutable():
    """Frozen: no layer may mutate a packet another layer already saw."""
    pkt = parse_rtp_packet(make_rtp_datagram())
    with pytest.raises(dataclasses.FrozenInstanceError):
        pkt.seq = 5


def test_skips_csrc_list():
    pkt = parse_rtp_packet(make_rtp_datagram(cc=3, payload=b"\x68\xee\x31\xb2"))
    assert pkt.payload == b"\x68\xee\x31\xb2"


def test_skips_xbit_extension():
    """X=1 with a 32-byte extension — the canonical extension case.

    Without honoring the X-bit every payload byte 0 reads as 0x00 and the
    depacketizer drops the whole stream.
    """
    pkt = parse_rtp_packet(make_rtp_datagram(x_bit=1, ext_words=8,
                                             payload=b"\x67\x4d\x00\x1f"))
    assert pkt.payload == b"\x67\x4d\x00\x1f"


def test_strips_pbit_padding():
    pkt = parse_rtp_packet(make_rtp_datagram(p_bit=1, pad_len=4,
                                             payload=b"\x67\x42\x00\x1f"))
    assert pkt.payload == b"\x67\x42\x00\x1f"


def test_ignores_nonsense_padding_length():
    """pad_len larger than the payload is garbage — leave the payload alone
    rather than truncating to nothing."""
    raw = make_rtp_datagram(p_bit=1, payload=b"\xab\xcd\xff")  # trailing 0xff = pad 255
    assert parse_rtp_packet(raw).payload == b"\xab\xcd\xff"


def test_combined_csrc_extension_and_padding():
    pkt = parse_rtp_packet(make_rtp_datagram(cc=2, x_bit=1, ext_words=4,
                                             p_bit=1, pad_len=3,
                                             payload=b"\x41\x9a\x00"))
    assert pkt.payload == b"\x41\x9a\x00"


def test_rejects_wrong_version():
    """RFC 3550 §5.1: V is always 2. Anything else is not an RTP packet."""
    assert parse_rtp_packet(make_rtp_datagram(version=1)) is None
    assert parse_rtp_packet(make_rtp_datagram(version=0)) is None


def test_rejects_short_packet():
    assert parse_rtp_packet(b"") is None
    assert parse_rtp_packet(b"\x80\x60\x00\x01") is None
    # 12-byte header with no payload at all
    assert parse_rtp_packet(make_rtp_datagram(payload=b"")) is None


def test_rejects_extension_overrunning_packet():
    """A truncated / lying extension length must not yield a bogus payload."""
    raw = make_rtp_datagram(x_bit=1, ext_words=8, payload=b"\x67\x42")
    assert parse_rtp_packet(raw[:20]) is None


def test_rejects_csrc_overrunning_packet():
    raw = make_rtp_datagram(cc=15, payload=b"\x67\x42")
    assert parse_rtp_packet(raw[:20]) is None


def test_payload_is_never_empty():
    """Load-bearing invariant: depacketizers read payload[0] unguarded to get
    the NAL/FU header, so an empty payload is a crash, not a no-op. Every way a
    packet can strip to nothing must yield None instead."""
    cases = {
        "no payload at all": make_rtp_datagram(payload=b""),
        "padding consumes it": make_rtp_datagram(p_bit=1, pad_len=4, payload=b""),
        "csrc consumes it": make_rtp_datagram(cc=1, payload=b"")[:16],
        "extension consumes it": make_rtp_datagram(x_bit=1, ext_words=1, payload=b""),
    }
    for name, raw in cases.items():
        pkt = parse_rtp_packet(raw)
        assert pkt is None or len(pkt.payload) > 0, f"{name}: empty payload escaped"


def test_payload_is_a_copy_not_a_view():
    """Sources buffer packets for reordering; a memoryview into a recv buffer
    would alias and silently change under them."""
    pkt = parse_rtp_packet(make_rtp_datagram(payload=b"\x67\x42\x00\x1f"))
    assert isinstance(pkt.payload, bytes)


def test_wraparound_fields_are_masked_not_signed():
    pkt = parse_rtp_packet(make_rtp_datagram(seq=0xFFFF, timestamp=0xFFFFFFFF,
                                             ssrc=0xFFFFFFFF))
    assert pkt.seq == 0xFFFF
    assert pkt.timestamp == 0xFFFFFFFF
    assert pkt.ssrc == 0xFFFFFFFF
