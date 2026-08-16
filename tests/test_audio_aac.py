"""AAC over RTP — two unrelated encapsulations behind one codec name.

`mpeg4-generic` (RFC 3640) and `MP4A-LATM` (RFC 6416) share no parsing code and
are chosen by the SDP encoding name. Cameras rarely emit AAC, so this is
completeness rather than the critical path, and it gets hermetic proof rather
than a real-wire one.

The parts worth pinning are the ones where the format invites a specific
mistake:

* **the AU-header section is measured in bits**, not bytes, and the obvious
  misreading yields a plausible-looking offset into real audio data;
* **a fragmented AU repeats the whole AU's size** in every fragment's header,
  so a naive reader sees "declared size larger than the payload" and must treat
  it as a fragment rather than as corruption;
* **interleaving is refused, not guessed** — a non-zero AU-Index-delta means the
  sender reordered access units, and emitting them in arrival order produces
  audio that is permanently and inaudibly-to-a-test scrambled.
"""
from __future__ import annotations

import struct

from synth import make_rtp_pkt

from depackr.depacketize.codecs import audio_format_from_sdp, iter_access_units
from depackr.depacketize.source import interleaved_source
from depackr.depacketize.stats import DepackStats
from depackr.net.sdp import parse_sdp

FRAME = 1024  # AAC-LC samples per access unit


def _headers(*sizes: int) -> bytes:
    """An AU-header section for the AAC-hbr widths: 13-bit size, 3-bit index."""
    bits = "".join(f"{size:013b}" + "000" for size in sizes)
    body = bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))
    return struct.pack(">H", len(sizes) * 16) + body


def _mpeg4_packet(payloads: list[bytes], *, declared: list[int] | None = None,
                  **kw) -> bytes:
    sizes = declared if declared is not None else [len(p) for p in payloads]
    return make_rtp_pkt(payload=_headers(*sizes) + b"".join(payloads),
                        pt=97, **kw)


def _run(raw: bytes, codec: str, fmt=None):
    stats = DepackStats()
    units = list(iter_access_units(interleaved_source(raw, stats=stats), codec,
                                   stats, audio_format=fmt))
    return units, stats


# ── RFC 3640 ─────────────────────────────────────────────────────────────────

def test_several_access_units_in_one_packet_come_out_separately():
    """The ordinary case: AAC frames are small, so a packet holds a handful."""
    payloads = [bytes([0x21 + i]) * (20 + i) for i in range(3)]

    units, _ = _run(_mpeg4_packet(payloads, seq=1, timestamp=9000, marker=1),
                    "aac")

    assert [u.data for u in units] == payloads


def test_units_sharing_a_packet_are_spaced_by_one_frame():
    """They share one RTP timestamp but are consecutive in time. Giving them
    all the same PTS stacks three frames on one instant and drops two."""
    payloads = [b"\x21" * 20, b"\x22" * 20, b"\x23" * 20]

    units, _ = _run(_mpeg4_packet(payloads, seq=1, timestamp=9000, marker=1),
                    "aac")

    assert [u.timestamp for u in units] == [9000, 9000 + FRAME, 9000 + 2 * FRAME]


def test_the_header_length_is_read_as_bits_not_bytes():
    """Two headers are 32 bits, i.e. 4 bytes. Reading 32 *bytes* would start the
    audio 28 bytes late — inside real data, with no error."""
    payloads = [b"\xa1" * 30, b"\xa2" * 40]

    units, _ = _run(_mpeg4_packet(payloads, seq=1, timestamp=9000, marker=1),
                    "aac")

    assert [len(u.data) for u in units] == [30, 40]
    assert units[0].data == payloads[0]


def test_an_access_unit_larger_than_a_packet_is_reassembled():
    """Each fragment's header repeats the size of the *whole* AU, so a reader
    that trusts it as this packet's length walks off the end."""
    whole = bytes(range(256)) * 4          # 1024 bytes
    first, second, third = whole[:400], whole[400:800], whole[800:]
    raw = b"".join([
        _mpeg4_packet([first], declared=[len(whole)], seq=1, timestamp=9000),
        _mpeg4_packet([second], declared=[len(whole)], seq=2, timestamp=9000),
        _mpeg4_packet([third], declared=[len(whole)], seq=3, timestamp=9000,
                      marker=1),
    ])

    units, _ = _run(raw, "aac")

    assert len(units) == 1
    assert units[0].data == whole
    assert units[0].timestamp == 9000


def test_interleaved_indices_are_refused_rather_than_reordered():
    """A non-zero AU-Index-delta means the sender shuffled the access units.
    Emitting them in arrival order is silently wrong audio; dropping them is
    loudly missing audio, which is the better failure."""
    bits = f"{20:013b}" + "000" + f"{20:013b}" + "011"     # second delta = 3
    body = bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))
    payload = struct.pack(">H", 32) + body + b"\x21" * 20 + b"\x22" * 20

    units, stats = _run(make_rtp_pkt(payload=payload, pt=97, seq=1,
                                     timestamp=9000, marker=1), "aac")

    assert units == []
    assert stats.unsupported_nal_types


def test_a_header_section_that_does_not_divide_evenly_is_refused():
    """The fmtp widths and the wire disagree; anything read after that point is
    a guess."""
    payload = struct.pack(">H", 17) + b"\x00\x00\x00" + b"\x21" * 20

    units, stats = _run(make_rtp_pkt(payload=payload, pt=97, seq=1,
                                     timestamp=9000, marker=1), "aac")

    assert units == []
    assert stats.unsupported_nal_types


# ── RFC 6416 (LATM) ──────────────────────────────────────────────────────────

def test_latm_yields_one_unit_per_marker():
    raw = (make_rtp_pkt(payload=b"\x47\x11" * 20, pt=96, seq=1, timestamp=9000,
                        marker=1)
           + make_rtp_pkt(payload=b"\x47\x22" * 20, pt=96, seq=2,
                          timestamp=9000 + FRAME, marker=1))

    units, _ = _run(raw, "aac_latm")

    assert len(units) == 2
    assert [u.timestamp for u in units] == [9000, 9000 + FRAME]


def test_latm_reassembles_across_packets_until_the_marker():
    head, tail = b"\xaa" * 300, b"\xbb" * 300
    raw = (make_rtp_pkt(payload=head, pt=96, seq=1, timestamp=9000)
           + make_rtp_pkt(payload=tail, pt=96, seq=2, timestamp=9000, marker=1))

    units, _ = _run(raw, "aac_latm")

    assert len(units) == 1
    assert units[0].data == head + tail


# ── SDP resolution ───────────────────────────────────────────────────────────

def _sdp(rtpmap: str, fmtp: str = "") -> dict:
    lines = ["v=0", "o=- 0 0 IN IP4 198.51.100.23", "s=-",
             "m=video 0 RTP/AVP 96", "a=rtpmap:96 H264/90000",
             "m=audio 0 RTP/AVP 97", f"a=rtpmap:97 {rtpmap}"]
    if fmtp:
        lines.append(f"a=fmtp:97 {fmtp}")
    return parse_sdp("\r\n".join(lines) + "\r\n")


def test_mpeg4_generic_resolves_with_its_header_widths():
    fmt = audio_format_from_sdp(_sdp(
        "mpeg4-generic/44100/2",
        "streamtype=5;mode=AAC-hbr;config=1210;sizeLength=13;indexLength=3;"
        "indexDeltaLength=3"))

    assert fmt.codec == "aac"
    assert (fmt.clock_rate, fmt.channels) == (44100, 2)
    assert (fmt.size_length, fmt.index_length, fmt.index_delta_length) == (13, 3, 3)


def test_the_config_blob_is_hex_not_base64():
    """A different encoding from H.264's sprop for no reason anyone remembers,
    and a trap worth naming: base64-decoding it succeeds often enough to look
    like it worked."""
    fmt = audio_format_from_sdp(_sdp("mpeg4-generic/44100/2", "config=1210"))

    assert fmt.config == b"\x12\x10"


def test_latm_resolves_to_its_own_depacketizer():
    """Same codec, different wire format, different builder — the SDP name is
    the only thing that says which."""
    fmt = audio_format_from_sdp(_sdp("MP4A-LATM/44100/2",
                                     "config=40002320;cpresent=0"))

    assert fmt.codec == "aac_latm"
    assert fmt.config == bytes.fromhex("40002320")


def test_absent_header_widths_fall_back_to_the_aac_hbr_values():
    """RFC 3640 defines no defaults, but every camera and every RFC example
    uses these — a stream meaning something else says so."""
    fmt = audio_format_from_sdp(_sdp("mpeg4-generic/44100/2", "config=1210"))

    assert (fmt.size_length, fmt.index_length, fmt.index_delta_length) == (13, 3, 3)
