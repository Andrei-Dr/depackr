# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""NAL splitting, wire diagnostics, codec sniffing, and the raw payload view.

Pure stdlib. Packet parsing itself lives in :mod:`~depackr.depacketize.packet`
and ordering in :mod:`~depackr.depacketize.source`; what remains here is the
bitstream-shaped work plus :func:`diagnose_rtp`, which stays deliberately at the
byte level so it can report malformed wire shapes a parsed model would reject.

Wire format (RTP interleaved over TCP, RFC 2326 §10.12):
  '$' + channel(1B) + length(2B big-endian) + RTP packet
  RTP header: 12+ bytes (V=2, P, X, CC, M, PT, seq, ts, SSRC)
"""
from __future__ import annotations

import struct
from collections import Counter
from collections.abc import Iterable, Iterator

from .packet import parse_rtp_packet
from .source import iter_interleaved_frames
from .stats import DepackStats

__all__ = [
    "detect_codec_from_rtp",
    "diagnose_datagrams",
    "diagnose_rtp",
    "iter_rtp_payloads",
    "split_nalus",
]


# ── NAL splitting (ported from bluenviron/gortsplib splitNALUs) ───────────────
#
# Some vendors pack multiple NALUs inside a single RTP payload or FU
# reassembly, separated by Annex B start codes (00 00 01 or 00 00 00 01).
# This splits them so each NALU is emitted independently.

_START_CODE_3 = b'\x00\x00\x01'

# An encoder must escape this to `00 00 03 02` (H.264 §7.4.1.1 / H.265
# §7.4.2.1). Seeing it raw in an emitted NAL means something upstream mangled
# the bitstream.
_UNESCAPED_EMULATION = b'\x00\x00\x02'


def split_nalus(buf: bytes) -> list[bytes]:
    """Split a buffer that may contain embedded Annex B start codes.

    Returns a list of NAL unit bytes (without start codes). If no start
    codes are found, returns ``[buf]`` unchanged. Handles both 3-byte and
    4-byte start codes (look-back for a preceding 0x00).

    Scans with a running offset rather than re-searching a shrinking copy of
    the buffer. The previous form called ``bytes(memoryview)`` inside the loop,
    copying the entire remaining buffer once per start code found — quadratic,
    invisible on a 200KB keyframe and very much not invisible on a multi-MB
    clip window.
    """
    if not buf:
        return []

    nalus: list[bytes] = []
    start = 0   # first byte of the NAL unit being accumulated
    pos = 0     # scan cursor
    end = len(buf)

    while pos < end:
        idx = buf.find(_START_CODE_3, pos)
        if idx == -1:
            break

        sc_len = 3
        # A preceding 0x00 makes it a 4-byte start code. The look-back must not
        # reach behind the current NAL unit, or the trailing 0x00 of a previous
        # start code would be mistaken for this one's prefix.
        if idx > start and buf[idx - 1] == 0x00:
            idx -= 1
            sc_len = 4

        if idx > start:
            nalus.append(buf[start:idx])
        start = idx + sc_len
        pos = start

    if start < end:
        nalus.append(buf[start:])
    return nalus


def _emit_nalu(stream: bytearray, nalu: bytes, stats: DepackStats) -> list[bytes]:
    """Emit a single NALU with start code, splitting if it contains embedded start codes.

    Returns the NAL units actually written, so a caller classifying the access
    unit (keyframe or not) inspects what really landed in the stream instead of
    re-splitting the input.
    """
    parts = split_nalus(nalu)
    written: list[bytes] = []
    if len(parts) > 1:
        stats.embedded_start_codes += len(parts) - 1
    for part in parts:
        if part:
            # Diagnostic: count unescaped 0x00 0x00 0x02 sequences. ITU-T
            # H.264 §7.4.1.1 / H.265 §7.4.2.1 require the encoder to
            # insert an emulation_prevention_three_byte (0x03), turning
            # `00 00 02` into `00 00 03 02`. Raw `00 00 02` in our output
            # means upstream corruption — diagnostic only (PyAV decodes
            # past these), but surfaces vendor-bug / lossy-strip cases
            # that today get lost in `no_decodable_frame` or inflate
            # `embedded_start_codes`. Counted once per occurrence.
            #
            # `bytes.count` is non-overlapping and left-to-right, which is
            # exactly what the hand-rolled scan this replaces did (match →
            # advance 3, miss → advance 1). It was a per-byte Python loop over
            # every NAL emitted, and profiling put it at ~83% of total
            # depacketize time — a diagnostic counter costing more than the
            # depacketizer. `tests/test_emulation_scan.py` pins the counts,
            # including the overlap cases, against a byte-at-a-time oracle.
            stats.corrupt_emulation_bytes += part.count(_UNESCAPED_EMULATION)
            stream.extend(b'\x00\x00\x00\x01')
            stream.extend(part)
            written.append(part)
    return written


# ── Raw payload view ─────────────────────────────────────────────────────────

def iter_rtp_payloads(raw: bytes, channel: int = 0) -> Iterator[tuple[bytes, int]]:
    """Yield ``(rtp_payload, marker_bit)`` from interleaved TCP framing.

    A low-level, *unordered* view of the wire: packets come out in arrival
    order with no sequence tracking, de-duplication or loss accounting. That is
    deliberate — it is the raw payload iterator, useful for inspecting exactly
    what a server sent.

    Depacketizers do **not** use this. They consume
    :func:`~depackr.depacketize.source.interleaved_source`, which yields
    ordered :class:`~depackr.depacketize.packet.RtpPacket` objects carrying the
    ``lost_before`` signal that fragment reassembly depends on.

    Args:
        raw: Interleaved ``$``-framed bytes.
        channel: Interleaved channel to select (video is conventionally 0).
    """
    for frame in iter_interleaved_frames(raw, channel):
        packet = parse_rtp_packet(frame)
        if packet is not None:
            yield packet.payload, int(packet.marker)


# ── RTP diagnostic dump ───────────────────────────────────────────────────────

def diagnose_rtp(raw: bytes, max_packets: int = 3) -> dict:
    """Walk raw interleaved-RTP bytes and emit a diagnostic summary.

    Useful when depacketize returns 0 or near-zero ES bytes. Surfaces enough
    wire-level info to spot the common causes (X-bit extension headers, channel
    mismatches, proprietary framing, codec misadvertisement) without a verbose
    re-run — paste it into a bug report for a stream that won't depacketize.

    Returns a dict:

      {
        "packets": int,                    # total RTP packets seen
        "channels": {"ch0": 274, "ch2": 1},# per-channel packet counts
        "pt_per_channel": {"ch0": {"pt96": 274}},
        "x_bit_pct": float,                # % of packets with X-bit set
        "p_bit_pct": float,
        "cc_max": int,                     # max CSRC count seen
        "ext_word_modes": [(8, 270)],      # most common ext lengths
        "first_byte_modes": [("0x0", 274)],# NAL byte distribution (post-fix)
        "samples": [
          {"ch": 0, "pt": 96, "x": 1, "ext_words": 8,
           "rtp_hdr": "9060...", "payload_first16": "0605..."}
        ]
      }
    """
    pos = 0
    end = len(raw)
    packets = 0
    channels: Counter = Counter()
    pt_per_ch: dict[int, Counter] = {}
    x_count = 0
    p_count = 0
    cc_max = 0
    ext_words_dist: Counter = Counter()
    first_byte_dist: Counter = Counter()
    samples: list[dict] = []

    while pos < end - 4:
        if raw[pos] != 0x24:
            pos += 1
            continue
        ch = raw[pos + 1]
        length = struct.unpack('>H', raw[pos + 2:pos + 4])[0]
        pkt_end = pos + 4 + length
        # Resync on bogus length + RTP V=2 validation (mirrors
        # iter_rtp_payloads above). Without these, any pre-walk desync
        # (e.g. raw bytes starting mid-payload after the response reader
        # over-consumed the PLAY response) ends with packets=0 in the diag
        # — or worse, polluted with random-byte garbage interpreted as
        # impossible cc≥14 / ext_words=35165 fields, hiding the actual
        # wire shape.
        if pkt_end > end:
            pos += 1
            continue
        if length < 13 or (raw[pos + 4] >> 6) != 2:
            pos += 1
            continue

        b0 = raw[pos + 4]
        cc = b0 & 0x0F
        x_bit = (b0 >> 4) & 1
        p_bit = (b0 >> 5) & 1
        pt = raw[pos + 5] & 0x7F

        packets += 1
        channels[ch] += 1
        pt_per_ch.setdefault(ch, Counter())[pt] += 1
        x_count += x_bit
        p_count += p_bit
        cc_max = max(cc_max, cc)

        payload_start = pos + 16 + cc * 4
        ext_words = 0
        if x_bit and payload_start + 4 <= pkt_end:
            ext_words = struct.unpack('>H', raw[payload_start + 2:payload_start + 4])[0]
            ext_words_dist[ext_words] += 1
            payload_start += 4 + ext_words * 4

        if payload_start < pkt_end:
            first_byte_dist[raw[payload_start]] += 1

        if len(samples) < max_packets:
            samples.append({
                "ch": ch,
                "pt": pt,
                "x": x_bit,
                "p": p_bit,
                "cc": cc,
                "ext_words": ext_words,
                "rtp_hdr": raw[pos + 4:pos + 16].hex(),
                "payload_first16": raw[payload_start:payload_start + 16].hex(),
            })
        pos = pkt_end

    # Keys are prefixed with a non-digit ("ch0", "pt96") deliberately: the diag
    # travels through JSON encoders that
    # collapse associative arrays with sequential numeric-string keys into JSON
    # lists. String-prefixed keys survive that intact. These prefixes are also
    # LOAD-BEARING for diagnostic stability — downstream tooling keys off
    # first_byte_modes / ext_word_modes / channels, so changing the key shape
    # would break downstream tooling. Do not "tidy" them.
    return {
        "packets": packets,
        "channels": {f"ch{k}": v for k, v in channels.items()},
        "pt_per_channel": {f"ch{k}": {f"pt{p}": c for p, c in v.items()}
                           for k, v in pt_per_ch.items()},
        "x_bit_pct": round(100.0 * x_count / packets, 1) if packets else 0.0,
        "p_bit_pct": round(100.0 * p_count / packets, 1) if packets else 0.0,
        "cc_max": cc_max,
        "ext_word_modes": ext_words_dist.most_common(3),
        "first_byte_modes": [(hex(b), c) for b, c in first_byte_dist.most_common(5)],
        "samples": samples,
    }


# ── Codec detection from RTP payload ─────────────────────────────────────────

def detect_codec_from_rtp(payload: bytes) -> str | None:
    """Detect video codec from the first RTP payload (after 12B header).

    Returns PyAV format string or None if unrecognizable.
    """
    if len(payload) < 2:
        return None

    b0 = payload[0]
    forbidden = b0 >> 7

    # H.264: forbidden_zero_bit=0, NRI(2b) + type(5b)
    if forbidden == 0:
        nal_type = b0 & 0x1F
        if nal_type in (1, 5, 6, 7, 8, 24, 28):
            return "h264"

    # H.265: forbidden_zero_bit=0, type(6b) in bits 1-6 of byte 0
    if forbidden == 0 and len(payload) >= 3:
        h265_type = (b0 >> 1) & 0x3F
        if h265_type in (1, 19, 20, 21, 32, 33, 34, 48, 49):
            return "hevc"

    # MPEG-4 Part 2: look for start codes
    if len(payload) >= 4:
        prefix = struct.unpack('>I', payload[:4])[0]
        if (prefix >> 8) == 0x000001:
            sc = prefix & 0xFF
            if sc <= 0x1F or sc in (0xB0, 0xB5, 0xB6, 0x20):
                return "mpeg4"

    # RFC 2435 MJPEG: 8-byte header — type_specific(1) + offset(3) + type(1) + Q(1) + w/8(1) + h/8(1)
    # Heuristic: byte0 is type_specific (usually 0), bytes 4-7 have sane JPEG params
    if len(payload) >= 8:
        jpeg_type = payload[4]
        q = payload[5]
        w8 = payload[6]
        h8 = payload[7]
        if jpeg_type <= 1 and 1 <= w8 <= 160 and 1 <= h8 <= 120 and q > 0:
            return "mjpeg"

    return None


def diagnose_datagrams(datagrams: Iterable[bytes], max_packets: int = 3) -> dict:
    """Wire diagnostics for bare RTP datagrams — the UDP sibling of
    :func:`diagnose_rtp`.

    Emits the **same key shape** so one formatter (``cli/probe.py``) serves both
    transports and downstream tooling doesn't branch on which wire it came from.
    ``diagnose_rtp`` cannot do this job: it scans for ``$``-framing, so pointed
    at concatenated datagrams it reports zero packets — an empty diagnostic on
    exactly the failure it was supposed to explain.

    Like its sibling it stays deliberately at byte level rather than reusing
    :func:`~depackr.depacketize.packet.parse_rtp_packet`, because its purpose is
    to report malformed shapes a parsed model would reject outright.

    ``channels`` is always ``{"ch0": n}`` — UDP has no interleave channel, but
    the key survives so the output shape is identical.
    """
    packets = 0
    pt_dist: Counter = Counter()
    x_count = p_count = cc_max = 0
    ext_words_dist: Counter = Counter()
    first_byte_dist: Counter = Counter()
    samples: list[dict] = []

    for datagram in datagrams:
        end = len(datagram)
        if end < 13 or (datagram[0] >> 6) != 2:
            continue

        b0 = datagram[0]
        cc = b0 & 0x0F
        x_bit = (b0 >> 4) & 1
        p_bit = (b0 >> 5) & 1
        pt = datagram[1] & 0x7F

        packets += 1
        pt_dist[pt] += 1
        x_count += x_bit
        p_count += p_bit
        cc_max = max(cc_max, cc)

        payload_start = 12 + cc * 4
        ext_words = 0
        if x_bit and payload_start + 4 <= end:
            ext_words = struct.unpack(
                '>H', datagram[payload_start + 2:payload_start + 4])[0]
            ext_words_dist[ext_words] += 1
            payload_start += 4 + ext_words * 4

        if payload_start < end:
            first_byte_dist[datagram[payload_start]] += 1

        if len(samples) < max_packets:
            samples.append({
                "ch": 0,
                "pt": pt,
                "x": x_bit,
                "p": p_bit,
                "cc": cc,
                "ext_words": ext_words,
                "rtp_hdr": datagram[:12].hex(),
                "payload_first16": datagram[payload_start:payload_start + 16].hex(),
            })

    return {
        "packets": packets,
        "channels": {"ch0": packets} if packets else {},
        "pt_per_channel": {"ch0": {f"pt{p}": c for p, c in pt_dist.items()}}
                          if packets else {},
        "x_bit_pct": round(100.0 * x_count / packets, 1) if packets else 0.0,
        "p_bit_pct": round(100.0 * p_count / packets, 1) if packets else 0.0,
        "cc_max": cc_max,
        "ext_word_modes": ext_words_dist.most_common(3),
        "first_byte_modes": [(hex(b), c) for b, c in first_byte_dist.most_common(5)],
        "samples": samples,
    }
