# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Per-codec RTP depacketizers + the ``depacketize()`` dispatch.

H.264  — RFC 6184: single NAL (1-23), STAP-A (24), FU-A (28)
H.265  — RFC 7798: single NAL (0-47), AP (48), FU (49)
MPEG-4 — RFC 3016: concatenated VOP slices (marker-bit bounded)
MJPEG  — RFC 2435: reassembled with standard JPEG Huffman tables
G.711  — RFC 3551: raw samples, one or more whole frames per packet
G.726  — RFC 3551 / RFC 5391: packed ADPCM codewords, packet-aligned

The audio builders live in ``audio.py``; the registry below stays the one place
every codec is declared, so the loss-conformance suite covers a new codec the
moment it is added here rather than when someone remembers.

Each depacketizer builds its own ``DepackStats`` and returns
``(elementary_stream_bytes, stats)`` via the ``_depacketize_*`` helpers. The
public ``depacketize()`` wrapper publishes the stats into a per-context slot so
``get_last_stats()`` works for the common single-call case without a shared
mutable global (see stats.py).
"""
from __future__ import annotations

import struct
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

from .access import AccessUnit, NalAccessUnitAssembler
from .audio import (
    access_units_latm,
    access_units_mpeg4_generic,
    access_units_packet_aligned,
)
from .av1 import access_units_av1
from .bitstream import _emit_nalu
from .packet import RtpPacket
from .reassembly import MAX_FU_BYTES, FragmentReassembler
from .source import interleaved_source
from .stats import DepackStats, _set_last_stats
from .vp8 import access_units_vp8
from .vp9 import access_units_vp9

__all__ = [
    "MAX_FU_BYTES",
    "PYAV_CODEC_NAMES",
    "DECODER_NAMES",
    "decoder_name",
    "SDP_TO_PYAV",
    "sprop_max_don_diff",
    "AccessUnit",
    "codec_kind",
    "codec_reassembles",
    "depacketize",
    "depacketize_packets",
    "iter_access_units",
]

# ── SDP codec name → PyAV format mapping ─────────────────────────────────────

SDP_TO_PYAV: dict[str, str] = {
    "H264": "h264",
    "H265": "hevc",
    "HEVC": "hevc",
    "MP4V-ES": "mpeg4",
    "JPEG": "mjpeg",
    "VP8": "vp8",
    "VP9": "vp9",
    "AV1": "av1",
    # Audio. G.726 arrives as G726-16/24/32/40 (and the AAL2- variants), where
    # the bitrate in the name sets the code size — resolved by
    # `sdp_audio_codec()` rather than by a row per rate here.
    "PCMU": "pcm_mulaw",
    "PCMA": "pcm_alaw",
    "OPUS": "opus",
}

def sprop_max_don_diff(sdp: dict | None) -> int:
    """Read the HEVC DON-ordering parameter out of SDP fmtp (RFC 7798 §7.1).

    When greater than zero, HEVC aggregation packets carry DONL/DOND ordering
    bytes and FU start fragments carry a DONL, and the depacketizer must skip
    them to find the real payload. Zero — no DON fields — matches the
    overwhelming majority of sources.

    Lives here, once, because every caller that feeds the depacketizer needs it
    and three separate copies of this four-line extraction is three chances for
    one of them to drift.
    """
    if not sdp:
        return 0
    fmtp = ((sdp.get("video") or {}).get("format_params") or {})
    try:
        return int(fmtp.get("sprop-max-don-diff", 0))
    except (TypeError, ValueError):
        return 0


#: Codecs whose *decoder* answers to a different name than the codec does.
#:
#: `av.CodecContext.create(name, "r")` takes a decoder name, and for AV1 the
#: codec name resolves to a stub that accepts packets and then raises
#: ``NotImplementedError: avcodec_send_packet()`` — libav prefers an external
#: decoder implementation whose name is not the codec's. That is the same
#: name-versus-implementation split that blocks the AV1 *muxer* route
#: (``docs/transports.md`` §26c), showing up on the decode side, and AV1 is
#: still the only codec in the set where the two differ.
#:
#: Only consulted for decoding. The muxer keeps using the codec name.
DECODER_NAMES: dict[str, str] = {
    "av1": "libdav1d",
}


def decoder_name(codec_format: str) -> str:
    """The name to open a *decoder* under for ``codec_format``."""
    return DECODER_NAMES.get(codec_format, codec_format)


# Accepted codec name → registry key. Identity for every canonical name, plus
# the aliases callers actually pass.
PYAV_CODEC_NAMES: dict[str, str] = {
    "h264": "h264",
    "hevc": "hevc",
    "mpeg4": "mpeg4",
    "m4v": "mpeg4",  # legacy alias
    "mjpeg": "mjpeg",
    "vp8": "vp8",
    "vp9": "vp9",
    "av1": "av1",
    "pcm_mulaw": "pcm_mulaw",
    "pcm_alaw": "pcm_alaw",
    "adpcm_g726": "adpcm_g726",
    "adpcm_g726le": "adpcm_g726le",
    "opus": "opus",
    "aac": "aac",
    "aac_latm": "aac_latm",
}


# ── H.264 depacketizer (RFC 6184) ────────────────────────────────────────────

def _h264_nal_type(nalu: bytes) -> int:
    return nalu[0] & 0x1F


# IDR — the only H.264 NAL type that starts a decodable unit on its own.
_H264_KEYFRAME_TYPES = frozenset({5})


def _access_units_h264(packets: Iterable[RtpPacket],
                       stats: DepackStats) -> Iterator[AccessUnit]:
    """Yield H.264 access units from ordered RTP packets.

    Handles:
      Type 1-23: single NAL unit → start code + split if embedded start codes
      Type 24 (STAP-A): aggregated NALs → split each + start codes
      Type 28 (FU-A): fragmented NAL → reassemble + split + start code

    Fragment reassembly goes through :class:`FragmentReassembler`, so a
    fragment interrupted by packet loss is abandoned rather than spliced across
    the hole, and the access unit it belonged to is marked incomplete.
    Reassembled NALs are scanned for embedded Annex B start codes (vendor
    quirk: some cameras leak start codes inside payloads).
    """
    fu = FragmentReassembler(stats)
    unit = NalAccessUnitAssembler(_H264_KEYFRAME_TYPES, _h264_nal_type)

    for pkt in packets:
        payload = pkt.payload
        nal_type = payload[0] & 0x1F
        damaged = pkt.lost_before > 0
        frame = bytearray()
        emitted: list[bytes] = []

        if 1 <= nal_type <= 23:
            fu.reset()
            emitted = _emit_nalu(frame, payload, stats)
            stats.total_nalus += 1

        elif nal_type == 24:  # STAP-A
            fu.reset()
            i = 1
            while i + 2 <= len(payload):
                sz = struct.unpack('>H', payload[i:i + 2])[0]
                i += 2
                if sz == 0 or i + sz > len(payload):
                    break
                emitted += _emit_nalu(frame, payload[i:i + sz], stats)
                stats.total_nalus += 1
                i += sz

        elif nal_type == 28:  # FU-A
            if len(payload) < 2:
                continue
            fu_hdr = payload[1]
            if (fu_hdr >> 7) & 1:  # start
                # Rebuild the original NAL header: NRI from the FU indicator,
                # type from the FU header.
                fu.start(bytes([(payload[0] & 0xE0) | (fu_hdr & 0x1F)]))
                # A hole *before* the start fragment doesn't damage this unit.
                fu.append(payload[2:])
            else:
                fu.append(payload[2:], lost_before=pkt.lost_before)
            if (fu_hdr >> 6) & 1:  # end
                nalu = fu.finish()
                if nalu is not None:
                    emitted = _emit_nalu(frame, nalu, stats)
                    stats.total_nalus += 1
                else:
                    unit.mark_damaged()

        else:
            # FU-B (29), STAP-B (25), MTAP16 (26), MTAP24 (27)
            stats.unsupported_nal_types[nal_type] += 1

        if frame:
            done = unit.add(emitted, bytes(frame), pkt.timestamp, damaged)
            if done is not None:
                stats.access_units += 1
                yield done
        elif damaged:
            unit.mark_damaged()

        if pkt.marker:
            done = unit.flush()
            if done is not None:
                stats.access_units += 1
                yield done

    if fu.in_progress:
        stats.incomplete_fu = 1
    done = unit.flush()
    if done is not None:
        stats.access_units += 1
        yield done


# ── H.265 depacketizer (RFC 7798) ────────────────────────────────────────────

def _hevc_nal_type(nalu: bytes) -> int:
    return (nalu[0] >> 1) & 0x3F


# IDR_W_RADL (19), IDR_N_LP (20), CRA_NUT (21) — the H.265 random-access points.
_HEVC_KEYFRAME_TYPES = frozenset({19, 20, 21})


def _access_units_h265(packets: Iterable[RtpPacket], stats: DepackStats,
                       sprop_max_don_diff: int = 0) -> Iterator[AccessUnit]:
    """Yield H.265 access units from ordered RTP packets.

    Handles:
      Type 0-47: single NAL unit → start code + split if embedded start codes
      Type 48 (AP): aggregation packet → split each + start codes
      Type 49 (FU): fragmentation unit → reassemble + split + start code

    Fragment reassembly goes through :class:`FragmentReassembler`, so a
    fragment interrupted by packet loss is abandoned rather than spliced across
    the hole. Reassembled NALs scanned for embedded Annex B start codes
    (vendor quirk).

    Args:
        packets: Ordered RTP packets from a source.
        stats: Caller-owned counters.
        sprop_max_don_diff: from SDP fmtp. When > 0 (RFC 7798 §4.4.2 /
            §4.4.3), DON-ordering fields are present in the wire format:
              AP: 16-bit DONL before first AU size, 8-bit DOND before
                  each subsequent AU size.
              FU: 16-bit DONL after FU header on START fragment only.
            Without this parameter the depacketizer reads DON bytes as
            payload (AP: random AU size → bounds-fail → 0 NALUs; FU:
            2 spurious bytes appended to the reassembled NAL).
    """
    fu = FragmentReassembler(stats)
    unit = NalAccessUnitAssembler(_HEVC_KEYFRAME_TYPES, _hevc_nal_type)
    donl_present = sprop_max_don_diff > 0

    for pkt in packets:
        payload = pkt.payload
        if len(payload) < 2:
            continue
        nal_type = (payload[0] >> 1) & 0x3F
        damaged = pkt.lost_before > 0
        frame = bytearray()
        emitted: list[bytes] = []

        if nal_type <= 47:
            fu.reset()
            emitted = _emit_nalu(frame, payload, stats)
            stats.total_nalus += 1

        elif nal_type == 48:  # AP
            fu.reset()
            i = 2
            au_index = 0
            while i + 2 <= len(payload):
                # RFC 7798 §4.4.2: under DONL mode, DONL (16-bit) precedes
                # first AU size; DOND (8-bit) precedes each subsequent AU.
                # Skip the DON byte(s) before reading size — but verify
                # bounds first so a truncated packet doesn't underflow.
                if donl_present:
                    if au_index == 0:
                        if i + 2 > len(payload):
                            break
                        i += 2  # skip DONL
                    else:
                        if i + 1 > len(payload):
                            break
                        i += 1  # skip DOND
                if i + 2 > len(payload):
                    break
                sz = struct.unpack('>H', payload[i:i + 2])[0]
                i += 2
                if sz == 0 or i + sz > len(payload):
                    break
                emitted += _emit_nalu(frame, payload[i:i + sz], stats)
                stats.total_nalus += 1
                i += sz
                au_index += 1

        elif nal_type == 49:  # FU
            if len(payload) < 3:
                continue
            fu_hdr = payload[2]
            start = (fu_hdr >> 7) & 1
            # RFC 7798 §4.4.3: DONL (16-bit) follows the FU header on
            # the START fragment only when sprop-max-don-diff > 0.
            data_offset = 3
            if donl_present and start:
                if len(payload) < 5:
                    continue
                data_offset = 5
            if start:
                # Rebuild the two-byte NAL header from the FU payload header.
                fu.start(bytes([(payload[0] & 0x81) | ((fu_hdr & 0x3F) << 1),
                                payload[1]]))
                fu.append(payload[data_offset:])
            else:
                fu.append(payload[data_offset:], lost_before=pkt.lost_before)
            if (fu_hdr >> 6) & 1:  # end
                nalu = fu.finish()
                if nalu is not None:
                    emitted = _emit_nalu(frame, nalu, stats)
                    stats.total_nalus += 1
                else:
                    unit.mark_damaged()

        else:
            # PACI (50) or other unsupported types
            stats.unsupported_nal_types[nal_type] += 1

        if frame:
            done = unit.add(emitted, bytes(frame), pkt.timestamp, damaged)
            if done is not None:
                stats.access_units += 1
                yield done
        elif damaged:
            unit.mark_damaged()

        if pkt.marker:
            done = unit.flush()
            if done is not None:
                stats.access_units += 1
                yield done

    if fu.in_progress:
        stats.incomplete_fu = 1
    done = unit.flush()
    if done is not None:
        stats.access_units += 1
        yield done


# ── MPEG-4 Part 2 depacketizer (RFC 3016) ────────────────────────────────────

# RFC 3016 / ISO 14496-2: a Video Object Plane — one coded frame — begins with
# this start code. Everything up to the next one is that frame.
_VOP_START_CODE = b"\x00\x00\x01\xb6"

# vop_coding_type occupies the top two bits of the byte after the start code:
# 00 = I, 01 = P, 10 = B, 11 = S. Only an I-VOP decodes standalone.
_I_VOP = 0


def _access_units_mpeg4(packets: Iterable[RtpPacket],
                        stats: DepackStats) -> Iterator[AccessUnit]:
    """Yield MPEG-4 Part 2 access units from ordered RTP packets.

    **Boundaries come from a VOP start-code scan, never the marker bit or a
    timestamp change.** RFC 3016 delimits by start code, and both alternatives
    mis-frame this codec: cameras set the marker inconsistently, so it
    over-splits and tears a VOP in half; and a single VOP can legally span
    several packets sharing one timestamp while two whole VOPs can arrive in a
    single packet, so timestamps under-split and fuse frames together.

    RFC 3016 has no fragmentation header — a VOP is simply cut at an arbitrary
    byte boundary — but it is still cross-packet reassembly, so it goes through
    :class:`FragmentReassembler` like every other codec. A VOP whose bytes are
    interrupted by a hole is abandoned rather than emitted with the gap closed
    up, which would look like a valid frame and decode to garbage.

    Config headers (VOS/VOL/GOV) preceding the first VOP are kept and emitted
    with it — the decoder needs them to initialize.
    """
    frag = FragmentReassembler(stats)
    config = bytearray()    # bytes seen before the first VOP start code
    hold = bytearray()      # trailing bytes that may be a partial start code
    unit_open = False
    unit_ts = 0

    def _emit() -> AccessUnit | None:
        data = frag.finish()
        if not data:
            return None
        keyframe = False
        idx = data.find(_VOP_START_CODE)
        header = idx + len(_VOP_START_CODE)
        if idx >= 0 and header < len(data):
            keyframe = (data[header] >> 6) == _I_VOP
        stats.access_units += 1
        return AccessUnit(timestamp=unit_ts, data=data,
                          keyframe=keyframe, complete=True)

    for pkt in packets:
        # Prepend the held tail so a start code straddling the packet join is
        # seen whole before any of its bytes are committed to a unit.
        buf = bytes(hold) + pkt.payload
        hold = bytearray()
        lost = pkt.lost_before
        pos = 0

        while True:
            idx = buf.find(_VOP_START_CODE, pos)
            if idx < 0:
                break
            if unit_open:
                frag.append(buf[pos:idx], lost_before=lost)
                lost = 0
                done = _emit()
                if done is not None:
                    yield done
                frag.start(_VOP_START_CODE)
            else:
                config.extend(buf[pos:idx])
                frag.start(bytes(config) + _VOP_START_CODE)
                config = bytearray()
                unit_open = True
            unit_ts = pkt.timestamp
            pos = idx + len(_VOP_START_CODE)

        # Commit everything except a possible partial start code at the end.
        keep = min(len(_VOP_START_CODE) - 1, len(buf) - pos)
        commit = len(buf) - keep
        if commit > pos:
            if unit_open:
                frag.append(buf[pos:commit], lost_before=lost)
            else:
                config.extend(buf[pos:commit])
        elif lost and unit_open:
            # The hole is real even though this packet contributed no committed
            # bytes yet; the unit still cannot be trusted.
            frag.append(b"", lost_before=lost)
        hold = bytearray(buf[commit:])

    if unit_open:
        if hold:
            frag.append(bytes(hold))
        done = _emit()
        if done is not None:
            yield done


# ── MJPEG RTP depacketizer (RFC 2435) ─────────────────────────────────────────

# Standard JPEG Huffman tables (Annex K) — needed for RFC 2435 reassembly
# since the RTP payload only carries scan data, not the JFIF header.
_DC_LUMA_BITS = bytes([0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0])
_DC_LUMA_VALS = bytes(range(12))
_DC_CHROMA_BITS = bytes([0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0])
_DC_CHROMA_VALS = bytes(range(12))
_AC_LUMA_BITS = bytes([0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,0x7d])
_AC_LUMA_VALS = bytes([
    0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
    0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
    0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
    0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
    0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
    0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
    0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
    0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
    0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
    0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
    0xf9,0xfa,
])
_AC_CHROMA_BITS = bytes([0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,0x77])
_AC_CHROMA_VALS = bytes([
    0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,
    0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,
    0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,
    0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,
    0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,
    0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,
    0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,
    0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,
    0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,
    0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
    0xf9,0xfa,
])


def _build_dht() -> bytes:
    """Build DHT (Define Huffman Table) markers with standard JPEG tables."""
    out = bytearray()
    for cls_id, bits, vals in [
        (0x00, _DC_LUMA_BITS, _DC_LUMA_VALS),
        (0x01, _DC_CHROMA_BITS, _DC_CHROMA_VALS),
        (0x10, _AC_LUMA_BITS, _AC_LUMA_VALS),
        (0x11, _AC_CHROMA_BITS, _AC_CHROMA_VALS),
    ]:
        out.extend(b'\xff\xc4')
        out.extend(struct.pack('>H', 2 + 1 + 16 + len(vals)))
        out.append(cls_id)
        out.extend(bits)
        out.extend(vals)
    return bytes(out)


_STANDARD_DHT = _build_dht()


def _access_units_mjpeg(packets: Iterable[RtpPacket],
                        stats: DepackStats) -> Iterator[AccessUnit]:
    """Yield one complete JFIF per frame from RFC 2435 RTP-JPEG packets.

    Each RTP packet has an 8-byte main header:
      type_specific(1) + fragment_offset(3) + type(1) + Q(1) + width/8(1) + height/8(1)
    Optionally followed by restart marker header (types 64-127) and
    quantization table header (Q >= 128, first fragment only).

    Frame boundary is the marker bit or a timestamp change — RFC 2435 puts one
    JFIF per timestamp. Every JPEG frame is independently decodable, so every
    access unit is a keyframe.

    Scan data is reassembled through :class:`FragmentReassembler`, so a frame
    interrupted by loss is abandoned rather than emitted with the hole closed
    up. A JFIF spliced across a gap is still a structurally valid JPEG — it
    decodes, it just decodes wrong — which is precisely the failure that has no
    other symptom.

    Fragment offsets are also checked for continuity: a jump with no missing
    packet means the sender skipped scan data, which damages the frame just as
    surely as a lost packet.
    """
    frag = FragmentReassembler(stats)
    qtables: bytes | None = None
    width = height = 0
    jpeg_type = 0
    timestamp = 0
    next_offset = 0
    collecting = False

    def _frame() -> AccessUnit | None:
        scan = frag.finish()
        if not scan or width == 0:
            return None
        stats.access_units += 1
        return AccessUnit(timestamp=timestamp,
                          data=_build_jfif(scan, qtables, jpeg_type, width, height),
                          keyframe=True, complete=True)

    for pkt in packets:
        payload = pkt.payload
        if len(payload) < 8:
            continue

        if collecting and pkt.timestamp != timestamp:
            done = _frame()
            if done is not None:
                yield done
            collecting = False
            qtables, next_offset = None, 0

        timestamp = pkt.timestamp
        frag_offset = (payload[1] << 16) | (payload[2] << 8) | payload[3]
        jpeg_type = payload[4]
        q = payload[5]
        width = payload[6] * 8
        height = payload[7] * 8
        pos = 8

        # Restart marker header (types 64-127): 4 extra bytes
        if 64 <= jpeg_type <= 127:
            pos += 4
            if pos > len(payload):
                continue

        # Quantization tables (Q >= 128, first fragment only)
        if q >= 128 and frag_offset == 0:
            if pos + 4 > len(payload):
                continue
            qt_length = struct.unpack('>H', payload[pos + 2:pos + 4])[0]
            pos += 4
            if pos + qt_length <= len(payload):
                qtables = payload[pos:pos + qt_length]
                pos += qt_length

        scan = payload[pos:]
        if frag_offset == 0:
            # First fragment of a frame. A hole *before* it belongs to the
            # previous frame, so this one starts clean.
            frag.start(b"")
            frag.append(scan)
            collecting = True
            next_offset = len(scan)
        else:
            # Either a lost packet or a skipped scan range damages the frame.
            gap = pkt.lost_before or (1 if frag_offset != next_offset else 0)
            frag.append(scan, lost_before=gap)
            next_offset = frag_offset + len(scan)

        if pkt.marker:
            done = _frame()
            if done is not None:
                yield done
            collecting = False
            qtables, next_offset = None, 0

    if collecting:
        done = _frame()
        if done is not None:
            yield done


def _build_jfif(jpeg_data: bytes, qtables: bytes | None,
                jpeg_type: int, width: int, height: int) -> bytes:
    """Assemble SOI + DQT + SOF0 + DHT + SOS + scan data + EOI.

    RFC 2435 carries only scan data on the wire, so the JFIF headers are
    reconstructed here — including the standard Annex K Huffman tables, which
    the RTP payload never carries.
    """
    result = bytearray()
    result.extend(b'\xff\xd8')  # SOI

    # DQT
    if qtables and len(qtables) >= 64:
        result.extend(b'\xff\xdb')
        result.extend(struct.pack('>H', 2 + 1 + 64))
        result.append(0x00)
        result.extend(qtables[:64])
        if len(qtables) >= 128:
            result.extend(b'\xff\xdb')
            result.extend(struct.pack('>H', 2 + 1 + 64))
            result.append(0x01)
            result.extend(qtables[64:128])

    # SOF0
    h_samp = 0x22 if jpeg_type == 0 else 0x21
    result.extend(b'\xff\xc0')
    result.extend(struct.pack('>H', 2 + 1 + 2 + 2 + 1 + 3 * 3))  # length
    result.append(8)  # precision
    result.extend(struct.pack('>HH', height, width))
    result.append(3)  # components
    result.extend(bytes([1, h_samp, 0]))  # Y
    result.extend(bytes([2, 0x11, 1]))    # Cb
    result.extend(bytes([3, 0x11, 1]))    # Cr

    # DHT
    result.extend(_STANDARD_DHT)

    # SOS
    result.extend(b'\xff\xda')
    result.extend(struct.pack('>H', 2 + 1 + 3 * 2 + 3))
    result.append(3)  # components
    result.extend(bytes([1, 0x00, 2, 0x11, 3, 0x11]))  # component selectors
    result.extend(bytes([0, 63, 0]))  # Ss, Se, Ah|Al

    result.extend(jpeg_data)
    result.extend(b'\xff\xd9')  # EOI
    return bytes(result)


# ── Dispatch ─────────────────────────────────────────────────────────────────
#
# One entry per codec. Each builder owns its own access-unit boundary rule —
# there is deliberately no shared splitter that MPEG-4 could be routed through
# by accident.
#
# **A row here is necessary and nowhere near sufficient.** It buys dispatch and,
# via PYAV_CODEC_NAMES, loss-conformance coverage. It buys no *reachability*:
# the codec is still unroutable from SDP, unofferable over WHEP, and refused by
# every container. VP8 shipped with three of those unset and every one of its
# own tests green. The full list is `docs/transports.md` §26e — SDP_TO_PYAV,
# CONTAINERS_BY_CODEC (codec/_container.py), WHEP_CODECS
# (transports/_whep_codecs.py), and DECODER_NAMES above if the decoder answers
# to a different name.


@dataclass(frozen=True, slots=True)
class CodecSpec:
    """What the dispatch — and the conformance suite — needs to know.

    Three facts, each with exactly one consumer, kept beside the builder so they
    cannot drift from it:

    Attributes:
        kind: ``"video"`` or ``"audio"``. ``snap`` refuses anything but video,
            and it has to refuse it *by name*: every audio unit is a keyframe,
            so ``has_usable_keyframe`` is trivially satisfied and an audio codec
            would sail through collection before dying in the picture decoder.
        pyav: The PyAV codec name for decoding and muxing. Usually the key
            itself; it diverges where one PyAV codec has two RTP encapsulations.
        builder: Yields :class:`AccessUnit` from ordered packets.
        reassembles: Whether this codec joins bytes across packets. It selects
            which loss contract applies — splice-prevention for the codecs that
            do, timeline-gap preservation for the packet-aligned ones — and
            ``tests/test_loss_conformance.py`` keys off it so neither group can
            be quietly left untested.
    """

    kind: str
    pyav: str
    builder: Callable[..., Iterator[AccessUnit]]
    reassembles: bool


_CODEC_SPECS: dict[str, CodecSpec] = {
    "h264": CodecSpec("video", "h264", _access_units_h264, True),
    "hevc": CodecSpec("video", "hevc", _access_units_h265, True),
    "mpeg4": CodecSpec("video", "mpeg4", _access_units_mpeg4, True),
    "mjpeg": CodecSpec("video", "mjpeg", _access_units_mjpeg, True),
    # VP8 fragments a frame across packets, so it takes the splice contract.
    "vp8": CodecSpec("video", "vp8", access_units_vp8, True),
    "vp9": CodecSpec("video", "vp9", access_units_vp9, True),
    # AV1 reassembles OBUs across packets, so splice contract too.
    "av1": CodecSpec("video", "av1", access_units_av1, True),
    "pcm_mulaw": CodecSpec("audio", "pcm_mulaw", access_units_packet_aligned, False),
    "pcm_alaw": CodecSpec("audio", "pcm_alaw", access_units_packet_aligned, False),
    "adpcm_g726": CodecSpec("audio", "adpcm_g726", access_units_packet_aligned, False),
    "adpcm_g726le": CodecSpec("audio", "adpcm_g726le", access_units_packet_aligned,
                              False),
    "opus": CodecSpec("audio", "opus", access_units_packet_aligned, False),
    # Both AAC encapsulations fragment an oversized access unit across
    # packets, so both take the splice contract rather than the gap one.
    "aac": CodecSpec("audio", "aac", access_units_mpeg4_generic, True),
    "aac_latm": CodecSpec("audio", "aac_latm", access_units_latm, True),
}


def _spec(codec: str) -> CodecSpec | None:
    return _CODEC_SPECS.get(PYAV_CODEC_NAMES.get(codec, codec))


def codec_kind(codec: str) -> str | None:
    """``"video"``, ``"audio"``, or ``None`` for a codec depackr cannot read."""
    spec = _spec(codec)
    return spec.kind if spec else None


def codec_reassembles(codec: str) -> bool:
    """Whether this codec joins bytes across packets. See :class:`CodecSpec`."""
    spec = _spec(codec)
    return bool(spec and spec.reassembles)


def pyav_codec_name(codec: str) -> str | None:
    """The PyAV name to decode or mux this codec with."""
    spec = _spec(codec)
    return spec.pyav if spec else None


# ── Audio track resolution from SDP ──────────────────────────────────────────
#
# Video needs almost nothing from SDP: a codec name, and a clock rate that is
# 90000 unless told otherwise. Audio needs three things a decoder cannot run
# without, and two of them hide inside the *encoding name* rather than being
# attributes of their own.

#: G.726 bitrate suffix → bits per ADPCM codeword. Spelt out rather than
#: computed from ``kbps // 8``, because arithmetic would silently accept
#: ``G726-33`` and hand the decoder a code size that is merely plausible. RFC
#: 3551 §4.5.4 defines these four and no others.
_G726_CODE_SIZES = {"16": 2, "24": 3, "32": 4, "40": 5}


@dataclass(frozen=True, slots=True)
class AudioFormat:
    """Everything an audio track's decoder and muxer need, resolved from SDP.

    Attributes:
        codec: Registry key — the depacketizer and the PyAV codec.
        name: The SDP encoding name exactly as sent (``"G726-32"``), kept for
            reporting so a result says what the server called it rather than
            what we mapped it to.
        payload_type: Which RTP payload type carries it. This is the *selector*
            — for WHEP it picks the collector bucket, for RTSP it identifies
            the track.
        clock_rate: Sample rate. Also the timestamp timebase denominator.
        channels: 1 unless ``a=rtpmap`` says otherwise.
        code_size: G.726 bits per sample, 0 for codecs where it is meaningless.
            The G.726 decoder refuses to open without it and there is no other
            source for it — a wrong value decodes to noise of the correct
            duration rather than erroring.
    """

    codec: str
    name: str
    payload_type: int
    clock_rate: int
    channels: int
    code_size: int = 0
    #: AAC's AudioSpecificConfig, from the fmtp ``config=`` blob. Not on the
    #: wire in either encapsulation — the audio twin of H.264's sprop, and it
    #: fails the same way: without it a decoder has nothing to initialize from
    #: and a stream-copy mux rejects every packet.
    config: bytes = b""
    #: RFC 3640 AU-header field widths, from fmtp. Meaningless for the rest.
    size_length: int = 0
    index_length: int = 0
    index_delta_length: int = 0


def _audio_codec_key(name: str) -> tuple[str, int] | None:
    """Map an SDP encoding name to ``(registry key, code size)``.

    **The G.726 mapping is the opposite of what the names suggest, and that is
    not a typo.** Plain ``G726-32`` (RFC 3551) is ffmpeg's ``g726le``, the
    right-justified packing; ``AAL2-G726-32`` (RFC 5391) is ffmpeg's ``g726``,
    the left-justified ITU layout.

    Reading the names the obvious way round — ``g726`` for ``G726-*``, the
    ``le`` variant for the other — is what shipped here first, and it produced
    audio that decoded without error, at the correct length, with healthy
    entropy and plausible silence runs, and sounded wrong. It was caught on a
    live camera only by comparing spectra against a known-correct decode.

    Confirmed by measurement rather than by reading: ffmpeg's own RTSP client
    resolves an ``a=rtpmap`` of ``AAL2-G726-32`` to ``adpcm_g726``, and one of
    ``G726-16`` to ``adpcm_g726le``. ``tests/test_audio_g726_packing.py`` pins
    both directions against ffmpeg's encoder as the oracle, because nothing
    downstream of a wrong choice here can detect one.
    """
    upper = name.upper()
    direct = SDP_TO_PYAV.get(upper)
    if direct is not None and codec_kind(direct) == "audio":
        return direct, 0

    if upper == "MPEG4-GENERIC":
        return "aac", 0
    if upper == "MP4A-LATM":
        return "aac_latm", 0

    aal2 = upper.startswith("AAL2-")
    body = upper[5:] if aal2 else upper
    if body.startswith("G726-"):
        code_size = _G726_CODE_SIZES.get(body[5:])
        if code_size is not None:
            return ("adpcm_g726" if aal2 else "adpcm_g726le"), code_size
    return None


def _hex_config(value: str | None) -> bytes:
    """The fmtp ``config=`` blob, which is hex rather than base64.

    A different encoding from H.264's sprop for no reason anyone remembers, and
    a trap worth naming: base64-decoding it succeeds often enough to look like
    it worked.
    """
    if not value:
        return b""
    try:
        return bytes.fromhex(value.strip())
    except ValueError:
        return b""


def _int_or(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def audio_format_from_sdp(sdp: dict | None) -> AudioFormat | None:
    """The audio track's decoder configuration, or ``None`` if there isn't one.

    ``None`` covers three cases that are all the same answer to the caller:
    no audio section, an audio section advertising a codec depackr has no
    depacketizer for, and a malformed one. Guessing at any of them would produce
    access units nothing can decode, which is worse than reporting no audio.

    Every payload type in the section is considered, not just the m-line's
    first, for the reason the WHEP answer taught us: a section can list more
    than one and the useful entry need not be at the front. The m-line's own
    payload type wins when it resolves.
    """
    audio = (sdp or {}).get("audio") or {}
    rtpmaps: dict = audio.get("rtpmaps") or {}
    if not rtpmaps:
        return None

    try:
        preferred = int(audio.get("payload_type", "-1"))
    except (TypeError, ValueError):
        preferred = -1
    order = sorted(rtpmaps, key=lambda pt: (pt != preferred, pt))

    for payload_type in order:
        entry = rtpmaps[payload_type] or {}
        name = entry.get("name") or ""
        resolved = _audio_codec_key(name)
        if resolved is None:
            continue
        codec, code_size = resolved
        fmtp = audio.get("format_params") or {}
        return AudioFormat(
            codec=codec,
            name=name,
            payload_type=payload_type,
            clock_rate=int(entry.get("clock_rate") or 8000),
            channels=int(entry.get("channels") or 1),
            code_size=code_size,
            config=_hex_config(fmtp.get("config")),
            # RFC 3640 §4.1 gives no defaults; these are the AAC-hbr values
            # every camera and every RFC example uses, and a stream that meant
            # something else says so in its fmtp.
            size_length=_int_or(fmtp.get("sizeLength"), 13),
            index_length=_int_or(fmtp.get("indexLength"), 3),
            index_delta_length=_int_or(fmtp.get("indexDeltaLength"), 3),
        )
    return None


def iter_access_units(packets: Iterable[RtpPacket], codec: str,
                      stats: DepackStats,
                      sprop_max_don_diff: int = 0,
                      audio_format: AudioFormat | None = None
                      ) -> Iterator[AccessUnit]:
    """Yield :class:`AccessUnit` frames from an ordered packet stream.

    The canonical depacketization path. Hand it packets from any source; the
    per-codec builder applies that codec's own boundary rule.

    Args:
        packets: Ordered :class:`RtpPacket` stream, from
            :func:`~depackr.depacketize.source.interleaved_source` or
            :func:`~depackr.depacketize.source.datagram_source`.
        codec: PyAV codec name ("h264", "hevc", "mpeg4", "mjpeg").
        stats: Caller-owned counters. A generator's counters aren't final until
            it is drained, so the caller holds the reference rather than
            receiving them on return.
        sprop_max_don_diff: HEVC DON-ordering parameter (RFC 7798 §7.1).

    Yields:
        Access units in stream order. Nothing at all for an unsupported codec.
    """
    spec = _spec(codec)
    if spec is None:
        return
    if spec.builder is _access_units_h265:
        yield from spec.builder(packets, stats,
                                sprop_max_don_diff=sprop_max_don_diff)
    elif spec.builder is access_units_mpeg4_generic and audio_format is not None:
        yield from spec.builder(packets, stats,
                                size_length=audio_format.size_length,
                                index_length=audio_format.index_length,
                                index_delta_length=audio_format.index_delta_length)
    else:
        yield from spec.builder(packets, stats)


def depacketize_packets(packets: Iterable[RtpPacket], codec: str,
                        stats: DepackStats,
                        sprop_max_don_diff: int = 0) -> bytes | None:
    """Depacketize an ordered packet stream to a flat elementary stream.

    Convenience over :func:`iter_access_units` for callers that want one blob
    rather than frames. Returns ``None`` if the codec is unsupported — the
    distinction between "unsupported" and "produced nothing" is why this can't
    simply join an empty generator.
    """
    if _spec(codec) is None:
        return None
    return b"".join(au.data for au in iter_access_units(
        packets, codec, stats, sprop_max_don_diff=sprop_max_don_diff))


def _depacketize_with_stats(raw: bytes, codec: str,
                            sprop_max_don_diff: int = 0) -> tuple[bytes | None, DepackStats]:
    """Depacketize interleaved TCP bytes, returning ``(stream | None, stats)``.

    The race-free path for the RTSP transport: the stats belong to the returned
    tuple, not to any shared slot. ``depacketize()`` wraps this and additionally
    publishes them via the per-context slot for ``get_last_stats()``.
    """
    stats = DepackStats()
    es = depacketize_packets(interleaved_source(raw, stats=stats), codec, stats,
                             sprop_max_don_diff=sprop_max_don_diff)
    return es, stats


def depacketize(raw: bytes, codec: str, sprop_max_don_diff: int = 0) -> bytes | None:
    """Depacketize RTP interleaved TCP data to an elementary video stream.

    Args:
        raw: Raw bytes from the TCP socket after PLAY.
        codec: PyAV codec name ("h264", "hevc", "mpeg4", "mjpeg").
        sprop_max_don_diff: SDP fmtp parameter for HEVC (RFC 7798 §7.1).
            When > 0, HEVC AP packets carry DONL/DOND ordering bytes and
            HEVC FU START fragments carry a 16-bit DONL. Ignored for
            non-HEVC codecs. Default 0 = no DON-ordering fields, which is
            the common case — DON ordering is rare.

    Returns:
        Elementary stream bytes, or None if codec is unsupported.

    Side effect: publishes the call's DepackStats into a per-context slot so
    ``get_last_stats()`` reflects this call. For race-free access in concurrent
    code, use ``_depacketize_with_stats`` and read the returned stats directly.
    """
    es, stats = _depacketize_with_stats(raw, codec, sprop_max_don_diff=sprop_max_don_diff)
    _set_last_stats(stats)
    return es


def codec_supported(codec: str, kind: str | None = None) -> bool:
    """True if there is an access-unit builder for this codec name.

    Args:
        codec: Codec name or accepted alias.
        kind: Restrict to ``"video"`` or ``"audio"``. Callers with a
            single-kind slot should pass it: this function gates
            ``capture_clip``'s video argument, and answering ``True`` for an
            audio codec there just moves the failure one function further out,
            into the muxer, where it reads as a mux bug.
    """
    spec = _spec(codec)
    return spec is not None and (kind is None or spec.kind == kind)
