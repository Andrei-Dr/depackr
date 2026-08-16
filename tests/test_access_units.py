"""Access-unit framing — boundary detection is per codec, not one rule.

| Codec        | Boundary                    | Why                                    |
|--------------|-----------------------------|----------------------------------------|
| H.264/H.265  | marker bit, or ts change    | RFC 6184 §5.1 / 7798 §4.1              |
| MJPEG        | marker bit, or ts change    | RFC 2435 — one JFIF per timestamp      |
| MPEG-4 Pt 2  | VOP start-code scan         | RFC 3016 delimits by start code        |

The MPEG-4 cases below are the ones that matter most: they fail against a
concatenate-everything implementation *and* against the marker/ts rule the
NAL codecs use, so they pin the one place the old flat-blob behavior could
survive wearing new clothes.
"""
from __future__ import annotations

from synth import interleave, make_fu_a_payload, make_rtp_pkt

from depackr.depacketize.access import AccessUnit
from depackr.depacketize.codecs import iter_access_units
from depackr.depacketize.source import interleaved_source
from depackr.depacketize.stats import DepackStats


def _aus(raw: bytes, codec: str, **kw) -> list[AccessUnit]:
    stats = DepackStats()
    return list(iter_access_units(interleaved_source(raw, stats=stats), codec,
                                  stats=stats, **kw))


# ── MPEG-4 Part 2: start-code scan, never marker/ts ──────────────────────────

VOS = b"\x00\x00\x01\xb0\xf5"          # visual object sequence header
VOL = b"\x00\x00\x01\x20\x08\x48\x40"  # video object layer header

I_VOP, P_VOP, B_VOP = 0, 1, 2


def vop(coding_type: int, body: bytes = b"\x11" * 20) -> bytes:
    """A VOP: start code 00 00 01 B6, then vop_coding_type in the top 2 bits."""
    return b"\x00\x00\x01\xb6" + bytes([(coding_type << 6) | 0x1a]) + body


def test_mpeg4_splits_two_vops_carried_in_one_packet():
    """The discriminating case.

    Two whole VOPs in a single RTP packet, same timestamp, marker unset.
    A concatenate-only depacketizer yields one blob; the marker/ts rule also
    yields one AU (nothing changed). Only a start-code scan finds the boundary.
    """
    raw = interleave([vop(I_VOP, b"\xaa" * 20) + vop(P_VOP, b"\xbb" * 20)])

    aus = _aus(raw, "mpeg4")

    assert len(aus) == 2, "VOP boundary inside one packet was not detected"
    assert aus[0].data.startswith(b"\x00\x00\x01\xb6")
    assert b"\xaa" * 20 in aus[0].data
    assert b"\xbb" * 20 in aus[1].data
    assert b"\xbb" not in aus[0].data, "second VOP leaked into the first AU"


def test_mpeg4_ignores_the_marker_bit_for_boundaries():
    """Cameras set the marker inconsistently; RFC 3016 doesn't delimit by it.
    A marker in the middle of a VOP must not split it."""
    body_a = vop(I_VOP, b"\xaa" * 30)
    raw = (make_rtp_pkt(payload=body_a[:20], seq=1, timestamp=900, marker=1)
           + make_rtp_pkt(payload=body_a[20:], seq=2, timestamp=900, marker=0)
           + make_rtp_pkt(payload=vop(P_VOP, b"\xbb" * 20), seq=3, timestamp=1800))

    aus = _aus(raw, "mpeg4")

    assert len(aus) == 2
    assert b"\xaa" * 30 in aus[0].data, "a mid-VOP marker bit tore the VOP in half"


def test_mpeg4_vop_spanning_several_packets_is_one_access_unit():
    payload = vop(I_VOP, b"\xcd" * 60)
    raw = interleave([payload[:25], payload[25:50], payload[50:]], timestamp=900)

    aus = _aus(raw, "mpeg4")

    assert len(aus) == 1
    assert aus[0].data == payload


def test_mpeg4_config_headers_ride_with_the_first_vop():
    """VOS/VOL precede the first VOP and the decoder needs them with it."""
    raw = interleave([VOS + VOL + vop(I_VOP)])

    aus = _aus(raw, "mpeg4")

    assert len(aus) == 1
    assert aus[0].data.startswith(VOS)
    assert VOL in aus[0].data


def test_mpeg4_i_vop_is_a_keyframe_and_p_vop_is_not():
    """Replaces _scan_for_keyframe's unconditional True for MPEG-4, which
    reported every P-VOP as a keyframe and handed capture an undecodable
    inter-frame."""
    raw = interleave([vop(I_VOP)]) + interleave([vop(P_VOP)], start_seq=2)

    aus = _aus(raw, "mpeg4")

    assert [au.keyframe for au in aus] == [True, False]


def test_mpeg4_b_vop_is_not_a_keyframe():
    raw = interleave([vop(B_VOP)])
    assert _aus(raw, "mpeg4")[0].keyframe is False


def test_mpeg4_carries_the_timestamp_of_the_packet_the_vop_started_in():
    raw = (make_rtp_pkt(payload=vop(I_VOP, b"\xaa" * 20), seq=1, timestamp=900)
           + make_rtp_pkt(payload=vop(P_VOP, b"\xbb" * 20), seq=2, timestamp=4500))

    aus = _aus(raw, "mpeg4")

    assert [au.timestamp for au in aus] == [900, 4500]


# ── H.264: marker bit or timestamp change ────────────────────────────────────

SPS = b"\x67\x42\x00\x1f\x96\x54"
PPS = b"\x68\xee\x31\xb2\x1b"
IDR = b"\x65" + b"\x11" * 40
SLICE = b"\x41" + b"\x22" * 40


def test_h264_groups_nals_sharing_a_timestamp_into_one_access_unit():
    raw = interleave([SPS, PPS, IDR], timestamp=900)

    aus = _aus(raw, "h264")

    assert len(aus) == 1
    assert aus[0].data.count(b"\x00\x00\x00\x01") == 3
    assert aus[0].timestamp == 900


def test_h264_splits_on_a_timestamp_change():
    raw = (interleave([SPS, PPS, IDR], timestamp=900)
           + interleave([SLICE], start_seq=4, timestamp=4500))

    aus = _aus(raw, "h264")

    assert [au.timestamp for au in aus] == [900, 4500]
    assert [au.keyframe for au in aus] == [True, False]


def test_h264_splits_on_the_marker_bit_even_without_a_timestamp_change():
    """Some encoders reuse a timestamp across frames; the marker is the spec
    signal (RFC 6184 §5.1) and has to be honored on its own."""
    raw = (interleave([SPS, IDR], timestamp=900, marker_on_last=True)
           + interleave([SLICE], start_seq=3, timestamp=900))

    aus = _aus(raw, "h264")

    assert len(aus) == 2


def test_h264_last_access_unit_is_flushed_at_end_of_stream():
    """No marker, no following timestamp — the final AU must still come out."""
    raw = interleave([SPS, PPS, IDR], timestamp=900)
    assert len(_aus(raw, "h264")) == 1


def test_h264_access_unit_is_marked_incomplete_when_loss_touches_it():
    """SPS and PPS arrive cleanly, then the IDR's fragments are interrupted by
    a hole. The AU therefore exists but is missing its slice data — it must not
    claim to be complete.

    The SPS/PPS are load-bearing *in the test*: without them the dropped
    fragment leaves no AU at all, and `all(... for au in [])` passes vacuously
    while proving nothing.
    """
    payloads = [
        SPS,
        PPS,
        make_fu_a_payload(start=True, end=False, payload_data=b"\x11" * 200),
        make_fu_a_payload(start=False, end=False, payload_data=b"\x22" * 200),
        make_fu_a_payload(start=False, end=True, payload_data=b"\x44" * 200),
    ]
    # Sequence 5 never arrives.
    raw = b"".join(make_rtp_pkt(payload=p, seq=s, timestamp=900)
                   for p, s in zip(payloads, (1, 2, 3, 4, 6), strict=True))

    aus = _aus(raw, "h264")

    assert len(aus) == 1, "no AU produced — the assertion below would be vacuous"
    assert aus[0].complete is False, \
        "an AU a dropped fragment touched reported itself as complete"
    assert b"\x11" * 200 not in aus[0].data, "spliced the fragment across the hole"


def test_h264_clean_access_unit_is_complete():
    raw = interleave([SPS, PPS, IDR], timestamp=900)
    assert _aus(raw, "h264")[0].complete is True


# ── H.265 ────────────────────────────────────────────────────────────────────

HEVC_VPS = b"\x40\x01\x0c\x01\xff\xff"
HEVC_SPS = b"\x42\x01\x01\x01\x60\x00"
HEVC_IDR_W_RADL = b"\x26\x01" + b"\x11" * 40   # nal type 19
HEVC_TRAIL_R = b"\x02\x01" + b"\x22" * 40      # nal type 1


def test_hevc_groups_by_timestamp_and_detects_idr():
    raw = (interleave([HEVC_VPS, HEVC_SPS, HEVC_IDR_W_RADL], timestamp=900)
           + interleave([HEVC_TRAIL_R], start_seq=4, timestamp=4500))

    aus = _aus(raw, "hevc")

    assert [au.timestamp for au in aus] == [900, 4500]
    assert [au.keyframe for au in aus] == [True, False]


# ── MJPEG: one JFIF per frame, and more than one of them ─────────────────────

def _jpeg_rtp_payload(frag_offset: int, *, q: int = 255, width8: int = 80,
                      height8: int = 60, scan: bytes = b"\xab" * 40,
                      with_qtables: bool = False) -> bytes:
    hdr = bytes([0, (frag_offset >> 16) & 0xFF, (frag_offset >> 8) & 0xFF,
                 frag_offset & 0xFF, 0, q, width8, height8])
    if with_qtables and frag_offset == 0 and q >= 128:
        hdr += bytes([0, 0]) + len(b"\x10" * 64).to_bytes(2, "big") + b"\x10" * 64
    return hdr + scan


def test_mjpeg_emits_every_frame_not_just_the_first():
    """The old depacketizer hard-broke on the first marker bit, so it could
    structurally only ever produce one frame no matter how long the window."""
    frames = []
    for i, ts in enumerate((900, 4500, 8100)):
        frames.append(make_rtp_pkt(
            payload=_jpeg_rtp_payload(0, with_qtables=True,
                                      scan=bytes([0xa0 + i]) * 40),
            seq=i + 1, timestamp=ts, marker=1))
    aus = _aus(b"".join(frames), "mjpeg")

    assert len(aus) == 3, "MJPEG still capped at a single frame"
    assert all(au.data.startswith(b"\xff\xd8") for au in aus)
    assert all(au.data.endswith(b"\xff\xd9") for au in aus)
    assert [au.timestamp for au in aus] == [900, 4500, 8100]


def test_mjpeg_frames_are_all_keyframes():
    raw = make_rtp_pkt(payload=_jpeg_rtp_payload(0, with_qtables=True),
                       seq=1, timestamp=900, marker=1)
    assert _aus(raw, "mjpeg")[0].keyframe is True


# ── dispatch ─────────────────────────────────────────────────────────────────

def test_unsupported_codec_yields_nothing():
    assert _aus(interleave([SPS]), "theora") == []
