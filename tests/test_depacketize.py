"""Tests for the RTP depacketization core + wire diagnostics.

Synthesizes the canonical X-bit extension case at the wire
level and verifies the parser skips extension headers, extracts ES bytes, and
emits a useful diagnostic dict on failure.
"""
from __future__ import annotations

import base64
import struct

from synth import (
    build_xbit_extension_raw,
    interleave,
    make_fu_a_payload,
    make_rtp_pkt,
)

from depackr.codec.capture import build_extradata_from_sprop
from depackr.depacketize import (
    depacketize,
    diagnose_rtp,
    get_last_stats,
    iter_rtp_payloads,
)
from depackr.depacketize.codecs import (
    PYAV_CODEC_NAMES,
    SDP_TO_PYAV,
    _depacketize_with_stats,
    codec_kind,
)


def test_iter_rtp_payloads_skips_extension_header():
    raw = build_xbit_extension_raw(5)
    payloads = list(iter_rtp_payloads(raw))
    assert len(payloads) == 5
    assert payloads[0][0][0] == 0x67, "X-bit extension not skipped (NAL byte should be 0x67 SPS)"


def test_iter_rtp_payloads_handles_csrc_list():
    # CC=2 means 8 bytes of CSRC list before payload
    raw = make_rtp_pkt(cc=2, payload=b'\x68\xee\x31\xb2')  # PPS-like
    payloads = list(iter_rtp_payloads(raw))
    assert len(payloads) == 1
    assert payloads[0][0][0] == 0x68, "CSRC list not skipped"


def test_iter_rtp_payloads_clamps_overlarge_padding():
    # P-bit set but pad_len > payload size. Pre-fix this produced negative bounds.
    pkt = make_rtp_pkt(p_bit=1, payload=b'\xab\xcd\xff')  # last byte 0xff = pad=255
    payloads = list(iter_rtp_payloads(pkt))
    assert isinstance(payloads, list)


def test_depacketize_h264_emits_es_bytes_for_xbit_extension():
    raw = build_xbit_extension_raw(5)
    es = depacketize(raw, 'h264')
    assert es is not None
    assert len(es) > 0, "depacketize emitted 0 ES bytes — X-bit fix may be regressed"


def test_depacketize_unsupported_codec_returns_none():
    assert depacketize(b'\x00' * 32, 'theora') is None


# ── the SDP registry guard ───────────────────────────────────────────────────

def test_every_video_codec_is_reachable_from_an_sdp_name():
    """A depacketizer nothing can route to is a depacketizer nobody can use.

    `SDP_TO_PYAV` is how an rtpmap name becomes a codec format, so a video
    codec missing from it depacketizes perfectly and is never selected:
    `validate` still passes (it only needs packets to arrive) while `clip`
    returns `unknown_codec`. The split is why this went unnoticed for VP8 —
    the failure is in resolution, not in the codec, and the codec's own tests
    are all green.

    Video only. Audio names carry a bitrate or a mode (`G726-32`,
    `MPEG4-GENERIC`), so they resolve through `sdp_audio_codec()` rather than
    by a row per variant here.
    """
    reachable = set(SDP_TO_PYAV.values())
    unreachable = sorted(
        codec for codec in set(PYAV_CODEC_NAMES.values())
        if codec_kind(codec) == "video" and codec not in reachable
    )

    assert not unreachable, (
        f"video codecs with no SDP name: {unreachable} — add a row to "
        f"SDP_TO_PYAV, or they depacketize but never get chosen"
    )


def test_the_sniffer_misidentifies_vp8_and_that_is_a_known_open_decision():
    """Pins a defect rather than a behavior — see `docs/transports.md` §26g.

    `detect_codec_from_rtp` is the only codec resolver `rtp://` has, and VP8's
    descriptor gives it nothing to key on: no forbidden-zero bit, no type
    field, three reserved bits. A real libvpx keyframe payload begins
    `1013009d 012a…`, which the RFC 2435 arm's heuristic claims as MJPEG.

    So this asserts the *wrong* answer on purpose. Adding a VP8 arm after the
    existing ones would not change it — MJPEG matches first — and fixing it
    properly means tightening a heuristic that currently works, to serve a
    transport with no signaling. That trade is the maintainer's to make; this
    test exists so the decision is visible and so a future fix has something
    that goes red when it lands.
    """
    from depackr.depacketize.bitstream import detect_codec_from_rtp

    vp8_keyframe_payload = bytes.fromhex("1013009d012a4001f000")

    assert detect_codec_from_rtp(vp8_keyframe_payload) == "mjpeg", (
        "the sniffer's answer for VP8 changed — if this is the fix, delete "
        "this test and §26g's open decision along with it"
    )


def test_diagnose_rtp_emits_useful_signature():
    raw = build_xbit_extension_raw(5)
    diag = diagnose_rtp(raw)
    assert diag['packets'] == 5
    assert diag['x_bit_pct'] == 100.0
    # Keys prefixed "ch{N}" / "pt{N}" (load-bearing for diagnostic stability — see rtp.py).
    assert diag['channels'] == {'ch0': 5}
    assert diag['pt_per_channel'] == {'ch0': {'pt96': 5}}
    assert diag['ext_word_modes'][0] == (8, 5)
    assert diag['first_byte_modes'][0] == ('0x67', 5)
    assert len(diag['samples']) >= 1
    assert diag['samples'][0]['x'] == 1
    assert diag['samples'][0]['ext_words'] == 8


# ── Stats handoff (race-free explicit path + per-context get_last_stats) ──────

def test_depacketize_with_stats_returns_explicit_tuple():
    raw = build_xbit_extension_raw(5)
    es, stats = _depacketize_with_stats(raw, 'h264')
    assert es is not None and len(es) > 0
    assert stats.total_nalus == 5


def test_get_last_stats_reflects_last_call():
    raw = build_xbit_extension_raw(3)
    depacketize(raw, 'h264')
    assert get_last_stats().total_nalus == 3


def test_unset_stats_default_is_not_a_shared_mutable():
    """Regression for the B039 fix: the ContextVar default is None, so
    get_last_stats() with nothing set returns a FRESH empty DepackStats each
    call. Mutating one must never leak into the next reader — which would happen
    if the default were a single shared DepackStats() instance.
    """
    import contextvars

    def _probe():
        s1 = get_last_stats()
        s1.total_nalus = 12345      # mutate a would-be-shared default
        s2 = get_last_stats()       # a genuinely fresh instance
        return s1 is s2, s2.total_nalus

    same_instance, second_count = contextvars.Context().run(_probe)
    assert same_instance is False, "default leaked a shared mutable instance"
    assert second_count == 0


# ── Mid-IDR detection: orphaned FU-A fragments ─────────────────────────────

def test_orphaned_fu_a_detected_in_stats():
    """FU-A continuations without a preceding start are counted as orphaned.

    This is the detection signal used by capture_frame's mid-IDR bonus:
    if orphaned_fragments > 0 and es_bytes < 100, we joined mid-keyframe.
    """
    raw = interleave([
        b'\x67\x42\x00\x1f\x96\x54',                              # SPS
        b'\x68\xee\x31\xb2\x1b',                                  # PPS
        *(make_fu_a_payload(start=False, end=(i == 4), payload_data=b'\xcd' * 200)
          for i in range(5)),
    ])

    es, stats = _depacketize_with_stats(raw, 'h264')

    assert len(es) < 100, f"Expected <100 ES bytes from orphaned FU-A, got {len(es)}"
    assert stats.orphaned_fragments >= 5, (
        f"Expected >=5 orphaned fragments, got {stats.orphaned_fragments}")
    assert stats.total_nalus == 2, f"Expected 2 NALUs (SPS+PPS), got {stats.total_nalus}"


def test_complete_fu_a_produces_es_bytes():
    """Complete FU-A sequence (start -> middles -> end) reassembles correctly."""
    raw = interleave([
        b'\x67\x42\x00\x1f\x96\x54',                                        # SPS
        b'\x68\xee\x31\xb2\x1b',                                            # PPS
        make_fu_a_payload(start=True, end=False, payload_data=b'\x11' * 200),
        make_fu_a_payload(start=False, end=False, payload_data=b'\x22' * 200),
        make_fu_a_payload(start=False, end=False, payload_data=b'\x33' * 200),
        make_fu_a_payload(start=False, end=True, payload_data=b'\x44' * 200),
    ])

    es, stats = _depacketize_with_stats(raw, 'h264')

    assert len(es) > 600, f"Expected >600 ES bytes from complete FU-A, got {len(es)}"
    assert stats.orphaned_fragments == 0
    assert stats.total_nalus == 3  # SPS + PPS + reassembled IDR


# ── The loss contract, end to end through depacketize() ──────────────────────

def test_fu_a_interrupted_by_loss_emits_nothing():
    """A hole mid-FU-A must abandon the unit, not splice across it.

    Without this the two halves concatenate into a NAL that was never sent —
    byte-for-byte plausible, decodes to garbage, and no counter moves.
    """
    payloads = [
        make_fu_a_payload(start=True, end=False, payload_data=b'\x11' * 200),
        make_fu_a_payload(start=False, end=False, payload_data=b'\x22' * 200),
        make_fu_a_payload(start=False, end=True, payload_data=b'\x44' * 200),
    ]
    # Sequence 3 never arrives.
    raw = b''.join(make_rtp_pkt(payload=p, seq=s)
                   for p, s in zip(payloads, (1, 2, 4), strict=True))

    es, stats = _depacketize_with_stats(raw, 'h264')

    assert stats.packets_lost == 1
    assert stats.fragments_dropped_on_loss == 1
    assert es == b'', "spliced a fragmented NAL across a hole"
    assert stats.total_nalus == 0


def test_fu_a_with_no_loss_still_reassembles():
    """The control for the test above — same packets, no hole."""
    payloads = [
        make_fu_a_payload(start=True, end=False, payload_data=b'\x11' * 200),
        make_fu_a_payload(start=False, end=False, payload_data=b'\x22' * 200),
        make_fu_a_payload(start=False, end=True, payload_data=b'\x44' * 200),
    ]
    es, stats = _depacketize_with_stats(interleave(payloads), 'h264')

    assert stats.fragments_dropped_on_loss == 0
    assert stats.total_nalus == 1
    assert len(es) > 600


def test_duplicate_packets_are_dropped_not_depacketized_twice():
    """Repeats of an already-emitted sequence number are duplicates, and
    emitting them would double NALs into the elementary stream."""
    pkt = make_rtp_pkt(payload=b'\x67\x42\x00\x1f\x96\x54', seq=7)

    es, stats = _depacketize_with_stats(pkt + pkt + pkt, 'h264')

    assert stats.total_nalus == 1
    assert stats.packets_duplicated == 2
    assert es.count(b'\x67\x42\x00\x1f\x96\x54') == 1


# ── iter_rtp_payloads / diagnose_rtp resync (bogus length + V=2 validation) ──

class TestIterRtpPayloadsResync:
    def test_iter_resyncs_past_bogus_length(self):
        garbage = b"\x24\x00\xff\xff" + b"\x42" * 8  # bad length 65535
        good = b"\x24\x00\x00\x10" + b"\x80\x60\x00\x01" + b"\x00" * 8 + b"\x67\x42\x00\x1f"
        payloads = list(iter_rtp_payloads(garbage + good))
        assert len(payloads) == 1
        assert payloads[0][0] == b"\x67\x42\x00\x1f"

    def test_diagnose_resyncs_past_bogus_length(self):
        garbage = b"\x24\x00\xff\xff" + b"\x42" * 8
        good = b"\x24\x00\x00\x10" + b"\x80\x60\x00\x01" + b"\x00" * 8 + b"\x67\x42\x00\x1f"
        diag = diagnose_rtp(garbage + good)
        assert diag["packets"] == 1
        assert diag["channels"] == {"ch0": 1}

    def test_iter_rejects_non_v2_candidate(self):
        fake_v0 = b"\x24\x00\x00\x10" + b"\x00\x60\x00\x01" + b"\x00" * 12
        real = b"\x24\x00\x00\x10" + b"\x80\x60\x00\x01" + b"\x00" * 8 + b"\x67\x42\x00\x1f"
        payloads = list(iter_rtp_payloads(fake_v0 + real))
        assert len(payloads) == 1
        assert payloads[0][0] == b"\x67\x42\x00\x1f"

    def test_iter_rejects_v1_and_v3_candidates(self):
        fake_v1 = b"\x24\x00\x00\x10" + b"\x40\x60\x00\x01" + b"\x00" * 12
        fake_v3 = b"\x24\x00\x00\x10" + b"\xc0\x60\x00\x01" + b"\x00" * 12
        real = b"\x24\x00\x00\x10" + b"\x80\x60\x00\x01" + b"\x00" * 8 + b"\xaa\xbb\xcc\xdd"
        payloads = list(iter_rtp_payloads(fake_v1 + fake_v3 + real))
        assert len(payloads) == 1
        assert payloads[0][0] == b"\xaa\xbb\xcc\xdd"

    def test_diagnose_rejects_non_v2_candidate(self):
        fake_v0 = b"\x24\x00\x00\x10" + b"\x00\x60\x00\x01" + b"\x00" * 12
        real = b"\x24\x00\x00\x10" + b"\x80\x60\x00\x01" + b"\x00" * 8 + b"\x67\x42\x00\x1f"
        diag = diagnose_rtp(fake_v0 + real)
        assert diag["packets"] == 1
        assert diag["channels"] == {"ch0": 1}


# ── Emulation-prevention diagnostic counter ──────────────────────────────────

def _h264_frame(nal: bytes) -> bytes:
    rtp_hdr = b"\x80\xe0\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00"
    rtp_pkt = rtp_hdr + nal
    return b"\x24\x00" + struct.pack(">H", len(rtp_pkt)) + rtp_pkt


class TestEmulationPreventionDiagnostic:
    def test_unescaped_emulation_byte_increments_counter(self):
        nal = b"\x41" + b"\x12\x34" + b"\x00\x00\x02" + b"\xff\xff"
        depacketize(_h264_frame(nal), "h264")
        assert get_last_stats().corrupt_emulation_bytes >= 1

    def test_proper_escape_does_not_increment(self):
        nal = b"\x41" + b"\x12\x34" + b"\x00\x00\x03\x02" + b"\xff\xff"
        depacketize(_h264_frame(nal), "h264")
        assert get_last_stats().corrupt_emulation_bytes == 0

    def test_clean_nal_does_not_increment(self):
        nal = b"\x67\x42\x00\x1f\x95\xa8\x14\x01"
        depacketize(_h264_frame(nal), "h264")
        assert get_last_stats().corrupt_emulation_bytes == 0

    def test_counter_surfaces_in_to_dict(self):
        nal = b"\x41" + b"\x00\x00\x02" + b"\xff"
        depacketize(_h264_frame(nal), "h264")
        d = get_last_stats().to_dict()
        assert d.get("corrupt_emulation_bytes", 0) >= 1


# ── Extradata assembly from SDP sprop (canonical NAL ordering) ───────────────

def _b64(nal_bytes: bytes) -> str:
    return base64.b64encode(nal_bytes).decode("ascii")


class TestBuildExtradataFromSprop:
    def test_h264_canonical_order_pass_through(self):
        sps = b"\x67\x42\x00\x1f\x95\xa8\x14\x01"
        pps = b"\x68\xee\x38\x80"
        sdp = {"video": {"format_params": {"sprop-parameter-sets": f"{_b64(sps)},{_b64(pps)}"}}}
        out = build_extradata_from_sprop(sdp, "h264")
        assert out == b"\x00\x00\x00\x01" + sps + b"\x00\x00\x00\x01" + pps

    def test_h264_reordered_is_canonicalized(self):
        sps = b"\x67\x42\x00\x1f\x95\xa8\x14\x01"
        pps = b"\x68\xee\x38\x80"
        sdp = {"video": {"format_params": {"sprop-parameter-sets": f"{_b64(pps)},{_b64(sps)}"}}}
        out = build_extradata_from_sprop(sdp, "h264")
        assert out.find(sps) < out.find(pps)

    def test_h264_with_sei_orders_sps_pps_sei(self):
        sps = b"\x67\x42\x00\x1f\x95\xa8\x14\x01"
        pps = b"\x68\xee\x38\x80"
        sei = b"\x06\x05\x10\x00" + b"\x00" * 14
        sdp = {"video": {"format_params": {
            "sprop-parameter-sets": f"{_b64(sei)},{_b64(pps)},{_b64(sps)}"}}}
        out = build_extradata_from_sprop(sdp, "h264")
        assert out.find(sps) < out.find(pps) < out.find(sei)

    def test_hevc_vps_sps_pps_in_order(self):
        vps = b"\x40\x01\x0c\x01\xff\xff\x01\x60"
        sps = b"\x42\x01\x01\x01\x60\x00\x00\x03"
        pps = b"\x44\x01\xc0\xf2\x40\xff\xff\xc8"
        sdp = {"video": {"format_params": {
            "sprop-vps": _b64(vps), "sprop-sps": _b64(sps), "sprop-pps": _b64(pps)}}}
        out = build_extradata_from_sprop(sdp, "hevc")
        assert out is not None
        assert out.find(vps) < out.find(sps) < out.find(pps)

    def test_no_fmtp_returns_none(self):
        assert build_extradata_from_sprop({"video": {}}, "h264") is None
        assert build_extradata_from_sprop(None, "h264") is None


# ── MPEG-4 out-of-band configuration (RFC 6416 §7.1) ─────────────────────────

def test_mpeg4_config_fmtp_becomes_extradata():
    """MP4V-ES advertises VOS/VOL as a hex `config` parameter.

    This matters more than the NAL codecs' sprop: MPEG-4 sends those headers
    once at the start of a stream and nothing requires repeating them, so a
    receiver that joins mid-stream has no other route to a decodable stream.
    """
    config = "000001B001000001B58913000001000000012000C48D88007D0A041E1443"
    sdp = {"video": {"format_params": {"config": config,
                                       "profile-level-id": "1"}}}

    out = build_extradata_from_sprop(sdp, "mpeg4")

    assert out == bytes.fromhex(config)
    assert out.startswith(b"\x00\x00\x01\xb0"), "VOS start code missing"


def test_mpeg4_without_config_yields_no_extradata():
    assert build_extradata_from_sprop({"video": {"format_params": {}}}, "mpeg4") is None
    assert build_extradata_from_sprop({"video": {}}, "mpeg4") is None


def test_mpeg4_malformed_config_is_not_fatal():
    sdp = {"video": {"format_params": {"config": "not-hex-at-all"}}}
    assert build_extradata_from_sprop(sdp, "mpeg4") is None
