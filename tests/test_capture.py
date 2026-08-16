"""Capture-layer tests. Skipped entirely when the [capture] extra (PyAV) is
absent — validation/depacketize must pass without it.
"""
from __future__ import annotations

import pytest

# The whole module requires the capture extra.
pytest.importorskip("av")
pytest.importorskip("PIL")

from synth import make_rtp_pkt

from depackr import CaptureResult


def test_capture_result_to_dict_neutral_shape_on_failure():
    from depackr.depacketize import diagnose_rtp
    diag = diagnose_rtp(make_rtp_pkt(x_bit=1, ext_words=8, payload=b"\x67\x4d\x00\x1f"))
    cap = CaptureResult(success=False, codec="h264", rtp_bytes=200, es_bytes=0,
                        error="depacketize_too_small", error_diag=diag)
    d = cap.to_dict()
    assert d["success"] is False
    assert d["error"] == "depacketize_too_small"
    assert "error_diag" in d
    # to_dict() carries no base64 data blob.
    assert "data" not in d


def test_capture_result_to_dict_success_shape():
    cap = CaptureResult(success=True, data="", codec="h264", width=1920, height=1080,
                        rtp_bytes=5000, es_bytes=4000)
    d = cap.to_dict()
    assert d["success"] is True
    assert d["width"] == 1920
    assert d["height"] == 1080


# ── depack stats reach the caller (what RtpDetail is built from) ─────────────

def test_capture_frame_surfaces_depack_stats_over_a_real_socket():
    """capture_frame drives select()/recv() on a live socket, so this uses a
    socketpair rather than the canned FakeSocket — still hermetic, no network.

    The point is the wiring: whatever happens to the decode, the depacketizer's
    view of the wire has to reach the caller, because that is what the RTSP
    transport projects into StreamValidation.rtp.
    """
    import socket

    from synth import make_fu_a_payload

    from depackr.codec.capture import capture_frame
    from depackr.transports._collect import InterleavedCollector

    payloads = [
        make_fu_a_payload(start=True, end=False, payload_data=b"\x11" * 200),
        make_fu_a_payload(start=False, end=False, payload_data=b"\x22" * 200),
        make_fu_a_payload(start=False, end=True, payload_data=b"\x44" * 200),
    ]
    # Sequence 3 never arrives — a hole mid-fragment.
    raw = b"".join(make_rtp_pkt(payload=p, seq=s, timestamp=900)
                   for p, s in zip(payloads, (1, 2, 4), strict=True))

    reader, writer = socket.socketpair()
    try:
        writer.sendall(raw)
        writer.close()
        cap = capture_frame(InterleavedCollector(reader), "h264",
                            read_timeout=0.05)
    finally:
        reader.close()

    assert cap.success is False          # a lone damaged fragment can't decode
    assert cap.stats is not None, "depack stats never reached the caller"
    assert cap.stats.packets_lost == 1
    assert cap.stats.fragments_dropped_on_loss == 1
    assert cap.to_dict()["depack"]["packets_lost"] == 1


def test_rtp_detail_projects_capture_stats():
    """The join between capture and the public result shape."""
    import socket

    from depackr.codec.capture import capture_frame
    from depackr.transports._collect import InterleavedCollector
    from depackr.transports._result import RtpDetail

    raw = b"".join(make_rtp_pkt(payload=b"\x67\x42\x00\x1f\x96\x54", seq=s,
                                timestamp=900)
                   for s in (1, 5))      # three-packet hole
    reader, writer = socket.socketpair()
    try:
        writer.sendall(raw)
        writer.close()
        cap = capture_frame(InterleavedCollector(reader), "h264",
                            read_timeout=0.05)
    finally:
        reader.close()

    detail = RtpDetail.from_stats(cap.stats)
    assert detail.packets_missing == 3
    assert detail.clean is False


def test_snap_refuses_an_audio_codec_by_name(tmp_path):
    """snap is a picture. Audio has no frame to draw and never will.

    This has to be refused explicitly rather than left to fail naturally,
    because the natural failure is late and misleading: every audio access unit
    is a keyframe, so `has_usable_keyframe` is satisfied by the first packet and
    collection *succeeds*. The complaint only arrives inside PyAV, from a video
    decoder handed G.711 samples, phrased as invalid data.
    """
    from depackr.codec.capture import capture_frame

    class _Silent:
        bytes_read = 0
        bytes_last_round = 0

        def collect(self, window, *, allow_early_stop):
            pass

        def packets(self, stats):
            return iter(())

        def diagnose(self):
            return {}

    result = capture_frame(_Silent(), "pcm_mulaw", read_timeout=0.01)

    assert result.success is False
    assert result.error == "unsupported_codec"


# ── decoder names that are not codec names ───────────────────────────────────

def test_av1_decodes_under_its_implementation_name_not_the_codec_name():
    """`av.CodecContext.create("av1", "r")` builds a context that accepts
    packets and then raises `NotImplementedError: avcodec_send_packet()`.

    libav prefers an external AV1 decoder whose name is not the codec's, and
    AV1 is the only codec here where the two differ — the same
    name-versus-implementation split that blocks the AV1 *muxer* route
    (`docs/transports.md` §26c), showing up on the decode side. `snap` would
    fail on every AV1 stream without the mapping, so this pins that the
    mapped name is the one that actually works.
    """
    av = pytest.importorskip("av")

    from depackr.depacketize.codecs import decoder_name

    assert decoder_name("av1") != "av1", "the mapping is not doing anything"

    # The mapped decoder opens and is willing to be fed.
    ctx = av.CodecContext.create(decoder_name("av1"), "r")
    assert ctx is not None

    # And the unmapped name is the trap, not a working alternative. Asserted
    # so a PyAV release that fixes this makes the mapping removable rather
    # than leaving it in place forever as unexplained ceremony.
    with pytest.raises(Exception) as excinfo:
        broken = av.CodecContext.create("av1", "r")
        for packet in broken.parse(bytes.fromhex("12000a0b00")):
            broken.decode(packet)
    assert "send_packet" in str(excinfo.value) or "Function not implemented" \
        in str(excinfo.value), excinfo.value


def test_every_mapped_decoder_name_actually_resolves():
    """A mapping to a decoder this build does not have would turn one broken
    path into a different broken path, and the error would name a codec the
    user never asked for."""
    av = pytest.importorskip("av")

    from depackr.depacketize.codecs import DECODER_NAMES

    for codec, decoder in DECODER_NAMES.items():
        assert av.codec.Codec(decoder, "r"), f"{codec} -> {decoder} missing"
