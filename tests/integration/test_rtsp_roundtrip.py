"""RTSP round-trip against a real server carrying a real encoded stream.

Green unit tests are the floor. This is the part that proves bytes actually
move: ffmpeg encodes, MediaMTX serves it over RTSP, depackr runs the full
DESCRIBE → SETUP → PLAY gate, depacketizes the RTP off the wire and decodes a
picture out of it.

What this deliberately does *not* test is the loss contract. A loopback wire
does not drop or reorder, so every packet arrives in order every time; the
adversarial cases stay synthesized in memory in ``test_source.py`` and
``test_loss_conformance.py``. Two matrices, two jobs: unit is correctness under
adversity, integration is end-to-end on a real wire.
"""
from __future__ import annotations

import base64

import pytest

import depackr

pytestmark = pytest.mark.integration


def test_h264_round_trip_delivers_a_decoded_frame(publish):
    """The Phase 0 real-wire deliverable.

    Not "connected and got 200" — a 200 is exactly what depackr exists to
    distrust. This asserts a JPEG came back out the far end at the dimensions
    ffmpeg was told to generate, which can only happen if RTP genuinely flowed,
    depacketized and decoded.
    """
    url = publish("h264")

    result = depackr.validate_rtsp_stream(url, do_capture=True, read_timeout=6.0)

    assert result.ok is True, f"validation failed: {result.error}"
    assert result.transport == "rtsp"
    assert result.rtsp.describe_code == 200
    assert result.rtsp.setup_code == 200
    assert result.rtsp.session_id, "server established no RTSP session"
    assert result.sdp["video"]["codec"]["name"] == "H264"

    cap = result.capture
    assert cap is not None and cap.success is True, f"capture failed: {cap.error}"
    assert cap.rtp_bytes > 0, "no RTP arrived off the wire"
    assert cap.es_bytes > 0, "RTP arrived but depacketized to nothing"
    assert (cap.width, cap.height) == (320, 240)

    jpeg = base64.b64decode(cap.data)
    assert jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
    assert len(jpeg) > 2000, "decoded to a suspiciously small image"


def test_a_clean_wire_reports_no_loss(publish):
    """The RtpDetail projection, end to end. Loopback drops nothing, so a
    healthy round-trip must come back clean — if this ever reports loss, the
    counters are lying about a link that demonstrably didn't lose anything."""
    url = publish("h264")

    result = depackr.validate_rtsp_stream(url, do_capture=True, read_timeout=6.0)

    assert result.rtp is not None, "RTP counters never reached the result"
    assert result.rtp.access_units > 0
    assert result.rtp.packets_missing == 0
    assert result.rtp.packets_dropped_late == 0
    assert result.rtp.clean is True, "clean loopback wire reported as damaged"


def test_validation_fails_for_a_path_nothing_is_publishing(mediamtx):
    """The liveness gate against a real server: it answers, it just has nothing
    to give. depackr must report that as failure, not success."""
    result = depackr.validate_rtsp_stream(mediamtx.rtsp_url("no-such-camera"))

    assert result.ok is False
    assert result.rtsp.describe_code != 200
    assert result.capture is None


def test_validation_without_capture_still_proves_frames_flow(publish):
    """The pure-stdlib path — no PyAV, no decode, just proof RTP is moving."""
    url = publish("h264")

    result = depackr.validate_rtsp_stream(url, read_timeout=6.0)

    assert result.ok is True, f"validation failed: {result.error}"
    assert result.capture is None
    assert result.error is None
