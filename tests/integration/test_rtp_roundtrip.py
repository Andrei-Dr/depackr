"""RTP-direct against a real encoder pushing plain RTP/UDP.

No media server here — ffmpeg speaks RTP directly at a local port, so this is
the transport's own path end to end: bind, receive, depacketize, decode.

The codec matrix lives here rather than on the RTSP side because RTP-direct is
the transport that made it worth having: each encoder exercises a different
depacketizer against real encoder output, which is where the hermetic suite's
synthesized payloads are weakest. Adding a codec is a row in ``ENCODERS`` plus a
parametrize id, matching the shape of the hermetic hole-punch registry so the
two matrices stay comparable.

Loss and reordering are deliberately absent: loopback delivers in order and
drops nothing. Those cases are synthesized in ``tests/test_validate_rtp.py``.
Integration proves end-to-end per codec on a real wire; the unit suite proves
correctness under adversity.
"""
from __future__ import annotations

import base64

import pytest

import depackr

pytestmark = pytest.mark.integration

# Every codec the depacketizer claims, each with a real encoder behind it.
CODECS = ["h264", "hevc", "mpeg4", "mjpeg"]


@pytest.mark.parametrize("codec", CODECS)
def test_rtp_direct_receives_and_decodes_a_frame(rtp_publisher, codec):
    """The Phase 1 deliverable, per codec.

    Not "packets arrived" — a decoded picture at the dimensions ffmpeg was told
    to generate, which can only happen if RTP genuinely flowed, depacketized
    and decoded off a real encoder's output.
    """
    url, sdp_path = rtp_publisher(codec)

    result = depackr.validate_rtp_stream(url, sdp=str(sdp_path),
                                         do_capture=True, read_timeout=6.0)

    assert result.ok is True, f"{codec}: {result.error}"
    assert result.transport == "rtp"

    cap = result.capture
    assert cap is not None and cap.success is True, f"{codec}: {cap.error}"
    assert cap.rtp_bytes > 0, "no RTP arrived off the wire"
    assert cap.es_bytes > 0, "RTP arrived but depacketized to nothing"
    assert (cap.width, cap.height) == (320, 240)

    jpeg = base64.b64decode(cap.data)
    assert jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
    assert len(jpeg) > 2000, "decoded to a suspiciously small image"


def test_a_clean_wire_reports_no_loss(rtp_publisher):
    """Loopback drops nothing, so the counters must agree. If this ever reports
    loss, the accounting is lying about a link that demonstrably didn't lose
    anything — which would make every real-world loss number untrustworthy."""
    url, sdp_path = rtp_publisher("h264")

    result = depackr.validate_rtp_stream(url, sdp=str(sdp_path),
                                         do_capture=True, read_timeout=6.0)

    assert result.rtp is not None
    assert result.rtp.access_units > 0
    assert result.rtp.packets_missing == 0
    assert result.rtp.packets_dropped_late == 0
    assert result.rtp.source_restarts == 0
    assert result.rtp.clean is True


def test_codec_is_sniffed_off_the_wire_without_an_sdp(rtp_publisher):
    """RTP has no in-band codec advertisement, so with no SDP the payload bytes
    are the only evidence. This is the path a caller lands on when all they have
    is a port number."""
    url, _sdp_path = rtp_publisher("h264")

    result = depackr.validate_rtp_stream(url, read_timeout=6.0)

    assert result.ok is True, result.error
    assert result.rtp is not None and result.rtp.access_units > 0


def test_validation_without_capture_needs_no_decode_extra(rtp_publisher):
    """The pure-stdlib path: prove frames flow without PyAV in the picture."""
    url, sdp_path = rtp_publisher("h264")

    result = depackr.validate_rtp_stream(url, sdp=str(sdp_path),
                                         read_timeout=6.0)

    assert result.ok is True, result.error
    assert result.capture is None
    assert result.error is None


def test_silence_on_a_bound_port_is_reported_as_failure():
    """Nothing is publishing. A bound socket that receives nothing is exactly
    the case the liveness gate exists for.

    Note the port is a real one rather than 0: the URL parser rejects port 0
    because a receiver on an OS-assigned port is unreachable by definition —
    no sender can know where to aim.
    """
    from conftest import free_port

    result = depackr.validate_rtp_stream(f"rtp://127.0.0.1:{free_port()}",
                                         read_timeout=1.0)

    assert result.ok is False
    assert result.error == "no_rtp_data"


def test_routes_through_the_public_validate(rtp_publisher):
    url, sdp_path = rtp_publisher("h264")

    result = depackr.validate(url, sdp=str(sdp_path), read_timeout=6.0)

    assert result.transport == "rtp"
    assert result.ok is True, result.error
