"""validate_rtsp_stream end-to-end (hermetic, canned sockets).

The PLAY-data gate is exercised via the prebuf path: the canned PLAY response
coalesces a $-framed RTP stub behind the 200 OK, which recv_rtsp_response
surfaces as leftover → take_rx_buffer → proves data flowed without needing a
real select()-able socket.
"""
from __future__ import annotations

from synth import patch_socket

from depackr import validate

SDP_BODY_H264 = (
    "v=0\r\n"
    "m=video 0 RTP/AVP 96\r\n"
    "a=control:trackID=0\r\n"
    "a=rtpmap:96 H264/90000\r\n"
)


def _describe_200():
    return (
        f"RTSP/1.0 200 OK\r\nCSeq: 1\r\n"
        f"Server: TestCam\r\n"
        f"Content-Type: application/sdp\r\n"
        f"Content-Length: {len(SDP_BODY_H264)}\r\n\r\n{SDP_BODY_H264}"
    ).encode()


def _setup_200():
    return b"RTSP/1.0 200 OK\r\nCSeq: 2\r\nSession: 999;timeout=60\r\n\r\n"


def _play_200_with_rtp():
    # $-frame (ch0) + 12B RTP header + 4B payload, coalesced behind the 200 OK.
    rtp_stub = b"\x24\x00\x00\x10\x80\x60\x00\x01" + b"\x00" * 8 + b"\x67\x42\x00\x1f"
    return b"RTSP/1.0 200 OK\r\nCSeq: 3\r\nSession: 999\r\n\r\n" + rtp_stub


def _setup_400():
    return b"RTSP/1.0 400 Bad Request\r\nCSeq: 2\r\n\r\n"


def test_validate_happy_path_data_flows():
    # One socket carries DESCRIBE, SETUP, PLAY (+RTP), then TEARDOWN (no read).
    responses = [[_describe_200(), _setup_200(), _play_200_with_rtp(), b""]]
    patcher, socks = patch_socket(responses)
    with patcher:
        result = validate("rtsp://198.51.100.23:554/live")
    assert result.transport == "rtsp"
    assert result.rtsp.describe_code == 200
    assert result.rtsp.setup_code == 200
    assert result.server == "TestCam"
    assert result.rtsp.session_id == "999"
    assert result.ok is True
    assert result.error is None


def test_validate_setup_rejected_short_circuits():
    responses = [[_describe_200(), _setup_400()]]
    patcher, socks = patch_socket(responses)
    with patcher:
        result = validate("rtsp://198.51.100.23:554/live")
    assert result.rtsp.describe_code == 200
    assert result.rtsp.setup_code == 400
    assert result.ok is False


def test_validate_describe_non_200_bails():
    responses = [[b"RTSP/1.0 404 Not Found\r\nCSeq: 1\r\n\r\n"]]
    patcher, socks = patch_socket(responses)
    with patcher:
        result = validate("rtsp://198.51.100.23:554/nope")
    assert result.rtsp.describe_code == 404
    assert result.rtsp.setup_code is None
    assert result.ok is False


def test_validate_url_parse_error():
    result = validate("rtsp://")  # unparseable-ish
    assert result.ok is False
    assert result.error is not None


def test_validate_unknown_scheme_raises():
    import pytest
    with pytest.raises(ValueError):
        validate("webrtc://host/stream")


# ── PLAY targets the aggregate URL, not the per-track control URL ────────────
#
# Regression for a bug the hermetic suite could not have found on its own: with
# `a=control:trackID=0` in the SDP, depackr aimed PLAY at
# `rtsp://host/live/trackID=0`. Cameras tolerate that, so it shipped and worked
# for a long time — but RFC 2326 §10.5 scopes PLAY to the presentation, and a
# strict server refuses. MediaMTX answers 400 to the track URL and 200 to the
# same PLAY on `rtsp://host/live`, which the integration harness caught on its
# first real run. These pin the fix in the default gate, since the real-wire
# suite is opt-in.

def _sent_requests(sock):
    return [b.decode("latin-1").splitlines()[0] for b in sock.sent]


def test_play_is_sent_to_the_aggregate_url():
    responses = [[_describe_200(), _setup_200(), _play_200_with_rtp(), b""]]
    patcher, socks = patch_socket(responses)
    with patcher:
        validate("rtsp://198.51.100.23:554/live")

    play_lines = [line for line in _sent_requests(socks[0]) if line.startswith("PLAY")]
    assert play_lines == ["PLAY rtsp://198.51.100.23:554/live RTSP/1.0"], (
        "PLAY must target the presentation URL, not the SETUP track URL"
    )


def test_setup_still_uses_the_track_control_url():
    """The other half of the same rule — SETUP is per-track, PLAY is not."""
    responses = [[_describe_200(), _setup_200(), _play_200_with_rtp(), b""]]
    patcher, socks = patch_socket(responses)
    with patcher:
        validate("rtsp://198.51.100.23:554/live")

    setup_lines = [line for line in _sent_requests(socks[0]) if line.startswith("SETUP")]
    assert setup_lines == ["SETUP rtsp://198.51.100.23:554/live/trackID=0 RTSP/1.0"]


def test_play_falls_back_to_the_track_url_when_the_aggregate_is_refused():
    """The reverse-strict server. depackr shipped for a long time sending PLAY
    to the track URL, so that path stays reachable rather than relying solely
    on the presentation-scope fix."""
    play_400 = b"RTSP/1.0 400 Bad Request\r\nCSeq: 3\r\n\r\n"
    responses = [[_describe_200(), _setup_200(), play_400,
                  _play_200_with_rtp(), b""]]
    patcher, socks = patch_socket(responses)
    with patcher:
        result = validate("rtsp://198.51.100.23:554/live")

    play_lines = [line for line in _sent_requests(socks[0]) if line.startswith("PLAY")]
    assert play_lines == [
        "PLAY rtsp://198.51.100.23:554/live RTSP/1.0",
        "PLAY rtsp://198.51.100.23:554/live/trackID=0 RTSP/1.0",
    ]
    assert result.ok is True


def test_play_rejected_on_both_urls_is_a_failure():
    play_400 = b"RTSP/1.0 400 Bad Request\r\nCSeq: 3\r\n\r\n"
    responses = [[_describe_200(), _setup_200(), play_400, play_400, b""]]
    patcher, socks = patch_socket(responses)
    with patcher:
        result = validate("rtsp://198.51.100.23:554/live")

    assert result.ok is False
    assert result.error == "play_rejected_400"


# ── One handshake, shared with clip (backlog L7) ─────────────────────────────
#
# validate used to run its own inline DESCRIBE → SETUP → PLAY while clip went
# through `_establish_play`. Two implementations of one protocol exchange is
# how they drift: the parameter that only reached clip was the visible symptom,
# and the silent `error` below was the one nobody had noticed.

def test_describe_failure_reports_a_reason():
    """A failed validation must say why, not just refuse.

    The inline handshake returned early on a non-200 DESCRIBE without setting
    `error` at all, so a caller got `ok=False, error=None` and had to go
    reading `rtsp.describe_code` to find out what happened.
    """
    responses = [[b"RTSP/1.0 404 Not Found\r\nCSeq: 1\r\n\r\n"]]
    patcher, socks = patch_socket(responses)
    with patcher:
        result = validate("rtsp://198.51.100.23:554/nope")

    assert result.ok is False
    assert result.rtsp.describe_code == 404
    assert result.error == "describe_404"


def test_setup_failure_reports_a_reason():
    responses = [[_describe_200(), _setup_400()]]
    patcher, socks = patch_socket(responses)
    with patcher:
        result = validate("rtsp://198.51.100.23:554/live")

    assert result.ok is False
    assert result.rtsp.setup_code == 400
    assert result.error == "setup_400"


def test_teardown_is_sent_even_when_play_was_rejected():
    """A SETUP that succeeded left a session on the server; it gets released.

    Pinned because it is the sort of detail that evaporates when two code
    paths merge — the teardown sat after the PLAY branch rather than inside
    its success arm.
    """
    play_400 = b"RTSP/1.0 400 Bad Request\r\nCSeq: 3\r\n\r\n"
    responses = [[_describe_200(), _setup_200(), play_400, play_400, b""]]
    patcher, socks = patch_socket(responses)
    with patcher:
        validate("rtsp://198.51.100.23:554/live")

    assert any(line.startswith("TEARDOWN") for line in _sent_requests(socks[0]))


def test_no_teardown_when_no_session_was_established():
    """Nothing to release after a DESCRIBE that never reached SETUP."""
    responses = [[b"RTSP/1.0 404 Not Found\r\nCSeq: 1\r\n\r\n"]]
    patcher, socks = patch_socket(responses)
    with patcher:
        validate("rtsp://198.51.100.23:554/nope")

    assert not any(line.startswith("TEARDOWN")
                   for line in _sent_requests(socks[0]))


def test_validate_does_not_offer_describe_retries():
    """Deliberate asymmetry, not an oversight — see backlog L7.

    Sharing the handshake makes it a one-word change to expose
    `describe_retries` here too, which is exactly why this is pinned. validate
    reports what the server said; a retry, even opt-in, would make
    `describe_code` mean "the attempt we happened to stop on". Deleting this
    test is the deliberate act of changing that contract.
    """
    import pytest

    from depackr.transports.rtsp import validate_rtsp_stream
    with pytest.raises(TypeError):
        validate_rtsp_stream("rtsp://198.51.100.23:554/live", describe_retries=2)


def test_aggregate_control_sdp_does_not_retry_the_same_url_twice():
    """With `a=control:*` the track URL and the presentation URL are the same,
    so a refusal must not produce a pointless duplicate request."""
    sdp = "v=0\r\nm=video 0 RTP/AVP 96\r\na=control:*\r\na=rtpmap:96 H264/90000\r\n"
    describe = (f"RTSP/1.0 200 OK\r\nCSeq: 1\r\nServer: TestCam\r\n"
                f"Content-Type: application/sdp\r\n"
                f"Content-Length: {len(sdp)}\r\n\r\n{sdp}").encode()
    play_400 = b"RTSP/1.0 400 Bad Request\r\nCSeq: 3\r\n\r\n"
    responses = [[describe, _setup_200(), play_400, b""]]
    patcher, socks = patch_socket(responses)
    with patcher:
        result = validate("rtsp://198.51.100.23:554/live")

    play_lines = [line for line in _sent_requests(socks[0]) if line.startswith("PLAY")]
    assert len(play_lines) == 1
    assert result.ok is False
