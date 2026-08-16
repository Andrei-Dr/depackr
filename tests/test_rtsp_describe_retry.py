"""DESCRIBE retry for the one-session-at-a-time camera race.

Cheap firmware often serves a single RTSP session per host. Tear one down and
open the next immediately and the camera answers DESCRIBE with **404**, not
453 or 503 — it has not finished releasing the previous session, and the path
momentarily does not exist as far as it is concerned. A second later the same
URL describes and clips fine.

404 is therefore overloaded: it means both "no such path" and "not yet". A
response alone cannot separate them, which is exactly why the retry is opt-in
and defaults to off. Silently retrying every 404 would slow the common,
legitimate wrong-path answer and blur what a 404 reports.

These tests pin both halves: off by default, bounded and effective when asked
for.
"""
from __future__ import annotations

from synth import patch_socket

from depackr.transports.rtsp import clip_rtsp_stream

SDP_BODY = (
    "v=0\r\n"
    "m=video 0 RTP/AVP 96\r\n"
    "a=control:trackID=0\r\n"
    "a=rtpmap:96 H264/90000\r\n"
)

URL = "rtsp://198.51.100.23:554/live"


def _describe_404():
    return b"RTSP/1.0 404 Not Found\r\nCSeq: 1\r\n\r\n"


def _describe_500():
    return b"RTSP/1.0 500 Internal Server Error\r\nCSeq: 1\r\n\r\n"


def _describe_200():
    return (
        f"RTSP/1.0 200 OK\r\nCSeq: 1\r\nServer: TestCam\r\n"
        f"Content-Type: application/sdp\r\n"
        f"Content-Length: {len(SDP_BODY)}\r\n\r\n{SDP_BODY}"
    ).encode()


def _setup_400():
    return b"RTSP/1.0 400 Bad Request\r\nCSeq: 2\r\n\r\n"


def _describes_sent(sock) -> int:
    return sum(1 for chunk in sock.sent if chunk.startswith(b"DESCRIBE"))


def _no_sleeping(monkeypatch):
    """Record the backoff instead of serving it — keeps the suite fast."""
    slept: list[float] = []
    monkeypatch.setattr("depackr.transports.rtsp.time.sleep", slept.append)
    return slept


def test_default_does_not_retry(monkeypatch, tmp_path):
    """The common 404 is a wrong path, and it must stay cheap and honest."""
    slept = _no_sleeping(monkeypatch)
    patcher, socks = patch_socket([[_describe_404()]])
    with patcher:
        result = clip_rtsp_stream(URL, str(tmp_path / "c.mp4"))

    assert result.error == "describe_404"
    assert _describes_sent(socks[0]) == 1
    assert slept == [], "a default call must not sleep"


def test_retry_clears_a_transient_404(monkeypatch, tmp_path):
    """404 then 200 on the same session — the race, and the fix.

    The retry reuses the open session rather than reconnecting: the stale
    session is the camera's, not ours, so a fresh TCP connect and a second
    auth round trip would buy nothing.
    """
    slept = _no_sleeping(monkeypatch)
    patcher, socks = patch_socket([[_describe_404(), _describe_200(), _setup_400()]])
    with patcher:
        result = clip_rtsp_stream(URL, str(tmp_path / "c.mp4"),
                                  describe_retries=1)

    # Got past DESCRIBE; SETUP is where this canned server stops.
    assert result.error == "setup_400"
    assert _describes_sent(socks[0]) == 2
    assert len(socks) == 1, "the retry must not open a second connection"
    assert slept == [0.5]


def test_retry_is_bounded_and_backs_off(monkeypatch, tmp_path):
    """A camera that is genuinely missing the path must not be hammered."""
    slept = _no_sleeping(monkeypatch)
    patcher, socks = patch_socket([[_describe_404()] * 4])
    with patcher:
        result = clip_rtsp_stream(URL, str(tmp_path / "c.mp4"),
                                  describe_retries=2)

    assert result.error == "describe_404"
    assert _describes_sent(socks[0]) == 3, "one attempt plus exactly two retries"
    assert slept == [0.5, 1.0], "backoff grows rather than polling flat"


def test_only_404_is_retried(monkeypatch, tmp_path):
    """The retry models one specific firmware behavior, not 'errors'.

    A 5xx is the server saying it is broken; asking again immediately is
    noise. Widening this to any non-200 would turn an opt-in workaround into
    a general retry policy, which belongs to the caller.
    """
    slept = _no_sleeping(monkeypatch)
    patcher, socks = patch_socket([[_describe_500(), _describe_200()]])
    with patcher:
        result = clip_rtsp_stream(URL, str(tmp_path / "c.mp4"),
                                  describe_retries=2)

    assert result.error == "describe_500"
    assert _describes_sent(socks[0]) == 1
    assert slept == []
