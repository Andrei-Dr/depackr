"""The second SETUP: joining an audio track to a live RTSP session.

The whole risk here is that a wrong handshake looks like a working one. There is
no error to catch when the audio channel simply stays empty, so what has to be
pinned is the *shape of the requests* — the Session header that makes the second
SETUP join the presentation instead of opening a session of its own, and the
channel renumbering that keeps two tracks from being interleaved onto the same
pair and corrupting both.

Everything about audio here is best-effort by design. A camera that describes an
audio track and then refuses to stream it is a normal camera, and a clip must
come back with video either way.
"""
from __future__ import annotations

import re

import pytest
from synth import FakeSocket

from depackr.transports._rtsp_wire import RTSPSession
from depackr.transports.rtsp import (
    AUDIO_CHANNEL,
    _establish_play,
    _interleaved_on,
)

SDP_AV = (
    "v=0\r\n"
    "o=- 0 0 IN IP4 198.51.100.23\r\ns=-\r\n"
    "m=video 0 RTP/AVP 96\r\n"
    "a=rtpmap:96 H264/90000\r\na=control:trackID=0\r\n"
    "m=audio 0 RTP/AVP 8\r\n"
    "a=rtpmap:8 PCMA/8000\r\na=control:trackID=1\r\n"
)
SDP_VIDEO_ONLY = (
    "v=0\r\no=- 0 0 IN IP4 198.51.100.23\r\ns=-\r\n"
    "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=control:trackID=0\r\n"
)


def _ok(body: str = "") -> bytes:
    head = "RTSP/1.0 200 OK\r\nCSeq: 1\r\nSession: 12345678\r\n"
    if body:
        head += f"Content-Type: application/sdp\r\nContent-Length: {len(body)}\r\n"
    return (head + "\r\n" + body).encode()


def _requests(sock: FakeSocket, method: str) -> list[str]:
    return [b.decode() for b in sock.sent if b.startswith(method.encode())]


def _session(responses):
    sock = FakeSocket(responses)
    s = RTSPSession("198.51.100.23", 554)
    s.sock = sock
    return s, sock


# ── the Transport header rewrite ─────────────────────────────────────────────

def test_the_audio_track_is_aimed_at_the_next_channel_pair():
    assert _interleaved_on("RTP/AVP/TCP;unicast;interleaved=0-1", 2) == \
        "RTP/AVP/TCP;unicast;interleaved=2-3"


def test_other_transport_parameters_survive_the_rewrite():
    """Derived from what the caller passed, not rebuilt from a template — a
    customized Transport header must not silently lose its customization."""
    original = "RTP/AVP/TCP;unicast;interleaved=0-1;ssrc=AB01CD"
    assert _interleaved_on(original, 2) == \
        "RTP/AVP/TCP;unicast;interleaved=2-3;ssrc=AB01CD"


def test_a_udp_transport_is_returned_unchanged():
    """Nothing to renumber. The caller gets back what they passed, and
    `_setup_audio` reads that as 'not interleaved' and declines — sharing the
    video's channel pair would multiplex two tracks into one byte stream."""
    udp = "RTP/AVP;unicast;client_port=5000-5001"
    assert _interleaved_on(udp, 2) == udp


# ── the handshake ────────────────────────────────────────────────────────────

def test_audio_is_setup_on_channel_two_and_joins_the_video_session():
    s, sock = _session([_ok(SDP_AV), _ok(), _ok(), _ok()])

    play = _establish_play(s, "rtsp://198.51.100.23:554/cam",
                           "RTP/AVP/TCP;unicast;interleaved=0-1",
                           None, None, want_audio=True)

    setups = _requests(sock, "SETUP")
    assert len(setups) == 2, "audio needs its own SETUP"
    assert "interleaved=0-1" in setups[0] and "trackID=0" in setups[0]
    assert "interleaved=2-3" in setups[1] and "trackID=1" in setups[1]
    assert play.audio_channel == AUDIO_CHANNEL


def test_the_second_setup_carries_the_session_from_the_first():
    """Without it the server either refuses the SETUP or opens a *second*
    session, which the single PLAY never starts — leaving the audio channel
    silent with no error anywhere to notice (RFC 2326 §12.37)."""
    s, sock = _session([_ok(SDP_AV), _ok(), _ok(), _ok()])

    _establish_play(s, "rtsp://198.51.100.23:554/cam",
                    "RTP/AVP/TCP;unicast;interleaved=0-1", None, None,
                    want_audio=True)

    audio_setup = _requests(sock, "SETUP")[1]
    assert re.search(r"(?im)^Session:\s*12345678", audio_setup), (
        f"the audio SETUP must join the existing session, sent:\n{audio_setup}"
    )


def test_no_audio_setup_is_sent_when_none_was_asked_for():
    s, sock = _session([_ok(SDP_AV), _ok(), _ok(), _ok()])

    play = _establish_play(s, "rtsp://198.51.100.23:554/cam",
                           "RTP/AVP/TCP;unicast;interleaved=0-1", None, None)

    assert len(_requests(sock, "SETUP")) == 1
    assert play.audio_channel is None


def test_a_video_only_camera_is_not_asked_for_audio():
    s, sock = _session([_ok(SDP_VIDEO_ONLY), _ok(), _ok(), _ok()])

    play = _establish_play(s, "rtsp://198.51.100.23:554/cam",
                           "RTP/AVP/TCP;unicast;interleaved=0-1", None, None,
                           want_audio=True)

    assert len(_requests(sock, "SETUP")) == 1
    assert play.audio_channel is None
    assert play.playing is True


def test_a_refused_audio_setup_leaves_the_video_session_playing():
    """A camera that describes audio and then refuses to stream it is an
    ordinary camera, not a broken one. The clip still has to come back."""
    refused = b"RTSP/1.0 461 Unsupported Transport\r\nCSeq: 3\r\n\r\n"
    s, sock = _session([_ok(SDP_AV), _ok(), refused, _ok(), _ok()])

    play = _establish_play(s, "rtsp://198.51.100.23:554/cam",
                           "RTP/AVP/TCP;unicast;interleaved=0-1", None, None,
                           want_audio=True)

    assert play.playing is True, "audio must never take the session down"
    assert play.audio_channel is None
    assert play.audio_setup_code == 461
    assert _requests(sock, "PLAY"), "PLAY still has to be sent"


def test_audio_is_declined_on_a_non_interleaved_transport():
    """Two tracks on one channel pair would multiplex into a single byte stream
    and corrupt both. Declining is the only safe answer until audio grows its
    own UDP port pair."""
    s, sock = _session([_ok(SDP_AV), _ok(), _ok(), _ok()])

    play = _establish_play(s, "rtsp://198.51.100.23:554/cam",
                           "RTP/AVP;unicast;client_port=5000-5001", None, None,
                           want_audio=True)

    assert len(_requests(sock, "SETUP")) == 1
    assert play.audio_channel is None


# ── the selection handed to the clip ─────────────────────────────────────────

def test_the_audio_request_pairs_the_sdp_format_with_the_granted_channel():
    from depackr.transports.rtsp import _audio_request

    s, _ = _session([_ok(SDP_AV), _ok(), _ok(), _ok()])
    play = _establish_play(s, "rtsp://198.51.100.23:554/cam",
                           "RTP/AVP/TCP;unicast;interleaved=0-1", None, None,
                           want_audio=True)

    request = _audio_request(play)

    assert request.select == AUDIO_CHANNEL
    assert request.fmt.codec == "pcm_alaw"
    assert request.fmt.clock_rate == 8000


def test_no_request_when_the_server_refused_the_track():
    """The SDP advertising audio and the server granting it are two different
    facts, and only the second one means packets will arrive."""
    from depackr.transports.rtsp import _audio_request

    refused = b"RTSP/1.0 461 Unsupported Transport\r\nCSeq: 3\r\n\r\n"
    s, _ = _session([_ok(SDP_AV), _ok(), refused, _ok(), _ok()])
    play = _establish_play(s, "rtsp://198.51.100.23:554/cam",
                           "RTP/AVP/TCP;unicast;interleaved=0-1", None, None,
                           want_audio=True)

    assert _audio_request(play) is None


@pytest.mark.parametrize("media", ["audio", "video"])
def test_a_track_with_no_control_url_is_not_setup_separately(media):
    """Falling back to the aggregate URL for audio would SETUP the *video*
    track a second time and look like it succeeded."""
    from depackr.net.sdp import parse_sdp, resolve_control_url

    sdp = parse_sdp(
        "v=0\r\no=- 0 0 IN IP4 198.51.100.23\r\ns=-\r\n"
        "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
        "m=audio 0 RTP/AVP 8\r\na=rtpmap:8 PCMA/8000\r\n")

    resolved = resolve_control_url(sdp, "rtsp://198.51.100.23:554/cam", media)

    if media == "audio":
        assert resolved is None
    else:
        assert resolved == "rtsp://198.51.100.23:554/cam"
