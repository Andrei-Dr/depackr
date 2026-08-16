"""WHEP with an audio track: the offer, the answer, and the tap.

AAC and G.726 behind a WHEP server are rare, so this path gets no live-camera
proof the way the RTSP G.711 path does. What it gets instead is tight hermetic
pinning of the three things that can be wrong without producing an error:

* **the offer**, which must exclude a codec depackr cannot depacketize —
  otherwise a server picks G.722, every protocol step succeeds, and the capture
  produces nothing;
* **the payload type**, which comes from the answer and only from the answer,
  because the server assigns it;
* **the tap**, which must cover every DTLS transport rather than the first
  receiver's. BUNDLE makes those the same object and every WHEP server
  negotiates it — which is exactly why tapping only the first would pass here
  and lose a track against the one server that doesn't.
"""
from __future__ import annotations

from typing import ClassVar

import pytest

pytest.importorskip("aiortc")

from depackr.depacketize.codecs import audio_format_from_sdp
from depackr.net.sdp import parse_sdp
from depackr.transports._whep_codecs import (
    WHEP_AUDIO_CODECS,
    audio_codec_preferences,
)
from depackr.transports.whep import _Taps, _WhepSession

ANSWER_WITH_OPUS = """v=0
o=- 0 0 IN IP4 0.0.0.0
s=-
t=0 0
m=video 9 UDP/TLS/RTP/SAVPF 96
a=rtpmap:96 H264/90000
a=sendonly
m=audio 9 UDP/TLS/RTP/SAVPF 111
a=rtpmap:111 opus/48000/2
a=sendonly
"""

ANSWER_WITH_PCMA = ANSWER_WITH_OPUS.replace(
    "m=audio 9 UDP/TLS/RTP/SAVPF 111\na=rtpmap:111 opus/48000/2",
    "m=audio 9 UDP/TLS/RTP/SAVPF 8\na=rtpmap:8 PCMA/8000")


# ── the offer ────────────────────────────────────────────────────────────────

def test_the_audio_offer_carries_only_codecs_depackr_can_read():
    mimes = {c.mimeType for c in audio_codec_preferences()}

    assert mimes == set(WHEP_AUDIO_CODECS)


def test_g722_is_left_out_of_the_offer():
    """aiortc advertises it and depackr has no depacketizer for it. Offering it
    would let a server choose a codec we receive perfectly and cannot read —
    a capture-time failure after every protocol step succeeded, which is the
    same trap VP8 sets on the video side."""
    from aiortc.rtcrtpreceiver import RTCRtpReceiver

    advertised = {c.mimeType for c in RTCRtpReceiver.getCapabilities("audio").codecs}
    offered = {c.mimeType for c in audio_codec_preferences()}

    assert "audio/G722" in advertised, "aiortc stopped offering G722; re-check"
    assert "audio/G722" not in offered


def test_opus_is_offered_first():
    """It is the codec a WHEP server actually speaks, and it is on the copy
    rung of the output ladder — an Opus track reaches the container without
    being re-encoded."""
    assert audio_codec_preferences()[0].mimeType == "audio/opus"


# ── the answer decides the payload type ──────────────────────────────────────

def test_the_audio_selection_comes_from_the_answer():
    session = _WhepSession()
    session.audio_format = audio_format_from_sdp(parse_sdp(ANSWER_WITH_OPUS))

    request = session.audio_request()

    assert request.select == 111, "the server assigns the payload type"
    assert request.fmt.codec == "opus"
    assert request.fmt.clock_rate == 48000
    assert request.fmt.channels == 2


def test_a_g711_answer_resolves_to_the_transcode_path():
    """Not every WHEP server speaks Opus. A PCMA answer has to resolve just as
    cleanly — it simply takes the other rung of the ladder on the way out."""
    from depackr.codec.audio_out import plan_audio

    session = _WhepSession()
    session.audio_format = audio_format_from_sdp(parse_sdp(ANSWER_WITH_PCMA))

    request = session.audio_request()

    assert (request.select, request.fmt.codec) == (8, "pcm_alaw")
    assert plan_audio(request.fmt, "out.mp4").action == "transcode"


def test_opus_takes_the_copy_rung():
    from depackr.codec.audio_out import plan_audio

    fmt = audio_format_from_sdp(parse_sdp(ANSWER_WITH_OPUS))

    assert plan_audio(fmt, "out.mp4").action == "copy"


def test_no_audio_asked_for_means_no_selection():
    assert _WhepSession().audio_request() is None


def test_an_answer_without_an_audio_section_yields_no_selection():
    """Asking for audio and being given it are different facts. A server that
    drops the audio m-line must leave the clip video-only, not select a
    payload type nothing arrives on."""
    video_only = ANSWER_WITH_OPUS.split("m=audio")[0]
    session = _WhepSession()
    session.audio_format = audio_format_from_sdp(parse_sdp(video_only))

    assert session.audio_request() is None


# ── the tap covers every transport ───────────────────────────────────────────

class _FakeTap:
    """Records what it was pointed at, so the dedup can be asserted."""

    made: ClassVar[list] = []

    def __init__(self, transport, sink):
        self.transport, self.sink, self.removed = transport, sink, False
        _FakeTap.made.append(self)

    def install(self):
        return self

    def remove(self):
        self.removed = True


class _FakePc:
    def __init__(self, transports):
        self._transports = transports

    def getReceivers(self):
        return [type("R", (), {"transport": t})() for t in self._transports]


def test_a_bundled_session_is_tapped_exactly_once():
    """Audio and video share one DTLS transport under BUNDLE, and the *same
    object* comes back for both receivers. Installing twice would feed every
    packet to the collector twice, which reads downstream as a duplicate-heavy
    stream rather than as a bug in the tap."""
    from depackr.transports.whep import install_taps

    _FakeTap.made = []
    shared = object()

    taps = install_taps(_FakePc([shared, shared]), lambda d: None, _tap=_FakeTap)

    assert len(_FakeTap.made) == 1
    assert len(taps) == 1


def test_an_unbundled_session_is_tapped_per_transport():
    """The case that makes `getReceivers()[0]` wrong. Every WHEP server
    negotiates BUNDLE, so tapping only the first passes everywhere until it
    meets the one that doesn't — and then it collects video and silently drops
    audio, with no error to notice."""
    from depackr.transports.whep import install_taps

    _FakeTap.made = []
    video, audio = object(), object()

    taps = install_taps(_FakePc([video, audio]), lambda d: None, _tap=_FakeTap)

    assert len(taps) == 2
    assert {id(t.transport) for t in _FakeTap.made} == {id(video), id(audio)}


def test_every_installed_tap_is_removed():
    """One tap under BUNDLE, one per media section without it. Teardown must
    not depend on which happened — a tap left installed keeps feeding a
    collector nobody is reading."""
    class _Fake:
        def __init__(self):
            self.removed = False

        def remove(self):
            self.removed = True

    taps = [_Fake(), _Fake()]

    _Taps(taps).remove()

    assert all(t.removed for t in taps)


def test_removing_no_taps_is_not_an_error():
    _Taps([]).remove()
