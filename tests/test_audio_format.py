"""Resolving an audio track's decoder configuration out of SDP.

Video gets away with almost none of this: the codec name maps to a PyAV format
and the clock rate is 90000 unless SDP says otherwise. Audio does not. Three
things a decoder cannot run without are carried in SDP and nowhere else, and
two of them are hidden inside the *encoding name* rather than being their own
attribute:

* **the clock rate**, which is the sample rate, and is 8000 or 16000 or 48000
  depending on the codec and the camera;
* **the channel count**, an optional third field of ``a=rtpmap``;
* **G.726's bits per sample**, encoded in the name — ``G726-32`` is 4 bits —
  with no other source. Get it wrong and the decoder produces noise at the right
  length rather than failing, so nothing downstream notices.

The ``AAL2-`` prefix is a fourth: same codec, opposite bit packing, and it also
fails as noise rather than as an error.
"""
from __future__ import annotations

import pytest

from depackr.depacketize.codecs import audio_format_from_sdp
from depackr.net.sdp import parse_sdp


def _sdp(media_line: str, *attrs: str) -> dict:
    body = ["v=0", "o=- 0 0 IN IP4 198.51.100.23", "s=-",
            "m=video 0 RTP/AVP 96", "a=rtpmap:96 H264/90000",
            media_line, *attrs]
    return parse_sdp("\r\n".join(body) + "\r\n")


# ── G.711 ────────────────────────────────────────────────────────────────────

def test_pcmu_resolves_to_mulaw_at_its_declared_rate():
    fmt = audio_format_from_sdp(_sdp("m=audio 0 RTP/AVP 0",
                                     "a=rtpmap:0 PCMU/8000"))

    assert fmt.codec == "pcm_mulaw"
    assert fmt.clock_rate == 8000
    assert fmt.channels == 1
    assert fmt.payload_type == 0


def test_a_static_payload_type_needs_no_rtpmap():
    """RFC 3551 binds PT 0 to PCMU and PT 8 to PCMA, and plenty of camera SDP
    leans on that and omits the rtpmap entirely. Reading only a=rtpmap loses the
    audio track on exactly those sources."""
    fmt = audio_format_from_sdp(_sdp("m=audio 0 RTP/AVP 8"))

    assert fmt.codec == "pcm_alaw"
    assert fmt.clock_rate == 8000
    assert fmt.payload_type == 8


def test_stereo_is_read_from_the_third_rtpmap_field():
    fmt = audio_format_from_sdp(_sdp("m=audio 0 RTP/AVP 96",
                                     "a=rtpmap:96 PCMU/16000/2"))

    assert (fmt.clock_rate, fmt.channels) == (16000, 2)


# ── G.726: the code size is inside the name ──────────────────────────────────

@pytest.mark.parametrize(("name", "code_size"), [
    ("G726-16", 2), ("G726-24", 3), ("G726-32", 4), ("G726-40", 5),
])
def test_the_g726_bitrate_in_the_name_is_the_code_size(name, code_size):
    """32 kbit/s over 8000 samples/s is 4 bits per sample. Nothing on the wire
    says so; a wrong code size decodes to noise of the correct duration."""
    fmt = audio_format_from_sdp(_sdp("m=audio 0 RTP/AVP 97",
                                     f"a=rtpmap:97 {name}/8000"))

    assert fmt.codec == "adpcm_g726le", (
        "plain G726-* is RFC 3551's right-justified packing, which ffmpeg "
        "calls g726le — the reverse of what the names suggest, and verified "
        "against decoded audio in test_audio_g726_packing.py"
    )
    assert fmt.code_size == code_size
    assert fmt.clock_rate == 8000


@pytest.mark.parametrize(("name", "code_size"), [
    ("AAL2-G726-16", 2), ("AAL2-G726-32", 4), ("AAL2-G726-40", 5),
])
def test_the_aal2_prefix_selects_the_other_bit_packing(name, code_size):
    """RFC 5391's AAL2 variant is the same ADPCM packed the other way round,
    and ffmpeg keeps the two as separate codecs, so the prefix has to pick one.

    **Which one is not guessable from the names, and this test cannot tell you.**
    An earlier version of it asserted the intuitive mapping, passed, and the
    code was wrong on a real camera — because an assertion written from the same
    belief as the implementation only pins that the belief was applied
    consistently. The mapping is settled in
    ``tests/test_audio_g726_packing.py``, which checks the decoded *audio*
    against ffmpeg's encoder. This one guards the plumbing around it.
    """
    fmt = audio_format_from_sdp(_sdp("m=audio 0 RTP/AVP 97",
                                     f"a=rtpmap:97 {name}/8000"))

    assert fmt.codec == "adpcm_g726"
    assert fmt.code_size == code_size


def test_a_g726_rate_that_is_not_a_whole_code_size_is_refused():
    """G726-33 is not a thing. Rounding it to 4 bits would decode noise; saying
    nothing is understood is the honest answer."""
    assert audio_format_from_sdp(_sdp("m=audio 0 RTP/AVP 97",
                                      "a=rtpmap:97 G726-33/8000")) is None


# ── absence, and codecs we cannot read ───────────────────────────────────────

def test_no_audio_section_resolves_to_nothing():
    assert audio_format_from_sdp(_sdp("a=recvonly")) is None


def test_an_unreadable_audio_codec_resolves_to_nothing():
    """Reported as absent rather than guessed at. Speex has no depacketizer
    here, and picking the packet-aligned builder for it because it looks
    packet-shaped would produce units nothing can decode."""
    assert audio_format_from_sdp(_sdp("m=audio 0 RTP/AVP 97",
                                      "a=rtpmap:97 speex/16000")) is None


def test_none_sdp_is_not_an_error():
    assert audio_format_from_sdp(None) is None
    assert audio_format_from_sdp({}) is None


# ── Opus ─────────────────────────────────────────────────────────────────────

def test_opus_resolves_at_its_negotiated_rate_and_channel_count():
    """The WebRTC default, and the reason the channel field is read at all:
    `opus/48000/2` is what every browser and every WHEP server offers."""
    fmt = audio_format_from_sdp(_sdp("m=audio 0 RTP/AVP 111",
                                     "a=rtpmap:111 opus/48000/2"))

    assert fmt.codec == "opus"
    assert (fmt.clock_rate, fmt.channels) == (48000, 2)
    assert fmt.code_size == 0
