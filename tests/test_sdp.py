"""SDP parsing + control-URL resolution tests (hermetic)."""
from __future__ import annotations

from depackr import STATIC_VIDEO_PT_CODEC, parse_sdp, resolve_control_url

HIPCAM_H264_SDP = """v=0
o=StreamingServer 3331435948 1116907222000 IN IP4 198.51.100.88
s=Media Presentation
c=IN IP4 0.0.0.0
b=AS:5050
t=0 0
m=video 0 RTP/AVP 96
a=control:trackID=0
a=rtpmap:96 H264/90000
a=fmtp:96 packetization-mode=1;profile-level-id=4D002A;sprop-parameter-sets=Z00AKp2oHgCJ+WbgICAgQA==,aO48gA==
a=framesize:96 1920-1080
m=audio 0 RTP/AVP 8
a=control:trackID=1
a=rtpmap:8 PCMA/8000/1
a=ptime:20
a=fmtp:8 packetization-mode=1
"""

MP2T_STATIC_PT_SDP = """v=0
o=- 0 0 IN IP4 0.0.0.0
s=Session
m=video 0 RTP/AVP 33
a=control:track1
"""

ABSOLUTE_CONTROL_SDP = """v=0
s=X
a=control:rtsp://other.host/stream
m=video 0 RTP/AVP 96
a=control:rtsp://other.host/stream/video
a=rtpmap:96 H264/90000
"""


class TestParseSdp:
    def test_hipcam_h264(self):
        r = parse_sdp(HIPCAM_H264_SDP)
        assert r["video"]["codec"]["name"] == "H264"
        assert r["video"]["codec"]["clock_rate"] == 90000
        assert r["video"]["resolution"] == {"width": 1920, "height": 1080}
        assert r["video"]["control"] == "trackID=0"
        assert r["video"]["payload_type"] == "96"
        assert r["video"]["format_params"]["packetization-mode"] == "1"
        assert r["audio"]["codec"]["name"] == "PCMA"
        assert r["audio"]["codec"]["channels"] == 1
        assert r["server_info"]["origin"]["server"] == "StreamingServer"
        assert r["_sort_key"] == 1920

    def test_mp2t_static_pt(self):
        r = parse_sdp(MP2T_STATIC_PT_SDP)
        assert r["video"]["codec"]["name"] == "MP2T"
        assert r["video"]["codec"].get("static_pt") is True
        assert r["video"]["payload_type"] == "33"
        assert r["video"]["control"] == "track1"

    def test_all_static_pts_resolved(self):
        for pt, expected_codec in STATIC_VIDEO_PT_CODEC.items():
            r = parse_sdp(f"v=0\nm=video 0 RTP/AVP {pt}\na=control:*\n")
            assert r["video"]["codec"]["name"] == expected_codec

    def test_empty_body(self):
        assert parse_sdp("") == {}
        assert parse_sdp("garbage no equals") == {}

    def test_no_video_section(self):
        r = parse_sdp("v=0\no=- 0 0 IN IP4 0.0.0.0\ns=AudioOnly\nm=audio 0 RTP/AVP 8\n")
        assert "video" not in r
        assert "audio" in r
        assert r["_sort_key"] == -1

    def test_absolute_control_url(self):
        assert parse_sdp(ABSOLUTE_CONTROL_SDP)["video"]["control"] == "rtsp://other.host/stream/video"

    def test_handles_crlf_and_lf_mixed(self):
        mixed = "v=0\r\nm=video 0 RTP/AVP 96\n\ra=rtpmap:96 H264/90000\r\n"
        assert parse_sdp(mixed)["video"]["codec"]["name"] == "H264"


class TestResolveControlUrl:
    BASE = "rtsp://198.51.100.23:554/live"

    def test_absolute_control(self):
        assert resolve_control_url({"video": {"control": "rtsp://other/stream"}}, self.BASE) == "rtsp://other/stream"

    def test_relative_control(self):
        assert resolve_control_url({"video": {"control": "trackID=0"}}, self.BASE) == \
               "rtsp://198.51.100.23:554/live/trackID=0"

    def test_wildcard_control(self):
        assert resolve_control_url({"video": {"control": "*"}}, self.BASE) == self.BASE

    def test_missing_control(self):
        assert resolve_control_url({"video": {}}, self.BASE) == self.BASE

    def test_no_video_section(self):
        assert resolve_control_url({}, self.BASE) == self.BASE

    def test_trailing_slash_base(self):
        assert resolve_control_url({"video": {"control": "track1"}}, "rtsp://h:554/") == "rtsp://h:554/track1"


class TestRtpmapMatchesThePayloadType:
    """`a=rtpmap` lines must be matched to the payload type, not last-wins.

    Found while fitting a real MediaMTX WHEP answer. The parser overwrote
    `codec` on every rtpmap line in an m-section, so a media block offering
    more than one payload type reported the *first* PT alongside the *last*
    codec — a mismatch that hands H.264 packets to the HEVC depacketizer, or
    reports the codec as "rtx".

    WebRTC answers routinely carry a retransmission entry, and an answerer may
    legitimately keep several codecs, so this is the common shape there rather
    than a corner case. RTSP is unaffected in practice (one rtpmap per
    section) but strictly more correct now.
    """

    def _video(self, mline: str, *attrs: str) -> dict:
        body = "v=0\r\ns=-\r\n" + mline + "\r\n" + "".join(a + "\r\n" for a in attrs)
        return parse_sdp(body)["video"]

    def test_the_real_mediamtx_h265_answer(self):
        """Verbatim from MediaMTX 1.20.0 answering a WHEP offer.

        Note `m=video 0`: the port is 0 in a pre-ICE answer, so the codec has
        to come from the rtpmap rather than anything on the m-line.
        """
        video = self._video(
            "m=video 0 UDP/TLS/RTP/SAVPF 96",
            "c=IN IP4 0.0.0.0",
            "a=rtpmap:96 H265/90000",
            "a=sendonly",
            "a=mid:0",
        )

        assert video["payload_type"] == "96"
        assert video["codec"]["name"] == "H265"
        assert video["codec"]["clock_rate"] == 90000

    def test_a_retransmission_entry_does_not_become_the_codec(self):
        video = self._video(
            "m=video 0 UDP/TLS/RTP/SAVPF 96 97",
            "a=rtpmap:96 H264/90000",
            "a=rtpmap:97 rtx/90000",
            "a=fmtp:97 apt=96",
        )

        assert video["payload_type"] == "96"
        assert video["codec"]["name"] == "H264", "took the rtx entry"

    def test_the_codec_matches_the_first_payload_type_offered(self):
        """An answerer may keep several codecs. Whichever it lists first is
        the one the payload type refers to."""
        video = self._video(
            "m=video 0 UDP/TLS/RTP/SAVPF 99 103",
            "a=rtpmap:99 H264/90000",
            "a=rtpmap:103 H265/90000",
        )

        assert video["payload_type"] == "99"
        assert video["codec"]["name"] == "H264"

    def test_a_server_may_renumber_the_payload_type(self):
        """We offer H.265 at 103; nothing obliges a server to echo it."""
        video = self._video(
            "m=video 0 UDP/TLS/RTP/SAVPF 108",
            "a=rtpmap:108 H265/90000",
        )

        assert video["payload_type"] == "108"
        assert video["codec"]["name"] == "H265"

    def test_an_rtpmap_for_an_unlisted_payload_type_is_ignored(self):
        video = self._video(
            "m=video 0 RTP/AVP 96",
            "a=rtpmap:98 H264/90000",
        )

        assert video.get("codec", {}).get("name") != "H264"


class TestEveryRtpmapIsAvailable:
    """`codec` reports the first payload type; `rtpmaps` reports them all.

    A Pion answer lists the same codec at two payload types — one per H.264
    profile — and transmits on whichever matches the publisher, which is not
    necessarily the first. Selecting by SDP order binds to a payload type that
    never carries a packet. Reporting only one codec makes that mistake
    unavoidable, so the whole table is exposed.
    """

    PION_ANSWER = (
        "v=0\r\ns=-\r\n"
        "m=video 0 UDP/TLS/RTP/SAVPF 99 101 103\r\n"
        "a=rtpmap:99 H264/90000\r\n"
        "a=fmtp:99 level-asymmetry-allowed=1;packetization-mode=1;"
        "profile-level-id=42001f\r\n"
        "a=rtpmap:101 H264/90000\r\n"
        "a=fmtp:101 level-asymmetry-allowed=1;packetization-mode=1;"
        "profile-level-id=42e01f\r\n"
        "a=rtpmap:103 H265/90000\r\n"
        "a=sendonly\r\n"
    )

    def test_all_payload_types_are_reported(self):
        video = parse_sdp(self.PION_ANSWER)["video"]

        assert video["rtpmaps"] == {
            99: {"name": "H264", "clock_rate": 90000},
            101: {"name": "H264", "clock_rate": 90000},
            103: {"name": "H265", "clock_rate": 90000},
        }

    def test_the_single_codec_field_is_unchanged(self):
        """The existing contract still holds — first PT on the m-line."""
        video = parse_sdp(self.PION_ANSWER)["video"]

        assert video["payload_type"] == "99"
        assert video["codec"]["name"] == "H264"

    def test_a_single_codec_answer_still_reports_one(self):
        video = parse_sdp(
            "v=0\r\ns=-\r\nm=video 0 UDP/TLS/RTP/SAVPF 96\r\n"
            "a=rtpmap:96 H265/90000\r\n"
        )["video"]

        assert video["rtpmaps"] == {96: {"name": "H265", "clock_rate": 90000}}

    def test_an_rtsp_section_without_rtpmap_reports_none(self):
        video = parse_sdp("v=0\r\ns=-\r\nm=video 0 RTP/AVP 33\r\n")["video"]

        assert video["rtpmaps"] == {}
