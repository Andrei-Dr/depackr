"""Clip capture against real encoders, over both transports.

The end-to-end payoff: RTP off a real wire, depacketized into access units,
remuxed into a container, and decoded back. A clip that writes a file nothing
can play is the failure this path exists to avoid, so every case here opens the
result and decodes it rather than checking a byte count.
"""
from __future__ import annotations

import pytest
from conftest import FLAT_VIDEO, FRAME_HEIGHT, FRAME_WIDTH

import depackr

pytestmark = pytest.mark.integration

# Container per codec: the NAL codecs go into MP4, MJPEG into Matroska, which
# is the pairing that actually muxes cleanly.
CONTAINERS = {"h264": "mp4", "hevc": "mp4", "mpeg4": "mp4", "mjpeg": "mkv"}


def _decode(path):
    import av
    with av.open(str(path)) as container:
        return [f for f in container.decode(video=0)]


def _played_duration(path) -> float:
    """Seconds the written file actually spans, per its own timestamps.

    Deliberately not ``ClipResult.duration_s``: that is depackr reporting on
    itself. If the muxer drops what the depacketizer counted, or the clip is
    cut short, the self-report can agree with the bug. The artifact is the
    only thing a caller receives, so the artifact is what gets measured.
    """
    frames = _decode(path)
    if len(frames) < 2:
        return 0.0
    times = [f.time for f in frames if f.time is not None]
    return max(times) - min(times) if len(times) >= 2 else 0.0


@pytest.mark.parametrize("codec", ["h264", "hevc", "mpeg4", "mjpeg"])
def test_rtp_clip_is_playable(rtp_publisher, tmp_path, codec):
    pytest.importorskip("av")
    url, sdp_path = rtp_publisher(codec)
    out = tmp_path / f"clip.{CONTAINERS[codec]}"

    result = depackr.clip_rtp_stream(url, str(out), seconds=1.0,
                                     sdp=str(sdp_path), read_timeout=6.0)

    assert result.success is True, f"{codec}: {result.error}"
    assert result.frames > 1, "a clip of one frame is a snapshot"
    assert result.bytes_written > 0
    assert out.exists()

    frames = _decode(out)
    assert len(frames) >= result.frames - 1, "muxed frames did not decode back"
    assert (frames[0].width, frames[0].height) == (320, 240)


def test_rtsp_clip_is_playable(publish, tmp_path):
    pytest.importorskip("av")
    url = publish("h264")
    out = tmp_path / "clip.mp4"

    result = depackr.clip_rtsp_stream(url, str(out), seconds=1.0,
                                      read_timeout=6.0)

    assert result.success is True, result.error
    assert result.frames > 1
    frames = _decode(out)
    assert len(frames) >= result.frames - 1
    assert (frames[0].width, frames[0].height) == (320, 240)


def test_clip_duration_tracks_the_request(rtp_publisher, tmp_path):
    """Duration comes from RTP timestamps, so it should land near the ask
    regardless of how bursty the sender is."""
    pytest.importorskip("av")
    url, sdp_path = rtp_publisher("h264")
    out = tmp_path / "clip.mp4"

    result = depackr.clip_rtp_stream(url, str(out), seconds=2.0,
                                     sdp=str(sdp_path), read_timeout=8.0)

    assert result.success is True, result.error
    # ~15 fps for 2 seconds, allowing for the trim to the first keyframe.
    assert result.frames >= 20

    # Measured on the file, not on the report. A short clip returned with
    # success=True is the failure mode this guards — depackr shipped exactly
    # that (backlog L8) and every test here passed, because they all trusted
    # the library's own accounting or only checked that frames decoded.
    played = _played_duration(out)
    assert 1.5 <= played <= 2.5, f"file spans {played:.2f}s, asked for 2.0s"
    assert abs(played - result.duration_s) < 0.35, (
        f"reported {result.duration_s:.2f}s but the file spans {played:.2f}s "
        f"— the muxer and the depacketizer disagree about what was written"
    )


def test_asking_rtp_for_audio_still_writes_the_video(rtp_publisher, tmp_path):
    """Bare RTP is one stream per port with no signaling to describe a second,
    so there is no audio track to find. That is a reason to report no audio —
    not a reason to throw the video away.

    depackr's whole audio thesis is that ffmpeg aborting a mux over an audio
    problem, and losing the picture with it, is the behavior to not reproduce.
    This entrypoint reproduced it exactly: `audio=True` returned success=False
    and wrote nothing. The degrade ladder already has the right rung —
    `action="dropped"` with a stated reason — and it goes here too.
    """
    pytest.importorskip("av")
    url, sdp_path = rtp_publisher("h264")
    out = tmp_path / "clip.mp4"

    result = depackr.clip_rtp_stream(url, str(out), seconds=1.0,
                                     sdp=str(sdp_path), read_timeout=6.0,
                                     audio=True)

    assert result.success is True, (
        f"asking for audio destroyed the clip: {result.error}"
    )
    assert result.frames > 1
    assert out.exists() and out.stat().st_size > 0

    assert result.audio is not None, (
        "audio was requested; the result must say what became of it rather "
        "than being silent about it"
    )
    assert result.audio.action == "dropped"
    assert result.audio.detail, "a dropped track has to say why"


def test_rtp_clip_without_audio_reports_no_audio_track(rtp_publisher, tmp_path):
    """The default. Not asking must not manufacture an audio report — `None`
    means "never requested", which is a different answer from "requested and
    unavailable"."""
    pytest.importorskip("av")
    url, sdp_path = rtp_publisher("h264")
    out = tmp_path / "clip.mp4"

    result = depackr.clip_rtp_stream(url, str(out), seconds=1.0,
                                     sdp=str(sdp_path), read_timeout=6.0)

    assert result.success is True, result.error
    assert result.audio is None


def test_clip_starts_on_a_keyframe(rtp_publisher, tmp_path):
    """A clip beginning mid-GOP decodes to garbage until the next keyframe.
    Decoding the very first frame proves the head is clean."""
    pytest.importorskip("av")
    url, sdp_path = rtp_publisher("h264")
    out = tmp_path / "clip.mp4"

    result = depackr.clip_rtp_stream(url, str(out), seconds=1.0,
                                     sdp=str(sdp_path), read_timeout=6.0)

    assert result.success is True, result.error
    frames = _decode(out)
    assert frames, "nothing decoded"
    assert frames[0].width == 320


def test_clip_routes_through_the_public_helper(rtp_publisher, tmp_path):
    pytest.importorskip("av")
    url, sdp_path = rtp_publisher("h264")
    out = tmp_path / "clip.mp4"

    result = depackr.capture_clip_from_url(url, str(out), seconds=1.0,
                                           sdp=str(sdp_path), read_timeout=6.0)

    assert result.success is True, result.error


def test_clip_on_a_silent_port_fails_cleanly(tmp_path):
    from conftest import free_port

    out = tmp_path / "clip.mp4"
    result = depackr.clip_rtp_stream(f"rtp://127.0.0.1:{free_port()}",
                                     str(out), seconds=1.0, read_timeout=1.0)

    assert result.success is False
    assert result.error in ("no_rtp_data", "no_access_units")
    assert not out.exists()


# ── an open defect, kept as an executable reproducer ─────────────────────────

def _decode_error_lines(path) -> int:
    """How many complaints a full decode of the file produces."""
    import subprocess
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
                         capture_output=True, text=True, check=False).stderr
    return len([line for line in out.splitlines() if line.strip()])


def test_a_stream_with_no_in_band_parameter_sets_remuxes_correctly(publish,
                                                                   tmp_path):
    """Regression: the container must carry *this stream's* parameter sets.

    ``add_stream`` builds an **encoder** context, and an encoder overwrites
    ``extradata`` with its own when the header is written — after accepting the
    assignment without complaint. Every clip depackr wrote therefore carried
    libx264's default High-profile ``avcC`` instead of the real one.

    It stayed invisible for two phases because most sources repeat their
    parameter sets in-band every GOP, so a decoder re-initializes from those and
    the wrong ``avcC`` never bites. This source does not: it signals SPS/PPS
    only in SDP — legal, and what low-complexity encoders do — so there is
    nothing to recover from. Measured before the fix: ~256 decoder complaints
    against zero for ffmpeg's stream copy of the same session.

    The wire shape is incidental. It was first found on a flat source because
    that is what provoked pure STAP-A in the fixture, but the trigger is the
    *absence of in-band parameter sets*, not the packetization — STAP-A slice
    aggregation is rare on real cameras, while low-bitrate single-NAL sources
    (the ones most likely to omit parameter sets in-band) are common.

    Both halves are asserted: the mechanism (extradata equals the stream's real
    SPS) and the symptom (it decodes clean). The symptom alone would pass again
    on any source that happens to repeat parameter sets.
    """
    import av

    from depackr import clip_rtsp_stream

    url = publish("h264", path="noinband", video_source=FLAT_VIDEO.format(
        w=FRAME_WIDTH, h=FRAME_HEIGHT))
    out = tmp_path / "noinband.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=2.0)
    assert result.success, result.error

    with av.open(str(out)) as container:
        extradata = container.streams.video[0].codec_context.extradata
    assert extradata, "no parameter sets were written at all"
    # profile_idc is the second byte of avcC. libx264's default is High (0x64);
    # an ultrafast encode is Baseline (0x42). Anything but the source's own
    # profile means the encoder's defaults leaked in again.
    assert extradata[1] == 0x42, (
        f"container initialized with profile 0x{extradata[1]:02x}, but the "
        f"source encodes Baseline — the encoder's own extradata overwrote the "
        f"stream's: {extradata.hex()}"
    )

    assert _decode_error_lines(out) == 0, (
        "the remux does not decode cleanly"
    )
