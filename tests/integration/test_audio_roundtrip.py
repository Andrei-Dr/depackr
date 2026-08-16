"""Real-wire A/V: ffmpeg → MediaMTX → depackr → a file with sound in it.

The hermetic suite proves the arithmetic. What only a real wire can prove is
that the second SETUP is accepted by a server that did not write the test — that
the audio actually arrives on channel 2, that the two clocks line up when the
timestamp bases are genuinely random rather than chosen by a fixture, and that
the result opens.

G.711 is the priority here and not an arbitrary first case. Cameras
overwhelmingly emit G.711 (A-law / µ-law), and PyAV will not mux either into an
`.mp4` — so the common input is also the one that exercises the transcode rung.
A pairing that could be stream-copied would skip the part most likely to be
wrong.
"""
from __future__ import annotations

import json
import subprocess

import pytest

av = pytest.importorskip("av")

pytestmark = pytest.mark.integration


def _streams(path) -> list[dict]:
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=index,codec_type,codec_name,sample_rate,channels,duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(raw)["streams"]


def _audible(path) -> float:
    """Peak audio level in dBFS, via ffmpeg's volumedetect.

    The assertion that separates "an audio track exists" from "the audio track
    contains the sound that was sent". A pipeline that decoded nothing writes a
    correctly-timed track of digital silence and passes every structural check;
    this is what notices.
    """
    out = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(path), "-af", "volumedetect",
         "-f", "null", "-"],
        capture_output=True, text=True, check=False).stderr
    for line in out.splitlines():
        if "max_volume" in line:
            return float(line.split("max_volume:")[1].strip().split()[0])
    raise AssertionError(f"volumedetect reported nothing:\n{out[-1500:]}")


@pytest.mark.parametrize("audio", ["pcma", "pcmu"])
def test_g711_audio_reaches_the_file_as_aac(publish, tmp_path, audio):
    from depackr import clip_rtsp_stream

    url = publish("h264", path=f"av{audio}", audio=audio)
    out = tmp_path / f"{audio}.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=2.0, audio=True)

    assert result.success, result.error
    assert result.audio is not None, "no audio track was reported at all"
    assert result.audio.action == "transcode", result.audio.detail
    assert result.audio.output_codec == "aac"

    kinds = {s["codec_type"]: s for s in _streams(out)}
    assert set(kinds) == {"video", "audio"}
    assert kinds["video"]["codec_name"] == "h264"
    assert kinds["audio"]["codec_name"] == "aac"
    assert int(kinds["audio"]["sample_rate"]) == 8000


@pytest.mark.parametrize("audio", ["pcma", "pcmu"])
def test_the_audio_is_the_tone_that_was_sent_not_silence(publish, tmp_path, audio):
    """The non-vacuity check for the whole audio path.

    Every structural assertion above passes on a pipeline that decodes to
    nothing: the stream is present, the codec is right, the duration is right,
    and the file is silent. A 440 Hz tone went in, so something has to come out.
    """
    from depackr import clip_rtsp_stream

    url = publish("h264", path=f"tone{audio}", audio=audio)
    out = tmp_path / f"tone-{audio}.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=2.0, audio=True)
    assert result.success, result.error

    peak = _audible(out)
    assert peak > -40.0, (
        f"the audio track is effectively silent ({peak} dBFS) — a tone was "
        f"published, so the decode or the anchoring dropped it"
    )


def test_the_audio_and_video_are_the_same_length(publish, tmp_path):
    """Sound outlasting picture is what an untrimmed audio track looks like,
    and it plays without complaint."""
    from depackr import clip_rtsp_stream

    url = publish("h264", path="avlen", audio="pcma")
    out = tmp_path / "len.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=2.0, audio=True)
    assert result.success, result.error

    kinds = {s["codec_type"]: float(s["duration"]) for s in _streams(out)}
    assert abs(kinds["video"] - kinds["audio"]) < 0.35, (
        f"tracks are {abs(kinds['video'] - kinds['audio']):.2f}s apart: {kinds}"
    )


def test_audio_off_by_default_on_a_stream_that_has_it(publish, tmp_path):
    """The opt-in half of the contract, against a source that really is
    carrying audio — asserting it on a video-only stream would prove nothing."""
    from depackr import clip_rtsp_stream

    url = publish("h264", path="avdefault", audio="pcma")
    out = tmp_path / "default.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=1.0)

    assert result.success, result.error
    assert result.audio is None
    assert [s["codec_type"] for s in _streams(out)] == ["video"]


def test_a_video_only_stream_asked_for_audio_still_clips(publish, tmp_path):
    """Asking for something the camera does not have is not an error."""
    from depackr import clip_rtsp_stream

    url = publish("h264", path="videoonly")
    out = tmp_path / "videoonly.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=1.0, audio=True)

    assert result.success, result.error
    assert result.audio is None
    assert [s["codec_type"] for s in _streams(out)] == ["video"]


@pytest.mark.parametrize("audio", ["pcma", "pcmu", "g726"])
def test_depackr_resolves_the_same_codec_ffmpeg_does(publish, audio):
    """Differential against the reference implementation, on the same URL.

    This is the check that was missing when the G.726 nibble packing shipped
    inverted. Every self-consistent test passed: the SDP parsed, the code size
    came out right, the audio decoded without error at the correct length with
    healthy entropy. What none of them could notice is that the *choice* of
    decoder was wrong, because the assertion and the implementation were written
    from the same belief.

    ffmpeg does not share that belief. Asking it what the audio stream is, over
    the same RTSP session, is a genuinely external answer — and for G.726 it is
    the one that disagrees: the plain ``G726-*`` rtpmap name resolves to
    ``adpcm_g726le`` and only the ``AAL2-`` form to ``adpcm_g726``, which is the
    reverse of what the names suggest.
    """
    from depackr.depacketize.codecs import audio_format_from_sdp
    from depackr.net.sdp import parse_sdp
    from depackr.net.url import parse_rtsp_url
    from depackr.transports._rtsp_wire import RTSPSession

    url = publish("h264", path=f"oracle{audio}", audio=audio)

    reference = next(s["codec_name"] for s in _rtsp_streams(url)
                     if s["codec_type"] == "audio")

    parsed = parse_rtsp_url(url)
    with RTSPSession(parsed["host"], parsed["port"]) as session:
        resp, _ = session.describe(url)
    fmt = audio_format_from_sdp(parse_sdp(resp.body))

    assert fmt is not None, f"depackr found no audio track; ffmpeg saw {reference}"
    assert fmt.codec == reference, (
        f"depackr resolved {fmt.codec!r} where ffmpeg resolved {reference!r} "
        f"for the same rtpmap. Both decode without error, so the disagreement "
        f"is the only signal there is"
    )


def _rtsp_streams(url: str) -> list[dict]:
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-rtsp_transport", "tcp",
         "-show_entries", "stream=codec_type,codec_name", "-of", "json", url],
        capture_output=True, text=True, check=True).stdout
    return json.loads(raw)["streams"]


def test_g726_clips_and_says_what_it_did(publish, tmp_path):
    """The codec the whole tolerance ladder exists for. MediaMTX republishes it
    as AAL2-G726-32; no container PyAV can write will carry it, so it is
    normalized to AAC and the result says so."""
    from depackr import clip_rtsp_stream

    url = publish("h264", path="g726clip", audio="g726")
    out = tmp_path / "g726.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=2.0, audio=True)

    assert result.success, result.error
    assert result.audio.codec == "AAL2-G726-32"
    assert result.audio.action == "transcode"
    assert result.audio.output_codec == "aac"
    assert "adpcm_g726" in result.audio.detail

    kinds = {s["codec_type"]: s["codec_name"] for s in _streams(out)}
    assert kinds == {"video": "h264", "audio": "aac"}
    assert _audible(out) > -40.0, "G.726 decoded to silence"


def test_hevc_carries_audio_too(publish, tmp_path):
    """A second codec pairing: H.265 video beside a G.711 track. The video
    branch must be untouched by the audio one whichever codec it is."""
    from depackr import clip_rtsp_stream

    url = publish("hevc", path="hevcav", audio="pcma")
    out = tmp_path / "hevc.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=2.0, audio=True)

    assert result.success, result.error
    kinds = {s["codec_type"]: s["codec_name"] for s in _streams(out)}
    assert kinds == {"video": "hevc", "audio": "aac"}
    assert _audible(out) > -40.0


# ── A/V sync, measured rather than asserted ──────────────────────────────────
#
# "The timeline looks right" is exactly the kind of claim that passes a
# self-written test while being subtly off, so sync is checked against a source
# whose picture and sound change at the same instant by construction: the frame
# goes white and a 1 kHz tone starts together, twice a second.
#
# **The source is same-instant; the measurement of it is not clean.** The
# periodic pattern plus AAC's frame grid put a drifting, wrapping error into the
# result that has nothing to do with depackr — quantified in the comment inside
# the test. Treat what follows as a bound on gross desync. The accuracy figure
# comes from a single-event source measured differentially against ffmpeg on the
# identical stream, which is the only arrangement in which the fixture's own
# skew cancels; internal/STATE.md carries the numbers and the method.

#: MediaMTX emits sender reports every 10 seconds, measured, on both the video
#: and audio RTCP channels together and never before t=10. A clip has to outlast
#: that to exercise the exact path at all — which is itself the evidence for why
#: §23's fallback is required rather than optional, since a 4-second clip
#: finishes long before the first report lands.
_SR_INTERVAL_S = 10.0


def _video_edges(path) -> list[float]:
    """Times at which the picture goes from dark to white."""
    edges, previous = [], None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for packet in container.demux(stream):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:
                # A clip joins mid-stream, so the opening frames can reference
                # pictures that were never captured. Skipping them is what a
                # player does; failing here would test the fixture, not sync.
                continue
            for frame in frames:
                row = bytes(frame.planes[0])[:frame.width]
                bright = (sum(row) / len(row)) > 128
                if previous is False and bright and frame.pts is not None:
                    edges.append(float(frame.pts * stream.time_base))
                previous = bright
    return edges


def _audio_edges(path, threshold=1000.0) -> list[float]:
    """Times at which the sound goes from silent to tone.

    Position comes from a running sample count, not from frame timestamps. The
    resampler's output frames do not carry a usable ``pts``, and trusting it
    accumulated 24 ms of error per second — enough to fail a sync assertion for
    a reason that has nothing to do with sync.

    Measured in 10 ms windows so the resolution is not the decoder's frame size.
    Silence reads ~8 RMS and the tone ~2866, so the threshold sits in a gap two
    orders of magnitude wide; it is not a tuned number.
    """
    import struct

    edges, previous, position = [], None, 0
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        rate = stream.codec_context.sample_rate
        step = max(1, int(rate * 0.01))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for decoded in container.decode(stream):
            # AAC decodes to planar float; reading those bytes as int16 gives
            # noise that never crosses a threshold, which looks exactly like a
            # silent track.
            for frame in resampler.resample(decoded):
                pcm = bytes(frame.planes[0])[:frame.samples * 2]
                count = len(pcm) // 2
                if not count:
                    continue
                samples = struct.unpack(f"<{count}h", pcm)
                for i in range(0, count, step):
                    window = samples[i:i + step]
                    if not window:
                        continue
                    rms = (sum(v * v for v in window) / len(window)) ** 0.5
                    loud = rms > threshold
                    if previous is False and loud:
                        edges.append((position + i) / rate)
                    previous = loud
                position += count
    return edges


def test_rtcp_sender_reports_are_found_and_used(publish, tmp_path):
    """The exact path, end to end against a server that did not write the test.

    Needs a clip longer than MediaMTX's 10-second report interval; a shorter one
    correctly reports `arrival`, which is the fallback working rather than a
    failure.
    """
    from depackr import clip_rtsp_stream

    url = publish("h264", path="srsync", audio="pcma", sync=True)
    out = tmp_path / "sr.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=_SR_INTERVAL_S + 3.0,
                              read_timeout=6.0, audio=True)

    assert result.success, result.error
    assert result.audio.sync_source == "rtcp", (
        "no sender report was used over a window that outlasts MediaMTX's "
        "10 s interval — either the RTCP channel routing or the SR parse "
        "stopped working, and the fallback hides it"
    )


def test_the_picture_and_the_sound_change_at_the_same_time(publish, tmp_path):
    """A gross-desync guard, not an accuracy measurement — see the long comment
    below for why the number it prints is the fixture's and not depackr's.

    Kept because it is the only sync check that runs on every machine with
    `mediamtx` and `ffmpeg`, and it catches the failures that actually happen:
    anchoring on the wrong origin, a wrong NTP epoch, a wrong clock rate.
    """
    from depackr import clip_rtsp_stream

    url = publish("h264", path="avsync", audio="pcma", sync=True)
    out = tmp_path / "sync.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=_SR_INTERVAL_S + 3.0,
                              read_timeout=6.0, audio=True)
    assert result.success, result.error

    video, audio = _video_edges(out), _audio_edges(out)
    assert len(video) >= 2, f"no white transitions found: {video}"
    assert len(audio) >= 2, f"no tone onsets found: {audio}"

    # Pair each video edge with the nearest audio edge: the clip can begin
    # mid-flash, so the two lists may start on opposite halves of a cycle.
    offsets = [min(audio, key=lambda a: abs(a - v)) - v for v in video]
    mean = sum(offsets) / len(offsets)

    # **This is a gross-error bound, NOT a measurement of depackr's accuracy.**
    # An earlier version of this comment claimed the ~42 ms it observes is
    # depackr's systematic offset. It is not. Running this fixture *alone* —
    # ffmpeg straight to an .mp4, no depackr and no MediaMTX in the loop — and
    # applying the exact pairing below yields a mean of 37.5 ms. The number was
    # always the fixture's.
    #
    # Two artifacts produce it, and neither cancels under averaging:
    #
    # 1. **AAC quantizes the tone onset to its 1024-sample frame grid**, which
    #    at 8 kHz is 128 ms. The 0.5 s gate lands on sample 4096 (0.512 s), the
    #    1.5 s gate on 12288 (1.536 s) — successive onsets step by 8192 samples
    #    = 1.024 s while the video edges step by exactly 1.000 s. That is a
    #    **+24 ms-per-cycle ramp, not random scatter**, so averaging returns the
    #    ramp's midpoint and the answer depends on clip length and start phase.
    # 2. **Nearest-neighbor pairing folds any offset modulo the 1 s pattern
    #    period**, so the ramp wraps rather than growing, which is what made it
    #    look like a stable systematic value.
    #
    # Measured unaliased on the fixture alone, first video edge against first
    # audio edge, the two are -8 ms apart — one 10 ms detection window from
    # zero. The real accuracy figure comes from a single-event source instead:
    # see the sync section of internal/STATE.md.
    #
    # What this assertion still earns its keep for is gross error, and those
    # failures are not marginal. Anchoring audio on its own first packet
    # instead of the video origin misses by however much trim_to_first_keyframe
    # discarded — typically most of a second — and a mistaken NTP epoch or
    # clock rate misses by more. Both blow through 80 ms without ambiguity.
    assert abs(mean) < 0.08, (
        f"picture and sound are systematically {mean * 1000:.0f} ms apart; "
        f"they were generated at the same instant. "
        f"video={[round(v, 3) for v in video]} "
        f"audio={[round(a, 3) for a in audio]} "
        f"sync_source={result.audio.sync_source}"
    )


def test_aac_is_copied_rather_than_re_encoded(publish, tmp_path):
    """The copy rung, against an implementation that did not write this code.

    Cameras rarely emit AAC, so ffmpeg's own RTSP muxer is the only real
    RFC 3640 sender available. This does run on a real wire — what it cannot
    claim is to be representative of what every sender actually does, so
    read it as completeness rather than as evidence about the common case.

    Copy rather than transcode is the assertion that matters: re-encoding AAC to
    AAC is generation loss for nothing, and the whole reason the ladder has a
    first rung.
    """
    from depackr import clip_rtsp_stream

    url = publish("h264", path="aacav", audio="aac")
    out = tmp_path / "aac.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=2.0, audio=True)

    assert result.success, result.error
    assert result.audio is not None, "no audio track was reported"
    assert result.audio.action == "copy", result.audio.detail
    assert result.audio.codec == "mpeg4-generic"

    kinds = {s["codec_type"]: s for s in _streams(out)}
    assert set(kinds) == {"video", "audio"}
    assert kinds["audio"]["codec_name"] == "aac"
    assert int(kinds["audio"]["sample_rate"]) == 44100
    assert _audible(out) > -40.0, "the copied AAC track decoded to silence"
