"""Clips with sound: the multi-track mux, and the promise never to abort.

Three things are pinned here, in order of how badly they fail when wrong.

**The file always gets written.** ffmpeg's `-c copy` on a G.711/mp4 pair kills
the whole mux and produces nothing — the video is lost to an audio problem. That
is the failure depackr exists not to have, so the degrade-to-video-only rung is
tested as a real path with a real trigger, not asserted as an intention.

**The video branch is untouched.** It is proven across four codecs, the
benchmark and the interop suite; audio must not perturb its PTS/DTS
reconstruction, its reorder-lag arithmetic or its extradata. The parity test
here is blunt on purpose: the same units muxed with and without audio must
produce the same video stream.

**The two clocks are reconciled.** Audio and video have independent, randomly
based RTP timestamp spaces on different rates, so the audio origin has to be
*derived* from the video's. Getting it wrong is a desync that plays fine and
looks plausible.
"""
from __future__ import annotations

import io
import json
import pathlib
import subprocess
import tempfile

import pytest

av = pytest.importorskip("av")

from synth import make_rtp_pkt

from depackr.codec.audio_out import AudioRequest, align_origin
from depackr.codec.clip import capture_clip
from depackr.depacketize.access import AccessUnit
from depackr.depacketize.codecs import AudioFormat
from depackr.depacketize.source import interleaved_source
from depackr.depacketize.stats import DepackStats

VIDEO_RATE = 90000
AUDIO_RATE = 8000
PTIME = 160                       # 20 ms at 8 kHz
FRAME_TICKS = VIDEO_RATE // 15    # 15 fps

G711 = AudioFormat(codec="pcm_alaw", name="PCMA", payload_type=8,
                   clock_rate=AUDIO_RATE, channels=1)

_TMP = pathlib.Path(tempfile.mkdtemp(prefix="depackr-clip-audio-"))


# ── fixtures: real encoded media, because a mux that writes an unplayable
#    file is the failure that matters and only a real demuxer catches it ──────

def _h264_units(frames=20, start_ts=100000):
    """Real H.264 access units, as depackr would emit them."""
    import fractions

    buf = io.BytesIO()
    out = av.open(buf, "w", format="h264")
    stream = out.add_stream("libx264", rate=15)
    stream.width, stream.height = 160, 120
    stream.pix_fmt = "yuv420p"
    stream.time_base = fractions.Fraction(1, 15)
    stream.codec_context.options = {"preset": "ultrafast", "g": "4"}
    for i in range(frames):
        frame = av.VideoFrame(160, 120, "yuv420p")
        for plane in frame.planes:
            plane.update(bytes([(i * 17) % 251]) * plane.buffer_size)
        frame.pts = i
        frame.time_base = fractions.Fraction(1, 15)
        out.mux(stream.encode(frame))
    out.mux(stream.encode(None))
    out.close()

    data = buf.getvalue()
    ctx = av.CodecContext.create("h264", "r")
    packets = list(ctx.parse(data)) + list(ctx.parse(b""))
    return [AccessUnit(timestamp=start_ts + i * FRAME_TICKS, data=bytes(p),
                       keyframe=bool(p.is_keyframe), complete=True)
            for i, p in enumerate(packets)]


def _alaw_units(count, *, start_ts=500000, skip=()):
    """Real A-law payloads — a tone, so silence is distinguishable from audio."""
    import math
    import struct

    pcm = struct.pack(f"<{count * PTIME}h",
                      *[int(9000 * math.sin(k * 0.11))
                        for k in range(count * PTIME)])
    enc = av.CodecContext.create("pcm_alaw", "w")
    enc.sample_rate, enc.layout, enc.format = AUDIO_RATE, "mono", "s16"
    frame = av.AudioFrame(format="s16", layout="mono", samples=count * PTIME)
    frame.planes[0].update(pcm)
    frame.rate = AUDIO_RATE
    alaw = b"".join(bytes(p) for p in enc.encode(frame)) \
        + b"".join(bytes(p) for p in enc.encode(None))
    alaw = alaw[:count * PTIME].ljust(count * PTIME, b"\xd5")

    return [AccessUnit(timestamp=start_ts + i * PTIME,
                       data=alaw[i * PTIME:(i + 1) * PTIME],
                       keyframe=True, complete=True)
            for i in range(count) if i not in skip]


class _Replay:
    """Collector stand-in: canned video units, real RTP for the audio track.

    The audio side is deliberately *not* canned. `capture_clip` reads audio by
    calling `collector.packets(...)` and depacketizing the result, and that
    second-read path is part of what these tests are here to pin — handing it
    finished access units would skip it.
    """

    def __init__(self, video, audio_units=None):
        self._video = video
        self._raw = b"".join(
            make_rtp_pkt(channel=2, payload=unit.data, seq=i + 1, pt=8,
                         timestamp=unit.timestamp)
            for i, unit in enumerate(audio_units or []))
        self.bytes_read = sum(len(u.data) for u in video)
        self.bytes_last_round = self.bytes_read

    def collect(self, window, *, allow_early_stop):
        self.bytes_last_round = 0

    def packets(self, stats, select=None):
        return interleaved_source(self._raw, select or 0, stats=stats)

    def diagnose(self):
        return {}


def _run_clip(tmp_path, video, audio_units=None, *, fmt=G711, ext="mp4",
              seconds=1.0):
    """Drive capture_clip's post-collection half with canned video units."""
    import depackr.codec.clip as clipmod
    from depackr.codec._collect_units import Collected

    tmp_path.mkdir(parents=True, exist_ok=True)
    out = tmp_path / f"out.{ext}"
    original_collect = clipmod.collect_access_units

    def _canned_collect(coll, codec_format, *, is_satisfied, **kw):
        return Collected(units=list(video), stats=DepackStats(),
                         rtp_bytes=coll.bytes_read,
                         satisfied=True, reason=None)

    clipmod.collect_access_units = _canned_collect
    try:
        request = None
        if audio_units is not None:
            request = AudioRequest(fmt=fmt, select=2)
        return capture_clip(_Replay(video, audio_units), "h264", str(out),
                            seconds=seconds, audio=request), out
    finally:
        clipmod.collect_access_units = original_collect


def _probe(path):
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=index,codec_type,codec_name,duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(raw)["streams"]


# ── the two clocks ───────────────────────────────────────────────────────────

def test_the_audio_origin_is_derived_from_the_video_origin():
    """Two tracks, two independent random timestamp bases, two clock rates.

    The audio tick that corresponds to video PTS 0 is found by measuring how far
    into the *video* track the origin sits and converting that interval to the
    audio clock. Half a second of video at 90 kHz is 45000 ticks; the same half
    second of audio at 8 kHz is 4000.
    """
    origin = align_origin(video_origin=100000 + 45000, video_start=100000,
                          video_rate=VIDEO_RATE,
                          audio_start=500000, audio_rate=AUDIO_RATE)

    assert origin == 500000 + 4000


def test_an_untrimmed_clip_anchors_audio_at_its_own_start():
    assert align_origin(video_origin=100000, video_start=100000,
                        video_rate=VIDEO_RATE, audio_start=500000,
                        audio_rate=AUDIO_RATE) == 500000


# ── a clip with sound ────────────────────────────────────────────────────────

def test_g711_audio_lands_in_the_file_as_aac(tmp_path):
    video = _h264_units()
    result, path = _run_clip(tmp_path, video, _alaw_units(60))

    assert result.success is True
    assert result.audio is not None
    assert result.audio.action == "transcode"
    assert result.audio.codec == "PCMA", "the result should say what arrived"
    assert result.audio.output_codec == "aac", "and what was written"

    streams = _probe(path)
    kinds = {s["codec_type"]: s["codec_name"] for s in streams}
    assert kinds == {"video": "h264", "audio": "aac"}


def test_the_audio_track_is_as_long_as_the_video_asked_for(tmp_path):
    """A track that stops early is the shape a mis-anchored or gap-collapsed
    decode produces, and it plays without complaint."""
    video = _h264_units(frames=20)
    result, path = _run_clip(tmp_path, video, _alaw_units(60), seconds=1.0)

    audio = next(s for s in _probe(path) if s["codec_type"] == "audio")
    assert float(audio["duration"]) == pytest.approx(1.0, abs=0.15)
    assert result.audio.duration_s == pytest.approx(1.0, abs=0.15)


def test_asking_for_no_audio_leaves_the_result_and_the_file_video_only(tmp_path):
    result, path = _run_clip(tmp_path, _h264_units(), None)

    assert result.success is True
    assert result.audio is None
    assert [s["codec_type"] for s in _probe(path)] == ["video"]


# ── the promise: always write something ──────────────────────────────────────

def test_undecodable_audio_degrades_to_video_only_and_says_why(tmp_path):
    """The rung that is the whole point. G.726 at a code size the decoder
    refuses — the file must still be written, with the video intact."""
    broken = AudioFormat(codec="adpcm_g726", name="G726-32", payload_type=97,
                         clock_rate=AUDIO_RATE, channels=1, code_size=99)
    video = _h264_units()

    result, path = _run_clip(tmp_path, video, _alaw_units(60), fmt=broken)

    assert result.success is True, "audio must never take the video down"
    assert path.exists() and result.bytes_written > 0
    assert result.audio.action == "dropped"
    assert "decoded" in result.audio.detail, (
        "a drop has to say which kind it was — 'could not be decoded' and "
        "'nothing arrived' are different diagnoses and lead somewhere "
        f"different, got {result.audio.detail!r}"
    )
    assert [s["codec_type"] for s in _probe(path)] == ["video"]


def test_an_empty_audio_selection_degrades_rather_than_writing_a_dead_track(tmp_path):
    """The audio track was negotiated but nothing arrived on it. An empty
    stream in the container is worse than no stream — players show it and it
    plays nothing."""
    result, path = _run_clip(tmp_path, _h264_units(), [])

    assert result.success is True
    assert result.audio.action == "dropped"
    assert "arrived" in result.audio.detail, (
        "an empty track and an undecodable one must not report the same "
        f"reason — one is a wiring problem, the other a codec one, got "
        f"{result.audio.detail!r}"
    )
    assert [s["codec_type"] for s in _probe(path)] == ["video"]


# ── the video branch must not move ───────────────────────────────────────────

def test_adding_audio_does_not_change_the_video_stream(tmp_path):
    """Blunt on purpose. The video path carries every hard-won behavior in this
    codebase — the strictly-increasing DTS nudge, the reorder-lag PTS shift, the
    extradata recovery — and none of it may shift because a second stream
    appeared beside it."""
    video = _h264_units()
    silent, silent_path = _run_clip(tmp_path / "a", video, None)
    sounded, sounded_path = _run_clip(tmp_path / "b", video, _alaw_units(60))

    assert silent.frames == sounded.frames
    assert silent.duration_s == sounded.duration_s

    def _video_packets(path):
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            return [(p.pts, p.dts, p.size)
                    for p in container.demux(stream) if p.size]

    silent_packets = _video_packets(silent_path)
    assert len(silent_packets) > 5, "nothing to compare — the check would be vacuous"
    assert silent_packets == _video_packets(sounded_path)


def test_the_result_dict_reports_the_audio_decision(tmp_path):
    """`why does my clip have AAC when the camera sent A-law` has to be
    answerable from the result object, not by reproducing the run."""
    result, _ = _run_clip(tmp_path, _h264_units(), _alaw_units(60))

    d = result.to_dict()

    assert d["audio"]["codec"] == "PCMA"
    assert d["audio"]["output_codec"] == "aac"
    assert d["audio"]["action"] == "transcode"
    assert "pcm_alaw" in d["audio"]["detail"]


# ── which clock the sync came from ───────────────────────────────────────────

class _ReplayWithReports(_Replay):
    """A collector that also serves sender reports, like the real ones do."""

    def __init__(self, video, audio_units=None, reports=None):
        super().__init__(video, audio_units)
        self._reports = reports or {}

    def sender_reports(self, select=None):
        report = self._reports.get(select)
        return [report] if report is not None else []


def _clip_with_reports(tmp_path, video, audio_units, reports):
    import depackr.codec.clip as clipmod
    from depackr.codec._collect_units import Collected

    tmp_path.mkdir(parents=True, exist_ok=True)
    out = tmp_path / "out.mp4"
    original = clipmod.collect_access_units
    clipmod.collect_access_units = lambda coll, fmt, *, is_satisfied, **kw: Collected(
        units=list(video), stats=DepackStats(), rtp_bytes=coll.bytes_read,
        satisfied=True, reason=None)
    try:
        return capture_clip(
            _ReplayWithReports(video, audio_units, reports), "h264", str(out),
            seconds=1.0, audio=AudioRequest(fmt=G711, select=2)), out
    finally:
        clipmod.collect_access_units = original


def test_sender_reports_are_used_when_both_tracks_have_one():
    """`sync_source` is not decoration — it is the difference between an exact
    answer and one that is right to within network jitter, and a caller
    forensically timestamping a clip needs to know which they got."""
    from depackr.depacketize.rtcp import SenderReport

    video = _h264_units()
    reports = {
        None: SenderReport(ssrc=1, ntp_seconds=1000.0, rtp_timestamp=100000),
        2: SenderReport(ssrc=2, ntp_seconds=1000.0, rtp_timestamp=500000),
    }

    result, _ = _clip_with_reports(_TMP / "rtcp", video, _alaw_units(60), reports)

    assert result.success, result.error
    assert result.audio.sync_source == "rtcp"


def test_one_missing_report_falls_back_rather_than_half_syncing():
    """A video report with no audio one cannot place the two clocks together.
    Using it anyway — pairing an exact video instant with a guessed audio one —
    would be worse than the honest fallback, and would report itself as exact.
    """
    from depackr.depacketize.rtcp import SenderReport

    video = _h264_units()
    reports = {None: SenderReport(ssrc=1, ntp_seconds=1000.0, rtp_timestamp=100000)}

    result, _ = _clip_with_reports(_TMP / "half", video, _alaw_units(60), reports)

    assert result.success, result.error
    assert result.audio.sync_source == "arrival"


def test_no_reports_at_all_is_the_arrival_fallback():
    video = _h264_units()

    result, _ = _clip_with_reports(_TMP / "none", video, _alaw_units(60), {})

    assert result.audio.sync_source == "arrival"


def test_the_reported_offset_is_what_the_reports_actually_moved():
    """The number that makes a field measurement checkable.

    A clip from a real camera has no known-good A/V edge, so an offset observed
    in the written file cannot be called right or wrong on its own. It *can* be
    compared against what the camera's own sender reports asked for — and when
    those agree, depackr is faithfully applying the published alignment, which
    is the part depackr is answerable for.

    Here the reports place the audio one second of audio clock away from where
    arrival anchoring would, so the field must read -1000 ms.
    """
    from depackr.depacketize.rtcp import SenderReport

    video = _h264_units()
    audio = _alaw_units(60, start_ts=500000)
    # Both reports at the same NTP instant, so the audio origin is pinned at
    # the audio SR's own timestamp — one second below where the track starts.
    reports = {
        None: SenderReport(ssrc=1, ntp_seconds=1000.0,
                           rtp_timestamp=video[0].timestamp),
        2: SenderReport(ssrc=2, ntp_seconds=1000.0,
                        rtp_timestamp=500000 - AUDIO_RATE),
    }

    result, _ = _clip_with_reports(_TMP / "offset", video, audio, reports)

    assert result.audio.sync_source == "rtcp"
    assert result.audio.sync_offset_ms == pytest.approx(-1000.0, abs=1.0)


def test_the_offset_is_zero_when_the_fallback_was_used():
    """`arrival` and a non-zero offset would be a contradiction — there is
    nothing to have moved away from."""
    result, _ = _clip_with_reports(_TMP / "zero", _h264_units(),
                                   _alaw_units(60), {})

    assert result.audio.sync_source == "arrival"
    assert result.audio.sync_offset_ms == 0.0


def test_the_offset_reaches_the_result_dict():
    result, _ = _clip_with_reports(_TMP / "dict", _h264_units(),
                                   _alaw_units(60), {})

    assert result.to_dict()["audio"]["sync_offset_ms"] == 0.0
