"""The audio output path: what to do with a track, and doing it.

Two separable questions, tested separately because they fail differently.

**The plan** is policy. Camera audio is overwhelmingly G.711, PyAV will not put
G.711 in an `.mp4` or an `.mkv`, and ffmpeg's answer — stream-copy and abort the
whole mux when it doesn't fit — loses the video too. depackr normalizes instead:
decode whatever arrived, output AAC, and only give up on the audio if it cannot
be decoded at all. The plan says which of those happened and why.

**The decode** is arithmetic, and its one interesting case is a hole. A lost
audio packet must come out the far end as *silence of the right length*, because
the alternative is a track that plays back short and drifts from the video from
the hole onwards — the same silent-and-plausible failure the depacketizer's gap
contract exists to preserve. Preserving it there and then closing it up here
would make those tests decorative.
"""
from __future__ import annotations

import pytest

pytest.importorskip("av")

from depackr.codec.audio_out import (
    contiguous_runs,
    decode_to_pcm,
    plan_audio,
)
from depackr.depacketize.access import AccessUnit
from depackr.depacketize.codecs import AudioFormat

G711 = AudioFormat(codec="pcm_alaw", name="PCMA", payload_type=8,
                   clock_rate=8000, channels=1)
G726 = AudioFormat(codec="adpcm_g726", name="G726-32", payload_type=97,
                   clock_rate=8000, channels=1, code_size=4)
AAC = AudioFormat(codec="aac", name="mpeg4-generic", payload_type=97,
                  clock_rate=44100, channels=2)
OPUS = AudioFormat(codec="opus", name="opus", payload_type=111,
                   clock_rate=48000, channels=2)

PTIME = 160  # 20 ms at 8 kHz


def _units(count, *, start_ts=1000, step=PTIME, size=PTIME, skip=()):
    """Audio units on an even cadence, optionally missing some.

    A skipped index leaves its timestamp slot empty — the shape a lost packet
    produces — rather than renumbering, which would hide the gap.
    """
    return [AccessUnit(timestamp=start_ts + i * step,
                       data=bytes([0x40 + (i % 8)]) * size,
                       keyframe=True, complete=True)
            for i in range(count) if i not in skip]


# ── the plan ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("ext", [".mp4", ".mkv", ".mov"])
def test_g711_is_normalized_to_aac_in_every_container(ext):
    """Including `.mov`, which *would* accept G.711 verbatim.

    Copying there and transcoding elsewhere would make the same camera produce
    two different audio codecs depending on the file extension. One predictable
    output beats a marginal lossless win on one container.
    """
    plan = plan_audio(G711, ext)

    assert plan.action == "transcode"
    assert plan.codec == "aac"
    assert "pcm_alaw" in plan.detail and "aac" in plan.detail


def test_g726_is_normalized_to_aac():
    plan = plan_audio(G726, ".mp4")

    assert (plan.action, plan.codec) == ("transcode", "aac")


@pytest.mark.parametrize(("fmt", "expected"), [(AAC, "aac"), (OPUS, "opus")])
def test_a_codec_that_needs_no_normalizing_is_copied(fmt, expected):
    """AAC→AAC and Opus→AAC are generation loss for nothing. Both mux into all
    three containers as they are, so the transcode rung is skipped."""
    plan = plan_audio(fmt, ".mp4")

    assert plan.action == "copy"
    assert plan.codec == expected


def test_an_unknown_container_extension_still_plans_aac():
    """The target is fixed rather than negotiated per container, so an
    extension we have never seen does not need a table entry to work."""
    assert plan_audio(G711, ".m4v").codec == "aac"


# ── run detection: where the holes are ───────────────────────────────────────

def test_an_unbroken_track_is_one_run():
    runs = contiguous_runs(_units(5), G711)

    assert len(runs) == 1
    assert runs[0].start_ts == 1000
    assert len(runs[0].data) == 5 * PTIME


def test_a_hole_splits_the_track_and_keeps_its_position():
    """The run after the gap must remember *where* it belongs. Concatenating
    the two runs would produce a track one packet shorter than reality, with
    everything after the hole 20 ms early and staying that way."""
    runs = contiguous_runs(_units(5, skip=(2,)), G711)

    assert len(runs) == 2
    assert (runs[0].start_ts, len(runs[0].data)) == (1000, 2 * PTIME)
    assert (runs[1].start_ts, len(runs[1].data)) == (1000 + 3 * PTIME, 2 * PTIME)


def test_g726_run_length_is_measured_in_codewords_not_bytes():
    """At 4 bits per sample a 160-byte payload is 320 samples, so an even
    cadence advances the timestamp by 320. Measuring the gap in bytes would see
    a discontinuity on every packet and split a clean track into runs of one."""
    units = [AccessUnit(timestamp=1000 + i * 320, data=b"\x11" * 160,
                        keyframe=True, complete=True) for i in range(4)]

    runs = contiguous_runs(units, G726)

    assert len(runs) == 1
    assert len(runs[0].data) == 4 * 160


def test_no_units_is_no_runs():
    assert contiguous_runs([], G711) == []


# ── decode: the hole becomes silence of the right length ─────────────────────

def test_decoding_yields_one_sample_per_g711_byte():
    pcm, samples = decode_to_pcm(_units(5), G711, origin_ts=1000)

    assert samples == 5 * PTIME
    assert len(pcm) == samples * 2, "s16 mono is two bytes a sample"


def test_a_hole_is_filled_with_silence_not_closed_up():
    """The assertion that makes the whole gap contract worth having.

    Five packets with the third missing must decode to five packets' worth of
    audio, not four — otherwise every subsequent frame arrives 20 ms early and
    the drift accumulates with each hole.
    """
    pcm, samples = decode_to_pcm(_units(5, skip=(2,)), G711, origin_ts=1000)

    assert samples == 5 * PTIME, "the lost packet's duration left the timeline"
    gap = pcm[2 * PTIME * 2:3 * PTIME * 2]
    assert gap == b"\x00" * (PTIME * 2), "the hole should be silence"
    assert pcm[:2 * PTIME * 2] != b"\x00" * (2 * PTIME * 2), \
        "the surviving audio should not be silence — that would pass vacuously"


def test_audio_arriving_before_the_video_origin_is_trimmed():
    """`trim_to_first_keyframe` can drop seconds of video. Anchoring the audio
    at its own first packet instead of at the video's origin puts the whole
    track early by exactly the trimmed interval — large, silent, and plausible.
    """
    pcm, samples = decode_to_pcm(_units(5), G711, origin_ts=1000 + 2 * PTIME)

    assert samples == 3 * PTIME
    assert len(pcm) == samples * 2


def test_audio_starting_after_the_video_origin_is_padded_at_the_front():
    """The mirror case: the audio track joined late, so the clip opens with
    silence rather than with the audio slid backwards onto the video's start."""
    pcm, samples = decode_to_pcm(_units(3, start_ts=1000 + 2 * PTIME), G711,
                                 origin_ts=1000)

    assert samples == 5 * PTIME
    assert pcm[:2 * PTIME * 2] == b"\x00" * (2 * PTIME * 2)


def test_an_undecodable_payload_reports_rather_than_raising():
    """G.726 with a code size the decoder rejects. The clip must still be
    written — losing the video to an audio problem is the failure this whole
    path exists to avoid."""
    broken = AudioFormat(codec="adpcm_g726", name="G726-32", payload_type=97,
                         clock_rate=8000, channels=1, code_size=99)

    pcm, samples = decode_to_pcm(_units(3), broken, origin_ts=1000)

    assert pcm == b""
    assert samples == 0


# ── RTCP-anchored sync ───────────────────────────────────────────────────────

def test_rtcp_reports_give_an_exact_origin():
    """Two sender reports place both media clocks on one wallclock, so the
    audio tick matching video PTS 0 is arithmetic rather than an assumption.

    Here the video SR says video tick 900000 was at NTP t, and the audio SR says
    audio tick 80000 was at NTP t+1. The clip's origin is 0.5s into the video
    track, i.e. NTP t+0.5 — half a second *before* the audio report, so 4000
    audio ticks below it.
    """
    from depackr.codec.audio_out import align_origin_rtcp
    from depackr.depacketize.rtcp import SenderReport

    video_sr = SenderReport(ssrc=1, ntp_seconds=3900000000.0, rtp_timestamp=900000)
    audio_sr = SenderReport(ssrc=2, ntp_seconds=3900000001.0, rtp_timestamp=80000)

    origin = align_origin_rtcp(
        video_origin=900000 + 45000, video_rate=90000,
        video_sr=video_sr, audio_sr=audio_sr, audio_rate=8000)

    assert origin == 80000 - 4000


def test_the_ntp_offset_between_the_two_reports_is_honored():
    """The reports are not simultaneous — they are sent on independent
    schedules. Ignoring the gap between them and pairing the RTP timestamps
    directly is the mistake that makes RTCP sync no better than guessing."""
    from depackr.codec.audio_out import align_origin_rtcp
    from depackr.depacketize.rtcp import SenderReport

    video_sr = SenderReport(ssrc=1, ntp_seconds=1000.0, rtp_timestamp=0)
    same_instant = SenderReport(ssrc=2, ntp_seconds=1000.0, rtp_timestamp=0)
    two_s_later = SenderReport(ssrc=2, ntp_seconds=1002.0, rtp_timestamp=0)

    a = align_origin_rtcp(video_origin=0, video_rate=90000,
                          video_sr=video_sr, audio_sr=same_instant,
                          audio_rate=8000)
    b = align_origin_rtcp(video_origin=0, video_rate=90000,
                          video_sr=video_sr, audio_sr=two_s_later,
                          audio_rate=8000)

    assert a == 0
    assert b == -2 * 8000, "two seconds of audio clock, in the right direction"


def test_a_missing_report_falls_back_rather_than_failing():
    """SR arrives every few seconds on its own schedule, so a short clip can
    legitimately finish before one lands. Refusing the audio over it would be
    the ffmpeg strictness this whole path exists to avoid."""
    from depackr.codec.audio_out import align_origin_rtcp
    from depackr.depacketize.rtcp import SenderReport

    sr = SenderReport(ssrc=1, ntp_seconds=1000.0, rtp_timestamp=0)

    assert align_origin_rtcp(video_origin=0, video_rate=90000,
                             video_sr=None, audio_sr=sr, audio_rate=8000) is None
    assert align_origin_rtcp(video_origin=0, video_rate=90000,
                             video_sr=sr, audio_sr=None, audio_rate=8000) is None


def test_the_video_clock_wrap_does_not_produce_a_four_billion_tick_offset():
    """The video origin can sit just past a 32-bit wrap from the report that
    describes it. A plain subtraction is then wrong by the whole modulus, and
    because this value scales a media offset the result is not a wrong file —
    it is a request for four billion samples of silence."""
    from depackr.codec.audio_out import align_origin_rtcp
    from depackr.depacketize.rtcp import SenderReport

    just_before_wrap = (1 << 32) - 45000
    video_sr = SenderReport(ssrc=1, ntp_seconds=1000.0,
                            rtp_timestamp=just_before_wrap)
    audio_sr = SenderReport(ssrc=2, ntp_seconds=1000.0, rtp_timestamp=50000)

    # 45000 video ticks past the report is exactly the wrap point, 0.5s on.
    origin = align_origin_rtcp(video_origin=0, video_rate=90000,
                               video_sr=video_sr, audio_sr=audio_sr,
                               audio_rate=8000)

    assert origin == 50000 + 4000


# ── AAC on the output path ───────────────────────────────────────────────────

AAC_LC = AudioFormat(codec="aac", name="mpeg4-generic", payload_type=97,
                     clock_rate=44100, channels=2, config=b"\x12\x10")
LATM = AudioFormat(codec="aac_latm", name="MP4A-LATM", payload_type=96,
                   clock_rate=44100, channels=2,
                   config=bytes.fromhex("40002320"))


def test_aac_with_a_config_is_copied():
    from depackr.codec.audio_out import prepare_audio
    from depackr.depacketize.access import AccessUnit

    units = [AccessUnit(timestamp=1000 + i * 1024, data=b"\x21" * 40,
                        keyframe=True, complete=True) for i in range(4)]

    prepared = prepare_audio(units, AAC_LC, origin_ts=1000, out_path="x.mp4")

    assert prepared.track.action == "copy"
    assert prepared.extradata == b"\x12\x10", "the ASC must reach the container"


def test_aac_without_a_config_is_dropped_with_a_reason():
    """No AudioSpecificConfig means the container has nothing to describe the
    stream with and rejects every packet. Saying so beats writing a track
    nothing can open."""
    from depackr.codec.audio_out import prepare_audio
    from depackr.depacketize.access import AccessUnit

    naked = AudioFormat(codec="aac", name="mpeg4-generic", payload_type=97,
                        clock_rate=44100, channels=2)
    units = [AccessUnit(timestamp=1000, data=b"\x21" * 40, keyframe=True,
                        complete=True)]

    prepared = prepare_audio(units, naked, origin_ts=1000, out_path="x.mp4")

    assert prepared.track.action == "dropped"
    assert "config=" in prepared.track.detail


def test_latm_is_not_copied_through():
    """An RFC 6416 payload is an AudioMuxElement, not a bare access unit. MP4
    wants the latter, so copying LATM would write a track whose every packet
    carries framing the decoder is not expecting — playable-looking, silent."""
    from depackr.codec.audio_out import plan_audio

    assert plan_audio(LATM, "out.mp4").action == "transcode"


def test_latm_has_no_decode_route_yet_and_says_so():
    """The ladder's third rung doing its job on ourselves rather than on
    ffmpeg: no decoder here, so the audio is dropped with a stated reason and
    the clip is still written."""
    from depackr.codec.audio_out import prepare_audio
    from depackr.depacketize.access import AccessUnit

    units = [AccessUnit(timestamp=1000, data=b"\x47" * 60, keyframe=True,
                        complete=True)]

    prepared = prepare_audio(units, LATM, origin_ts=1000, out_path="x.mp4")

    assert prepared.track.action == "dropped"
    assert "decoded" in prepared.track.detail
