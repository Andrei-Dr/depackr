# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""WHEP audio, on a real wire.

Phase 4 shipped WHEP audio with hermetic pinning only — the offer, the answer
and the tap. None of those is the thing that broke last time: the payload-type
selection bug was invisible to a single server and only surfaced against a
second one, because the failure lives in *which* track depackr picks off a real
negotiated answer, not in the shapes a canned test asserts.

So this drives the whole path against MediaMTX serving WHEP: publish H.264 +
G.711 over RTSP, read it back through ``clip_whep_stream(audio=True)``, and prove
the sound the publisher sent actually reaches the file. MediaMTX serves RTSP and
WHEP from one ingest simultaneously, so the ``publish`` fixture is reused
unchanged — only the read-back URL changes to the WHEP endpoint.
"""
from __future__ import annotations

import json
import subprocess

import pytest


def _streams(path) -> list[dict]:
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,sample_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(raw)["streams"]


def _audible(path) -> float:
    """Peak audio level in dBFS — separates "a track exists" from "the track
    holds the sound that was sent". A pipeline that decoded nothing writes a
    correctly-timed track of digital silence and passes every structural check;
    this is what notices."""
    out = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(path), "-af", "volumedetect",
         "-f", "null", "-"],
        capture_output=True, text=True, check=False).stderr
    for line in out.splitlines():
        if "max_volume" in line:
            return float(line.split("max_volume:")[1].strip().split()[0])
    raise AssertionError(f"volumedetect reported nothing:\n{out[-1500:]}")


@pytest.mark.integration
@pytest.mark.parametrize("audio", ["pcma", "pcmu"])
def test_whep_g711_audio_reaches_the_file_as_aac(mediamtx, publish, tmp_path,
                                                 audio):
    """The structural half: G.711 offered, negotiated, tapped, transcoded, muxed.

    ``publish`` feeds MediaMTX over RTSP; the read-back is the WHEP endpoint for
    the same path, so this exercises the WHEP ingest and audio-transceiver path
    end to end rather than the RTSP one.
    """
    clip_whep_stream = pytest.importorskip("depackr").clip_whep_stream

    path = f"whepav{audio}"
    publish("h264", path=path, audio=audio)
    url = mediamtx.whep_url(path)
    out = tmp_path / f"whep-{audio}.mp4"

    result = clip_whep_stream(url, str(out), seconds=3.0, audio=True)

    assert result.success, result.error
    assert result.audio is not None, "no audio track was reported at all"
    assert result.audio.action == "transcode", result.audio.detail
    assert result.audio.output_codec == "aac"

    kinds = {s["codec_type"]: s for s in _streams(out)}
    assert set(kinds) == {"video", "audio"}
    assert kinds["video"]["codec_name"] == "h264"
    assert kinds["audio"]["codec_name"] == "aac"


@pytest.mark.integration
def test_whep_audio_is_the_tone_that_was_sent_not_silence(mediamtx, publish,
                                                          tmp_path):
    """The non-vacuity check for the whole WHEP audio path.

    Every structural assertion above passes on a pipeline that decodes to
    nothing. A 440 Hz tone is published, so something has to come out — this is
    what catches a tap that hands over empty payloads, or an anchor that drops
    the track.
    """
    clip_whep_stream = pytest.importorskip("depackr").clip_whep_stream

    publish("h264", path="wheptone", audio="pcma")
    url = mediamtx.whep_url("wheptone")
    out = tmp_path / "whep-tone.mp4"

    result = clip_whep_stream(url, str(out), seconds=3.0, audio=True)
    assert result.success, result.error

    peak = _audible(out)
    assert peak > -40.0, (
        f"the WHEP audio track is effectively silent ({peak} dBFS) — a tone was "
        f"published, so the tap, decode, or anchoring dropped it"
    )
