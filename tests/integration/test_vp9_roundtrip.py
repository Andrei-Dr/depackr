# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""VP9 end to end, on a real wire.

The sibling of `test_vp8_roundtrip.py`, and deliberately the *negative* of it
in one respect: VP9 goes into `.mp4` perfectly well (§26a, measured), so this
is where the container policy has to prove it does **nothing** when the codec
and the container agree. A policy that only ever refuses is a policy nobody
can distinguish from a bug.

The same division of labor applies as for VP8, and for the same measured
reason (§26f): ffmpeg's VP9 packetizer emits **one** descriptor shape — a
single byte carrying only `B`/`E`, no I/P/L/F/V — on every packet sampled. So
the PictureID, layer-index, flexible-mode and scalability-structure branches
are *not* exercised here. They are covered hermetically in `tests/test_vp9.py`,
including against a libvpx oracle. What this file proves is the foreign
packetizer on the shape it does send, the front doors, and the policy.
"""
from __future__ import annotations

import json
import subprocess

import pytest


def _streams(path) -> list[dict]:
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(raw)["streams"]


def _frame_types(path) -> str:
    """Per-frame I/P classification from ffprobe — an external opinion on
    which frames are keyframes, against depackr's own bitstream reading."""
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=pict_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout
    return "".join(line.strip() for line in raw.splitlines() if line.strip())


def _decodes_cleanly(path) -> str:
    """Decoder stderr. A mis-sized descriptor does not raise — it degrades the
    picture — so the log is the only place a one-byte error surfaces."""
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
        capture_output=True, text=True, check=False).stderr


# ── the depacketizer against a foreign packetizer ────────────────────────────

@pytest.mark.integration
def test_vp9_clip_writes_a_decodable_file(mediamtx, publish, tmp_path):
    """RTSP publish, SDP resolution, depacketize, mux — the whole path."""
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp9", path="vp9clip")
    out = tmp_path / "vp9.mkv"

    result = clip_rtsp_stream(url, str(out), seconds=3.0)

    assert result.success, result.error
    assert result.codec == "vp9", (
        f"codec resolved as {result.codec!r} — SDP_TO_PYAV did not route the "
        f"rtpmap name to the depacketizer"
    )
    assert result.frames > 0

    streams = _streams(out)
    assert [s["codec_type"] for s in streams] == ["video"]
    assert streams[0]["codec_name"] == "vp9"
    assert (streams[0]["width"], streams[0]["height"]) == (320, 240)


@pytest.mark.integration
def test_the_written_vp9_decodes_without_a_single_complaint(mediamtx, publish,
                                                            tmp_path):
    """Non-vacuity for the descriptor arithmetic: `success=True` and a
    readable file are both compatible with a frame that starts a byte late."""
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp9", path="vp9clean")
    out = tmp_path / "clean.mkv"

    result = clip_rtsp_stream(url, str(out), seconds=3.0)
    assert result.success, result.error

    errors = _decodes_cleanly(out)
    assert not errors.strip(), f"the decoder complained:\n{errors[-1500:]}"


@pytest.mark.integration
def test_the_clip_starts_on_a_keyframe_an_external_tool_agrees_is_one(
        mediamtx, publish, tmp_path):
    """VP9's keyframe flag comes from `frame_type` in the uncompressed header,
    not from the descriptor's `P` bit. If the descriptor were mis-sized that
    byte would be arbitrary bitstream and the classification pseudo-random."""
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp9", path="vp9key")
    out = tmp_path / "key.mkv"

    result = clip_rtsp_stream(url, str(out), seconds=3.0)
    assert result.success, result.error

    types = _frame_types(out)
    assert types, "ffprobe classified no frames"
    assert types[0] == "I", (
        f"the clip opens on a {types[0]}-frame — depackr believed it was a "
        f"keyframe and ffprobe disagrees: {types[:40]}"
    )


# ── the container policy doing nothing, which is the VP9 case ────────────────

@pytest.mark.integration
def test_vp9_goes_straight_into_mp4_with_no_substitution(mediamtx, publish,
                                                         tmp_path):
    """The negative of the VP8 case, and the reason it is worth its own test.

    VP8 taught the policy to refuse; VP9 is the codec that must sail through
    it. A policy that refused both — the tempting "VPx needs Matroska"
    unification — would pass every VP8 test and break VP9 silently, since the
    user would simply get `.mkv` when they asked for `.mp4`.
    """
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp9", path="vp9mp4")
    out = tmp_path / "vp9.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=3.0)

    assert result.success, result.error
    assert result.path == str(out), "VP9 was substituted; it does not need to be"
    assert result.substituted_from is None
    assert out.exists()
    assert _streams(out)[0]["codec_name"] == "vp9"
    assert not _decodes_cleanly(out).strip()


@pytest.mark.integration
def test_auto_changes_nothing_for_a_codec_that_needs_no_help(mediamtx, publish,
                                                             tmp_path):
    """`--auto` is an escape hatch, not a preference. Passing it must not
    move a VP9 clip off the container the caller chose."""
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp9", path="vp9auto")
    out = tmp_path / "auto.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=3.0, auto=True)

    assert result.success, result.error
    assert result.path == str(out)
    assert result.substituted_from is None
