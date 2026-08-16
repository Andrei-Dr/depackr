# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""VP8 end to end, on a real wire — depacketizer, resolution, container policy.

The hermetic suite proves the RFC 7741 descriptor arithmetic against a
packetizer depackr also wrote, which is a round trip through one reading of the
spec. What it cannot prove is the part that has broken before: how a *foreign*
sender frames the descriptor, and whether the front doors — SDP resolution,
container selection — actually route VP8 anywhere.

So this drives the whole path against MediaMTX: publish VP8 over RTSP, read it
back, and judge the file with ffprobe rather than with depackr's own view of
what it wrote. VP8 is also the first codec with **no `.mp4` path at all**
(§26a), so this is where the §26b refusal and the `--auto` substitution get
their only real exercise.

**What this does not cover, measured rather than assumed.** ffmpeg's VP8
packetizer emits exactly one descriptor shape — `X=1`, `I` set, 15-bit
PictureID — on 153 of 153 packets sampled. So the `L` (TL0PICIDX), `T` (TID)
and `K` (KEYIDX) branches of `_descriptor_length` are *not* exercised here:
deleting the L-bit handling entirely leaves this whole file green. Those
branches are covered hermetically in `tests/test_vp8.py`, which drives every
flag combination directly. The value of this file is the *foreign packetizer*
on the shape it does send, plus the front doors and the container policy —
not descriptor breadth. A temporal-scalability sender would add the missing
shapes; ffmpeg is not one.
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
    """Per-frame I/P classification, straight from ffprobe.

    An **external** opinion on which frames are keyframes. depackr's own
    keyframe flag comes from reading bit 0 of the first bitstream byte
    (RFC 6386 §9.1, inverted), and a test that checked depackr against depackr
    would confirm nothing about that reading being right.
    """
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=pict_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True).stdout
    return "".join(line.strip() for line in raw.splitlines() if line.strip())


def _decodes_cleanly(path) -> str:
    """Decoder stderr. VP8 does not raise on a mis-sized descriptor — it
    decodes to a subtly wrong picture — so the log is where that shows up."""
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
        capture_output=True, text=True, check=False).stderr


# ── the depacketizer against a foreign packetizer ────────────────────────────

@pytest.mark.integration
def test_vp8_clip_writes_a_decodable_matroska(mediamtx, publish, tmp_path):
    """The whole path: RTSP publish, SDP resolution, depacketize, mux.

    `.mkv` is asked for explicitly here — the container policy is the *next*
    test's subject, and mixing the two would leave neither proven on its own.
    """
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp8", path="vp8clip")
    out = tmp_path / "vp8.mkv"

    result = clip_rtsp_stream(url, str(out), seconds=3.0)

    assert result.success, result.error
    assert result.codec == "vp8", (
        f"codec resolved as {result.codec!r} — SDP_TO_PYAV did not route the "
        f"rtpmap name to the depacketizer"
    )
    assert result.frames > 0

    streams = _streams(out)
    assert [s["codec_type"] for s in streams] == ["video"]
    assert streams[0]["codec_name"] == "vp8"
    assert (streams[0]["width"], streams[0]["height"]) == (320, 240)


@pytest.mark.integration
def test_the_written_vp8_decodes_without_a_single_complaint(mediamtx, publish,
                                                            tmp_path):
    """The non-vacuity check for the descriptor arithmetic.

    A one-byte error in the descriptor length hands the decoder a frame that
    starts inside the previous field. VP8 tolerates that far enough to keep
    producing pictures, so `success=True` and a readable file prove nothing —
    the decoder's own log is the only place it surfaces.
    """
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp8", path="vp8clean")
    out = tmp_path / "clean.mkv"

    result = clip_rtsp_stream(url, str(out), seconds=3.0)
    assert result.success, result.error

    errors = _decodes_cleanly(out)
    assert not errors.strip(), f"the decoder complained:\n{errors[-1500:]}"


@pytest.mark.integration
def test_the_clip_starts_on_a_keyframe_an_external_tool_agrees_is_one(
        mediamtx, publish, tmp_path):
    """Cross-checks depackr's inverted-P-bit reading against ffprobe.

    If the descriptor were mis-sized, `body[0]` would be an arbitrary
    bitstream byte and the keyframe flag would go pseudo-random — the clip
    would start on a P-frame, or never find a keyframe to start on. An
    independent classifier agreeing is what makes the reading credible.
    """
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp8", path="vp8key")
    out = tmp_path / "key.mkv"

    result = clip_rtsp_stream(url, str(out), seconds=3.0)
    assert result.success, result.error

    types = _frame_types(out)
    assert types, "ffprobe classified no frames"
    assert types[0] == "I", (
        f"the clip opens on a {types[0]}-frame — trim_to_first_keyframe "
        f"started somewhere depackr believed was a keyframe and ffprobe does "
        f"not: {types[:40]}"
    )
    assert "I" in types[1:] or types.count("I") >= 1


# ── the container policy, §26b, on a real capture ────────────────────────────

@pytest.mark.integration
def test_vp8_into_mp4_is_refused_before_anything_is_captured(mediamtx, publish,
                                                             tmp_path):
    """The refusal, and that it costs nothing.

    VP8 has no `.mp4` path, and both the codec and the extension are known
    before the capture window opens — so this must come back fast, with a
    message naming the way out, and no file left behind.
    """
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp8", path="vp8refuse")
    out = tmp_path / "refused.mp4"

    result = clip_rtsp_stream(url, str(out), seconds=3.0)

    assert result.success is False
    assert "mkv" in result.error and "--auto" in result.error
    assert not out.exists(), "a refused clip left a file behind"


@pytest.mark.integration
def test_auto_substitutes_matroska_and_writes_a_real_file(mediamtx, publish,
                                                          tmp_path):
    """`--auto` end to end: asked for `.mp4`, got a genuine `.mkv`.

    The substitution has to be lossless *and* honest — a real Matroska file at
    a `.mkv` path, the requested path untouched, and the change reported.
    """
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp8", path="vp8auto")
    requested = tmp_path / "auto.mp4"

    result = clip_rtsp_stream(url, str(requested), seconds=3.0, auto=True)

    assert result.success, result.error
    assert result.path.endswith(".mkv")
    assert result.substituted_from == str(requested)
    assert not requested.exists(), (
        "the requested .mp4 path was written after all — the substitution is "
        "supposed to move the file, not produce two"
    )

    written = tmp_path / "auto.mkv"
    assert written.exists()
    # An honest file, not Matroska bytes under an mp4 name or the reverse.
    assert _streams(written)[0]["codec_name"] == "vp8"
    assert not _decodes_cleanly(written).strip()


@pytest.mark.integration
def test_auto_leaves_an_already_valid_target_alone(mediamtx, publish, tmp_path):
    """`--auto` is an escape hatch, not a rewrite. A `.mkv` request stays."""
    clip_rtsp_stream = pytest.importorskip("depackr").clip_rtsp_stream

    url = publish("vp8", path="vp8noop")
    out = tmp_path / "noop.mkv"

    result = clip_rtsp_stream(url, str(out), seconds=3.0, auto=True)

    assert result.success, result.error
    assert result.path == str(out)
    assert result.substituted_from is None
