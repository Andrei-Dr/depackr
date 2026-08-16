# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""AV1 end to end, on a real wire — a full row, after a phase spent refused.

`snap` and `clip` both work. AV1 shipped with `clip` refused on the belief
that `av1C` could not be attached without an encoder overwriting it; that was
wrong, and the correction is recorded in `docs/transports.md` §26c. What the
encoder-backed stream actually does is *synthesize* a correct `av1C` from the
dimensions declared on the codec context — which the mux path already sets
from `_dimensions()`.

**That is the correctness condition, and it is not the obvious one.** The
`av1C` is not parsed from the in-band sequence header, so AV1 clip is correct
exactly as far as `_dimensions()` is. Hand the muxer nothing and it writes an
`av1C` claiming 640x480 — libsvtav1's default — over a bitstream of whatever
size actually arrived, and the file still decodes cleanly with only the
container header lying. That is the phase-4 extradata defect reproducing on
AV1, and it is why one test here publishes at 426x178 and compares the
container against the bitstream rather than against a number it also chose.

**Coverage this file does and does not have** (§26f). ffmpeg's AV1 packetizer
is the broadest of the three added in Phase 5: it emits all four `Z`/`Y`
combinations, `W` of 1 and 2, and `N` on keyframes — so unlike the VP8 and VP9
rows, the fragmentation-continuation path really is exercised here. What it
does not reach is `W=0` (every element length-prefixed, including the last) and
`W=3`; both are hermetic-only, in `tests/test_av1.py`.

**The temporal delimiter is still not reliably covered here, and clip working
did not change that.** Deleting the synthesized delimiter failed one `.webm`
run and then passed two full runs — so it is a coincidence of stream content,
not a guard. Whether libav objects depends on what else it can resynchronize
on, which varies per encode. The hermetic suite catches it deterministically
(five failures, including the libsvtav1 round trip); this file does not, and a
green run here must not be read as though it did.
"""
from __future__ import annotations

import base64
import json
import subprocess

import pytest


def _probe(path) -> dict:
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,codec_name,width,height", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    return json.loads(raw)["streams"][0]


# ── depacketize + snap, which are unblocked ──────────────────────────────────

@pytest.mark.integration
def test_av1_snap_writes_a_real_picture(mediamtx, publish):
    """The whole readable path: RTSP publish, SDP resolution, depacketize,
    restore the stripped size fields and temporal delimiter, decode, encode a
    JPEG. None of it touches the muxer, which is why it works.

    It also exercises `DECODER_NAMES`: opening the decoder under the codec's
    own name yields a context that accepts packets and then raises, so without
    the mapping this path fails on every AV1 stream.
    """
    depackr = pytest.importorskip("depackr")

    url = publish("av1", path="av1snap")

    result = depackr.validate_rtsp_stream(url, do_capture=True,
                                          read_timeout=8.0)

    assert result.ok is True, result.error
    assert result.sdp["video"]["codec"]["name"] == "AV1"

    cap = result.capture
    assert cap is not None and cap.success is True, f"capture failed: {cap.error}"
    assert cap.rtp_bytes > 0, "no RTP arrived off the wire"
    assert cap.es_bytes > 0, "RTP arrived but depacketized to nothing"
    assert (cap.width, cap.height) == (320, 240)

    jpeg = base64.b64decode(cap.data)
    assert jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")
    assert len(jpeg) > 2000, "decoded to a suspiciously small image"


@pytest.mark.integration
def test_the_snapshot_is_a_picture_and_not_a_flat_rectangle(mediamtx, publish,
                                                            tmp_path):
    """Non-vacuity for the whole AV1 decode path.

    A pipeline that recovered a structurally valid but wrong bitstream can
    still produce a correctly-sized JPEG, so dimensions prove nothing. This
    looks for tonal variation, which a blank or single-color frame lacks —
    and testsrc2 is anything but flat.
    """
    depackr = pytest.importorskip("depackr")
    # Pillow rather than PyAV-to-ndarray: `frame.to_ndarray` needs numpy,
    # which is not a depackr dependency, and Pillow already is one via
    # `[capture]`.
    pil = pytest.importorskip("PIL.Image")

    url = publish("av1", path="av1real")

    result = depackr.validate_rtsp_stream(url, do_capture=True,
                                          read_timeout=8.0)
    assert result.ok is True, result.error
    assert result.capture and result.capture.success, result.capture

    out = tmp_path / "real.jpg"
    out.write_bytes(base64.b64decode(result.capture.data))

    with pil.open(str(out)) as image:
        grey = image.convert("L").tobytes()

    assert len(set(grey)) > 8, (
        "the decoded picture has almost no tonal variation — the depacketizer "
        "produced something that decodes without producing an image"
    )
    assert _probe(out)["codec_name"] == "mjpeg"


# ── clip, which works after all ──────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.parametrize("ext", [".mp4", ".mkv", ".webm"])
def test_av1_clip_writes_a_decodable_file(mediamtx, publish, tmp_path, ext):
    """AV1 clip shipped *refused* for one phase, on a premise that was wrong.

    The spike concluded `av1C` could not be attached without an encoder
    overwriting it. It can: the encoder-backed stream synthesizes a correct
    `av1C` from the dimensions the mux path already declares. Nothing needed
    building — the refusal was the only thing in the way.
    """
    depackr = pytest.importorskip("depackr")

    url = publish("av1", path=f"av1clip{ext.lstrip('.')}")
    out = tmp_path / f"clip{ext}"

    result = depackr.clip_rtsp_stream(url, str(out), seconds=3.0)

    assert result.success, result.error
    assert result.codec == "av1"
    assert result.substituted_from is None, "AV1 needs no container substitution"
    assert out.exists()

    written = _probe(out)
    assert written["codec_name"] == "av1"
    assert (written["width"], written["height"]) == (320, 240)

    decode = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out), "-f", "null", "-"],
        capture_output=True, text=True, check=False)
    assert not decode.stderr.strip(), decode.stderr[-1000:]


@pytest.mark.integration
def test_the_av1_clip_container_matches_its_bitstream_on_a_real_wire(
        mediamtx, publish, tmp_path):
    """The correctness condition AV1 clip rests on, end to end.

    `av1C` is synthesized from the *declared* dimensions, not parsed from the
    in-band sequence header, so the whole route depends on `_dimensions()`
    telling the truth. Published at 426x178 rather than the harness default:
    a wrong `av1C` claims 640x480 and the file still decodes cleanly, so only
    comparing the container against the bitstream catches it — and only at a
    size nothing else in the pipeline would guess.
    """
    depackr = pytest.importorskip("depackr")

    url = publish("av1", path="av1dims",
                  video_source="testsrc2=size=426x178:rate=15")
    out = tmp_path / "dims.mp4"

    result = depackr.clip_rtsp_stream(url, str(out), seconds=3.0)
    assert result.success, result.error

    container = _probe(out)
    frame = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "frame=width,height", "-read_intervals", "%+#1",
         "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True).stdout.strip()

    assert (container["width"], container["height"]) == (426, 178), container
    assert frame == "426,178", (
        f"container says {container['width']}x{container['height']}, the "
        f"bitstream says {frame} — the av1C was built from wrong dimensions"
    )


@pytest.mark.integration
def test_the_av1_clip_opens_on_a_keyframe(mediamtx, publish, tmp_path):
    """Same invariant every other codec's clip holds, and load-bearing here:
    the first temporal unit must carry the sequence header, which for AV1 is
    what makes it a keyframe at all."""
    depackr = pytest.importorskip("depackr")

    url = publish("av1", path="av1key")
    out = tmp_path / "key.mp4"

    result = depackr.clip_rtsp_stream(url, str(out), seconds=3.0)
    assert result.success, result.error

    types = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "frame=pict_type", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True).stdout.split()

    assert types and types[0] == "I", types[:8]
