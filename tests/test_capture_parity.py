"""snap/clip parity: the same awkward stream must work through both.

The invariant `_collect_units.py` states is that `capture_frame` and
`capture_clip` differ *only* in their stop predicate. Merging the two
collection loops removed the duplicated code but not the duplicated
decision-making — they went on diverging through argument values, and a clip
ended up with half a snapshot's patience for finding a keyframe. Nothing caught
it, because no test ran the same difficult stream through both doors.

This does. Each fixture below is a shape that a naive reader gives up on, and
every one of them is asserted against both entry points. A future divergence —
a budget, a derived parameter, a branch keyed on which mode is running — fails
here.

The collector is scripted rather than socketed: what matters is the *pattern of
arrival over successive windows*, which a real loopback wire cannot produce on
demand.
"""
from __future__ import annotations

import fractions
import io
import struct

import pytest

pytest.importorskip("av")
pytest.importorskip("PIL")

import av

from depackr.codec.capture import capture_frame
from depackr.codec.clip import capture_clip
from depackr.depacketize import DepackStats, datagram_source
from depackr.depacketize.bitstream import diagnose_datagrams

CLOCK = 90000
FPS = 15


def _h264_frames(count: int, gop: int) -> list[bytes]:
    """Real encoded Annex-B access units, one per list entry."""
    buf = io.BytesIO()
    out = av.open(buf, "w", format="h264")
    stream = out.add_stream("libx264", rate=FPS)
    stream.width, stream.height = 160, 120
    stream.pix_fmt = "yuv420p"
    stream.time_base = fractions.Fraction(1, FPS)
    stream.codec_context.options = {"preset": "ultrafast", "g": str(gop),
                                    "bf": "0"}
    for i in range(count):
        frame = av.VideoFrame(160, 120, "yuv420p")
        for plane in frame.planes:
            plane.update(bytes([(i * 31) % 251]) * plane.buffer_size)
        frame.pts = i
        frame.time_base = fractions.Fraction(1, FPS)
        out.mux(stream.encode(frame))
    out.mux(stream.encode(None))
    out.close()

    ctx = av.CodecContext.create("h264", "r")
    packets = []
    data = buf.getvalue()
    for i in range(0, len(data), 65536):
        packets.extend(ctx.parse(data[i:i + 65536]))
    packets.extend(ctx.parse(b""))
    return [bytes(p) for p in packets]


def _packetize(annexb: bytes, seq: int, ts: int) -> list[bytes]:
    """One access unit into RTP datagrams — single NAL, or FU-A when large."""
    out = []
    for nal in annexb.split(b"\x00\x00\x00\x01"):
        if not nal:
            continue
        chunks = ([nal] if len(nal) <= 1100
                  else [nal[i:i + 1100] for i in range(0, len(nal), 1100)])
        for i, chunk in enumerate(chunks):
            if len(chunks) == 1:
                payload = chunk
            else:
                start, end = i == 0, i == len(chunks) - 1
                body = chunk[1:] if start else chunk
                payload = bytes([(nal[0] & 0xE0) | 28,
                                 (start << 7) | (end << 6) | (nal[0] & 0x1F)]) + body
            header = bytes([0x80, 0x60]) + struct.pack(
                ">HII", seq & 0xFFFF, ts & 0xFFFFFFFF, 0x1234)
            out.append(header + payload)
            seq += 1
    return out


#: A silent stretch inside a window — one poll interval with nothing on the
#: wire. The real collector ends the window here when it was told it may.
GAP = object()


class ScriptedCollector:
    """Delivers a pre-planned batch of datagrams per collect() call.

    Index N of the script is what arrives during the Nth window; an empty entry
    is silence. Once the script runs out the source is simply quiet, which is
    what a camera that has finished its burst looks like.

    A batch may contain :data:`GAP`, standing for a lull mid-window. This
    collector honors ``allow_early_stop`` there exactly as the real one does —
    everything scripted after the lull is simply never delivered, because the
    window ended. Ignoring the flag (as this fixture originally did) makes the
    parity suite structurally unable to see a wrong early-stop decision, which
    is the whole class of bug the flag can cause.

    The byte floor in ``_collect.py`` is deliberately *not* modeled. That is a
    collector-level backstop with its own tests; what is under examination here
    is whether the loop is entitled to pass ``True`` at all.
    """

    def __init__(self, script: list[list]):
        self._script = script
        self._round = 0
        self._seen: list[bytes] = []
        self.bytes_read = 0
        self.bytes_last_round = 0

    def collect(self, window: float, *, allow_early_stop: bool) -> None:
        batch = self._script[self._round] if self._round < len(self._script) else []
        self._round += 1
        self.bytes_last_round = 0
        for item in batch:
            if item is GAP:
                if allow_early_stop and self.bytes_last_round > 0:
                    break
                continue
            self._seen.append(item)
            self.bytes_last_round += len(item)
        self.bytes_read += self.bytes_last_round

    def packets(self, stats: DepackStats):
        return datagram_source(self._seen, reorder_window=0, stats=stats)

    def diagnose(self) -> dict:
        return diagnose_datagrams(self._seen)


def _script_from(frames: list[bytes], layout: list[list[int]]) -> list[list[bytes]]:
    """Assign frames to windows; `layout` lists frame indices per window."""
    script = []
    seq = 1
    for window in layout:
        batch = []
        for idx in window:
            if idx is GAP:
                batch.append(GAP)
                continue
            grams = _packetize(frames[idx], seq, idx * (CLOCK // FPS))
            # Exactly len(grams): a gap here would look like real packet loss
            # to the source, orphan the fragments and destroy the very keyframe
            # these fixtures exist to deliver.
            seq += len(grams)
            batch.extend(grams)
        script.append(batch)
    return script


# Stream shapes that defeat a naive reader. Each is a real failure mode: the
# first keyframe simply is not in the first window.
SHAPES = {
    # Silence, then everything. A bursty source with an inter-burst gap before
    # its opening keyframe — early-stop-on-silence abandons this mid-gap.
    "burst_after_silence": ([], [0, 1, 2, 3, 4, 5, 6, 7, 8]),
    # Two quiet windows first: a slow starter.
    "slow_start": ([], [], [0, 1, 2, 3, 4, 5, 6, 7, 8]),
    # Trickle that carries no complete unit, then the real burst.
    "trickle_then_burst": ([0], [], [1, 2, 3, 4, 5, 6, 7, 8]),
}


def _collector_for(layout):
    layout = [list(w) for w in layout]
    indices = [i for w in layout for i in w if i is not GAP]
    needed = max(indices, default=0) + 1
    frames = _h264_frames(needed, gop=needed)   # single keyframe, at index 0
    return ScriptedCollector(_script_from(frames, layout))


def _build(shape: str):
    return _collector_for(SHAPES[shape])


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_snap_captures_the_awkward_shape(shape):
    result = capture_frame(_build(shape), "h264", read_timeout=0.01)
    assert result.success is True, f"{shape}: snap failed with {result.error}"


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_clip_captures_the_same_awkward_shape(shape, tmp_path):
    """The parity assertion. Anything snap can snapshot, clip must clip —
    a shape only one of them handles means they have diverged again."""
    out = tmp_path / "clip.mp4"
    result = capture_clip(_build(shape), "h264", str(out), seconds=0.3,
                          read_timeout=0.01)
    assert result.success is True, f"{shape}: clip failed with {result.error}"
    assert out.exists()


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_both_paths_agree_on_the_same_stream(shape, tmp_path):
    """Run one shape through both doors in the same test, so a divergence is
    visible as a disagreement rather than two separate failures."""
    snap = capture_frame(_build(shape), "h264", read_timeout=0.01)
    clip = capture_clip(_build(shape), "h264", str(tmp_path / "c.mp4"),
                        seconds=0.3, read_timeout=0.01)

    assert snap.success == clip.success, (
        f"{shape}: snap={snap.success} ({snap.error}) but "
        f"clip={clip.success} ({clip.error}) — the paths have diverged"
    )


def test_clip_does_not_cut_a_window_short_while_still_owed_duration(tmp_path):
    """The early-stop rule must follow the stop condition, not a proxy for it.

    `allow_early_stop` used to be derived from `have_keyframe`: "we hold a
    usable keyframe, so more silence adds nothing". That is snap's stop
    condition restated, and it is simply false for clip — a keyframe is where
    clip *starts*, and it still owes the caller a span of media time.

    So clip reached the collector saying "you may stop at the next lull" while
    it was still short, and a bursty low-bitrate source with a gap after its
    keyframe lost every frame scripted after that gap. Nothing caught it,
    twice over: the byte floor in `_collect.py` happened to sit above where
    such a stream accumulates, and this fixture ignored the flag entirely.

    Layout: the keyframe and two frames arrive, then a window whose second
    half sits behind a lull. Frames 0-4 alone cover 0.267s, short of the 0.4s
    asked for; the frames behind the lull are what close the gap.

    The assertion is on delivered duration, because that is the contract, and
    because the failure was never an error — it was a shorter file returned
    with ``success=True``.
    """
    layout = [[0, 1, 2], [3, 4, GAP, 5, 6, 7, 8]]
    out = tmp_path / "clip.mp4"
    result = capture_clip(_collector_for(layout), "h264", str(out),
                          seconds=0.4, read_timeout=0.01)

    assert result.success is True, f"clip failed with {result.error}"
    assert result.duration_s >= 0.4, (
        f"asked for 0.4s, got {result.duration_s}s — the window ended at the "
        f"lull while clip was still short on duration"
    )


def test_the_gap_fixture_can_actually_drop_frames(tmp_path):
    """Non-vacuity for the test above.

    If `ScriptedCollector` quietly ignored `GAP`, the assertion would hold no
    matter what the loop decided. Drive the same layout with the flag forced
    on and confirm the tail really is lost.
    """
    collector = _collector_for([[0, 1, 2], [3, 4, GAP, 5, 6, 7, 8]])
    collector.collect(1.0, allow_early_stop=False)
    collector.collect(1.0, allow_early_stop=True)
    truncated = collector.bytes_read

    collector = _collector_for([[0, 1, 2], [3, 4, GAP, 5, 6, 7, 8]])
    collector.collect(1.0, allow_early_stop=False)
    collector.collect(1.0, allow_early_stop=False)

    assert truncated < collector.bytes_read, (
        "the fixture delivers the same bytes either way — it cannot "
        "demonstrate an early stop"
    )


def test_clip_is_never_less_patient_than_snap():
    """The specific divergence that shipped: clip derived its keyframe-hunting
    budget from the clip length, so a short clip got a shorter hunt than a
    snapshot of the same stream. Asserted on the budget itself, because a
    fixture can only prove the shapes it happens to cover."""
    budgets = {}

    def _spy(name):
        def collect(collector, codec_format, *, is_satisfied, read_timeout,
                    **kw):
            budgets[name] = read_timeout
            from depackr.codec._collect_units import Collected
            return Collected(reason="no_rtp_data")
        return collect

    import depackr.codec.capture as capmod
    import depackr.codec.clip as clipmod

    cap_orig, clip_orig = capmod.collect_access_units, clipmod.collect_access_units
    capmod.collect_access_units = _spy("snap")
    clipmod.collect_access_units = _spy("clip")
    try:
        capture_frame(ScriptedCollector([]), "h264", read_timeout=4.0)
        # A real extension, not `/dev/null`: the container policy (§26b)
        # refuses an extension-less path before collection starts, so the sink
        # has to name a container this codec can go into or the spy below
        # never runs and the assertion fails on a KeyError instead.
        capture_clip(ScriptedCollector([]), "h264", "/dev/null.mp4",
                     seconds=0.5, read_timeout=4.0)
    finally:
        capmod.collect_access_units = cap_orig
        clipmod.collect_access_units = clip_orig

    assert budgets["clip"] >= budgets["snap"], (
        f"clip hunts keyframes with {budgets['clip']}s against snap's "
        f"{budgets['snap']}s — a clip must be at least as patient as a snapshot"
    )
