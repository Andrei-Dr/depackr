"""StreamValidation's split into a neutral core plus per-layer detail.

Two things are pinned here. First that the break is genuinely clean — no
compatibility property quietly forwarding ``result.describe_code`` to
``result.rtsp.describe_code``, because a shim like that means the flat shape
never actually goes away and the next transport inherits it anyway. Second that
the RTP counter names cannot be misread, which is a usability bug that would
otherwise ship green.
"""
from __future__ import annotations

import dataclasses

import pytest

from depackr.depacketize.stats import DepackStats
from depackr.transports._result import RtpDetail, RtspDetail, StreamValidation

_MOVED_TO_RTSP = ["describe_code", "describe_auth", "setup_code", "setup_auth",
                  "session_id"]


@pytest.mark.parametrize("name", _MOVED_TO_RTSP)
def test_rtsp_fields_are_not_reachable_on_the_core(name):
    """Clean break, asserted. These now live on `.rtsp`, and nothing forwards."""
    result = StreamValidation(url="rtsp://198.51.100.23/live", ok=False,
                              rtsp=RtspDetail())

    assert not hasattr(result, name), (
        f"{name} is still reachable on StreamValidation — a compat shim means "
        f"the flat shape never goes away"
    )
    assert hasattr(result.rtsp, name)


def test_core_carries_no_rtsp_default_port():
    """554 on a transport-neutral type was an RTSP assumption in disguise."""
    assert StreamValidation(url="x", ok=False).port == 0


def test_core_fields_are_transport_neutral():
    """The core carries only what every transport has.

    A new transport widens this by exactly one **detail slot** — the sanctioned
    way, and the reason this list is pinned rather than sampled. If a change
    adds anything here that is not a detail slot, the addition is in the wrong
    place: it belongs on the detail object, where it means something.
    """
    core = {f.name for f in dataclasses.fields(StreamValidation)}
    assert core == {
        "url", "ok", "transport", "host", "port", "server", "sdp", "sdp_bytes",
        "elapsed_ms", "error", "capture", "rtsp", "rtp", "whep",
    }


def test_detail_slots_are_absent_until_the_layer_runs():
    result = StreamValidation(url="x", ok=False)
    assert result.rtsp is None
    assert result.rtp is None


# ── the naming that closes the misread ───────────────────────────────────────

def test_missing_and_dropped_late_describe_one_event_not_two():
    """A packet that arrived too late to use leaves exactly one hole.

    It is counted once as a gap in the output (`packets_missing`) and once as a
    doomed arrival (`packets_dropped_late`). Summing them double-counts the
    damage; reading the late arrival as "it came back, so nothing was lost"
    under-counts it. Both readings are wrong, and the docstring says so.
    """
    stats = DepackStats()
    stats.packets_lost = 1
    stats.packets_late = 1

    detail = RtpDetail.from_stats(stats)

    assert detail.packets_missing == 1
    assert detail.packets_dropped_late == 1
    assert detail.clean is False

    doc = RtpDetail.__doc__
    assert "not additive" in doc
    assert "one** packet" in doc or "one packet" in doc


def test_recovered_packets_are_not_counted_as_missing():
    """Reordering repaired inside the window costs nothing — that is the whole
    point of having a window, and the counters must show it."""
    stats = DepackStats()
    stats.packets_reordered = 5

    detail = RtpDetail.from_stats(stats)

    assert detail.packets_recovered == 5
    assert detail.packets_missing == 0
    assert detail.clean is True, "a fully recovered stream is not damaged"


def test_from_stats_projects_every_public_counter():
    stats = DepackStats()
    stats.packets_lost = 1
    stats.packets_reordered = 2
    stats.packets_late = 3
    stats.packets_duplicated = 4
    stats.packets_wrong_ssrc = 5
    stats.source_resyncs = 6
    stats.fragments_dropped_on_loss = 7
    stats.fragments_truncated = 8
    stats.access_units = 9

    detail = RtpDetail.from_stats(stats)

    assert detail == RtpDetail(
        packets_missing=1, packets_recovered=2, packets_dropped_late=3,
        packets_duplicated=4, packets_from_other_sources=5, source_restarts=6,
        fragments_dropped=15,   # dropped_on_loss + truncated
        access_units=9,
    )


def test_access_units_counts_frames_not_nal_units():
    """Regression: access_units used to project from total_nalus, so three NAL
    units in one frame reported three access units. A caller sizing a buffer or
    computing a frame rate off that is wrong by the NALs-per-frame factor."""
    from synth import interleave

    from depackr.depacketize import DepackStats as _S
    from depackr.depacketize import interleaved_source, iter_access_units

    raw = interleave([b"\x67\x42\x00\x1f\x96\x54",   # SPS
                      b"\x68\xee\x31\xb2\x1b",        # PPS
                      b"\x65" + b"\x11" * 40],           # IDR
                     timestamp=900)
    stats = _S()
    units = list(iter_access_units(interleaved_source(raw, stats=stats),
                                   "h264", stats))

    assert len(units) == 1
    assert stats.total_nalus == 3, "NAL count should still be a NAL count"
    assert RtpDetail.from_stats(stats).access_units == 1


def test_clean_ignores_harmless_counters():
    """Duplicates and a foreign SSRC are noise, not damage — neither removes a
    byte from the output, so neither should make a stream look broken."""
    stats = DepackStats()
    stats.packets_duplicated = 10
    stats.packets_wrong_ssrc = 10

    assert RtpDetail.from_stats(stats).clean is True


def test_a_pristine_stream_is_clean():
    assert RtpDetail.from_stats(DepackStats()).clean is True
