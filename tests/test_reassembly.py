"""FragmentReassembler — the single place RtpPacket.lost_before is honored.

The invariant these pin: a fragmented unit is never assembled across a hole.
Splicing the bytes either side of a gap fabricates a plausible-looking media
unit from two unrelated pieces of bitstream, and nothing downstream can tell.
"""
from __future__ import annotations

from depackr.depacketize.reassembly import FragmentReassembler
from depackr.depacketize.stats import DepackStats


def _fresh(max_bytes: int = 8 * 1024 * 1024):
    stats = DepackStats()
    return FragmentReassembler(stats, max_bytes=max_bytes), stats


def test_assembles_a_clean_unit():
    r, stats = _fresh()
    r.start(b"\x65")
    r.append(b"\xaa" * 10)
    r.append(b"\xbb" * 10)
    assert r.finish() == b"\x65" + b"\xaa" * 10 + b"\xbb" * 10
    assert stats.fragments_dropped_on_loss == 0


def test_abandons_the_unit_when_a_packet_was_lost_mid_fragment():
    r, stats = _fresh()
    r.start(b"\x65")
    r.append(b"\xaa" * 10)
    r.append(b"\xbb" * 10, lost_before=1)   # the hole
    assert r.finish() is None
    assert stats.fragments_dropped_on_loss == 1


def test_does_not_emit_the_bytes_either_side_of_a_hole():
    """The specific corruption being prevented: pre-hole and post-hole bytes
    concatenated into one unit that was never sent."""
    r, _ = _fresh()
    r.start(b"\x65")
    r.append(b"\xaa" * 10)
    r.append(b"\xbb" * 10, lost_before=2)
    out = r.finish()
    assert out is None


def test_loss_on_the_start_fragment_does_not_abandon():
    """The hole is *before* this unit, so the unit itself is still intact."""
    r, stats = _fresh()
    r.start(b"\x65")
    r.append(b"\xaa" * 10, lost_before=0)
    assert r.finish() == b"\x65" + b"\xaa" * 10
    assert stats.fragments_dropped_on_loss == 0


def test_continuations_after_an_abort_are_swallowed_not_counted_as_orphans():
    """They belong to the unit we killed — counting them as orphans would
    inflate the mid-IDR signal capture_frame keys off."""
    r, stats = _fresh()
    r.start(b"\x65")
    r.append(b"\xaa" * 10, lost_before=1)
    r.append(b"\xbb" * 10)
    r.append(b"\xcc" * 10)
    assert r.finish() is None
    assert stats.fragments_dropped_on_loss == 1
    assert stats.orphaned_fragments == 0


def test_recovers_on_the_next_start_after_an_abort():
    r, stats = _fresh()
    r.start(b"\x65")
    r.append(b"\xaa" * 10, lost_before=1)
    r.finish()
    r.start(b"\x65")
    r.append(b"\xdd" * 10)
    assert r.finish() == b"\x65" + b"\xdd" * 10
    assert stats.fragments_dropped_on_loss == 1


def test_continuation_without_a_start_is_an_orphan():
    """We joined the stream mid-fragment. This is the signal capture_frame
    uses to grant a mid-IDR bonus retry window."""
    r, stats = _fresh()
    r.append(b"\xaa" * 10)
    r.append(b"\xbb" * 10)
    assert r.finish() is None
    assert stats.orphaned_fragments == 2


def test_exceeding_the_byte_cap_abandons_the_unit():
    r, stats = _fresh(max_bytes=64)
    r.start(b"\x65")
    r.append(b"\xaa" * 100)
    assert r.finish() is None
    assert stats.fu_cap_exceeded == 1
    assert stats.fragments_dropped_on_loss == 0


def test_restarting_over_an_unfinished_unit_counts_as_truncated():
    r, stats = _fresh()
    r.start(b"\x65")
    r.append(b"\xaa" * 10)
    r.start(b"\x65")            # end fragment never arrived
    r.append(b"\xbb" * 10)
    assert r.finish() == b"\x65" + b"\xbb" * 10
    assert stats.fragments_truncated == 1
    assert stats.fragments_dropped_on_loss == 0


def test_reset_discards_an_unfinished_unit():
    r, stats = _fresh()
    r.start(b"\x65")
    r.append(b"\xaa" * 10)
    r.reset()
    assert r.finish() is None
    assert stats.fragments_truncated == 1


def test_in_progress_tracks_only_a_viable_unit():
    r, _ = _fresh()
    assert r.in_progress is False
    r.start(b"\x65")
    assert r.in_progress is True
    r.append(b"\xaa", lost_before=1)
    assert r.in_progress is False, "an aborted unit is dead, not in flight"
    r.finish()
    assert r.in_progress is False


def test_finish_is_idempotent():
    r, _ = _fresh()
    r.start(b"\x65")
    r.append(b"\xaa" * 4)
    assert r.finish() == b"\x65" + b"\xaa" * 4
    assert r.finish() is None
