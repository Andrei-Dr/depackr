# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Depacketization anomaly counters + the per-call stats handoff.

``DepackStats`` tracks unsupported NAL types and reassembly anomalies during a
``depacketize()`` call. The counters are surfaced afterwards for diagnostics.

Thread-safety: the "last stats" slot is backed by a :class:`contextvars.ContextVar`
rather than a bare module global, so concurrent ``depacketize()`` calls in
different threads / async tasks don't clobber each other's counters. The real
path is :func:`depackr.depacketize.codecs._depacketize_with_stats`, which returns
``(bytes, DepackStats)`` explicitly; :func:`get_last_stats` remains as a
convenience for the common single-call case.
"""
from __future__ import annotations

import contextvars
from collections import Counter


class DepackStats:
    """Tracks unsupported NAL types and depacketization anomalies.

    Populated during depacketize(), surfaced via get_last_stats() (or the
    explicit stats return) so callers can track vendor-specific codec quirks.
    """

    __slots__ = (
        'access_units',
        'corrupt_emulation_bytes',
        'embedded_start_codes',
        'fragments_dropped_on_loss',
        'fragments_truncated',
        'fu_cap_exceeded',
        'incomplete_fu',
        'orphaned_fragments',
        'packets_duplicated',
        'packets_late',
        'packets_lost',
        'packets_out_of_range',
        'packets_reordered',
        'packets_wrong_ssrc',
        'source_resyncs',
        'total_nalus',
        'unsupported_nal_types',
    )

    def __init__(self):
        self.unsupported_nal_types: Counter = Counter()
        self.orphaned_fragments: int = 0
        self.fu_cap_exceeded: int = 0
        self.embedded_start_codes: int = 0
        self.total_nalus: int = 0
        # Access units (decodable frames) emitted. Distinct from
        # total_nalus, which counts NAL units and so has no meaning for
        # MPEG-4 or MJPEG. One counter with two meanings per codec is how
        # RtpDetail.access_units ended up reporting 3 for a single frame.
        self.access_units: int = 0
        # In-progress FU-A/FU at depacketize() return — start fragment seen,
        # end fragment never arrived in the read window. Distinct from
        # orphaned_fragments (middle/end without start). Signals "slow IDR
        # in flight, give it more time" so capture_frame() can trigger the
        # mid-IDR bonus retry.
        self.incomplete_fu: int = 0
        # Count of unescaped 0x00 0x00 0x02 byte sequences in emitted NALs.
        # Per ITU-T H.264 §7.4.1.1 / H.265 §7.4.2.1, the encoder must
        # insert an emulation_prevention_three_byte (0x03) to escape any
        # 0x00 0x00 0x00-3 sequence inside the RBSP. An unescaped 0x00 0x00
        # 0x02 in our emitted NAL means upstream corruption (vendor
        # encoder bug, lossy network strip, depack misalignment). Diagnostic
        # only — PyAV unescapes during decode, so this counter surfaces
        # upstream-corrupt cases cleanly without blocking decode.
        self.corrupt_emulation_bytes: int = 0

        # ── Source-level packet accounting (see depacketize/source.py) ──
        # Packets missing from the sequence entirely. Over UDP this is real
        # network loss; over RTSP/TCP it means the server dropped RTP before
        # it ever hit the wire (server-side queue overflow), which does happen.
        self.packets_lost: int = 0
        # Packets that arrived out of sequence and the reorder buffer put back
        # in place. Recovered, not lost — a nonzero value here with zero
        # packets_late means the window is doing its job.
        self.packets_reordered: int = 0
        # Packets that arrived after the reorder window had already advanced
        # past them. Dropped, because emitting them out of order would corrupt
        # reassembly. A rising count means reorder_window is too small.
        self.packets_late: int = 0
        # Exact sequence-number repeats.
        self.packets_duplicated: int = 0
        # Packets from an SSRC other than the locked/pinned one — a second
        # source sharing the port. Dropped; interleaving them would splice two
        # unrelated bitstreams.
        self.packets_wrong_ssrc: int = 0
        # Packets whose sequence number is too far forward to be a gap and too
        # far back to be reordering (RFC 3550 §A.1 MAX_DROPOUT / MAX_MISORDER).
        # Dropped rather than trusted — believing the arithmetic would emit
        # them ahead of packets that arrived earlier.
        self.packets_out_of_range: int = 0
        # Times the sender's sequence numbering restarted and the source
        # re-based onto it (confirmed by a second sequential packet). A camera
        # rebooting mid-session does this. Note the cost of the ambiguity: a
        # genuine gap larger than MAX_DROPOUT is indistinguishable from a
        # restart and is reported here rather than as packets_lost.
        self.source_resyncs: int = 0
        # Fragments abandoned because a packet was lost mid-reassembly.
        # Counted by FragmentReassembler, the one place that honors
        # RtpPacket.lost_before. Every increment here is a corrupt NAL that
        # did NOT get emitted.
        self.fragments_dropped_on_loss: int = 0
        # Fragments abandoned because a new unit started (or a non-fragmented
        # payload arrived) while one was still in flight — the end fragment
        # never came, but no hole was signaled. Distinct from
        # fragments_dropped_on_loss: that one has a known cause on the wire,
        # this one points at the sender.
        self.fragments_truncated: int = 0

    def to_dict(self) -> dict:
        d: dict = {"nalus": self.total_nalus}
        if self.access_units:
            d["access_units"] = self.access_units
        if self.unsupported_nal_types:
            d["unsupported_nal_types"] = dict(self.unsupported_nal_types)
        if self.orphaned_fragments:
            d["orphaned_fragments"] = self.orphaned_fragments
        if self.fu_cap_exceeded:
            d["fu_cap_exceeded"] = self.fu_cap_exceeded
        if self.embedded_start_codes:
            d["embedded_start_codes"] = self.embedded_start_codes
        if self.incomplete_fu:
            d["incomplete_fu"] = self.incomplete_fu
        if self.corrupt_emulation_bytes:
            d["corrupt_emulation_bytes"] = self.corrupt_emulation_bytes
        if self.packets_lost:
            d["packets_lost"] = self.packets_lost
        if self.packets_reordered:
            d["packets_reordered"] = self.packets_reordered
        if self.packets_late:
            d["packets_late"] = self.packets_late
        if self.packets_duplicated:
            d["packets_duplicated"] = self.packets_duplicated
        if self.packets_wrong_ssrc:
            d["packets_wrong_ssrc"] = self.packets_wrong_ssrc
        if self.packets_out_of_range:
            d["packets_out_of_range"] = self.packets_out_of_range
        if self.source_resyncs:
            d["source_resyncs"] = self.source_resyncs
        if self.fragments_dropped_on_loss:
            d["fragments_dropped_on_loss"] = self.fragments_dropped_on_loss
        if self.fragments_truncated:
            d["fragments_truncated"] = self.fragments_truncated
        return d


# Per-context "last depacketize() stats" slot. ContextVar isolates threads and
# async tasks from each other, so get_last_stats() reflects the caller's own
# most-recent call rather than whatever another thread happened to run last.
# Default is None (not a shared mutable DepackStats) — a mutable default would
# be shared across every context, so get_last_stats() synthesizes a fresh empty
# instance when no call has run yet.
_last_stats: contextvars.ContextVar[DepackStats | None] = contextvars.ContextVar(
    "depackr_last_stats", default=None
)


def _set_last_stats(stats: DepackStats) -> None:
    """Record the stats from the most recent depacketize() call (per context)."""
    _last_stats.set(stats)


def get_last_stats() -> DepackStats:
    """Return stats from the most recent depacketize() call in this context.

    Returns a fresh empty DepackStats if no depacketize() has run in this
    context yet. For explicit, race-free access prefer the
    ``(bytes, DepackStats)`` return of the internal ``_depacketize_with_stats``
    path, but this remains convenient for the common single-call case.
    """
    stats = _last_stats.get()
    return stats if stats is not None else DepackStats()
