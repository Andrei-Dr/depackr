# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Cross-packet fragment reassembly — the one place ``lost_before`` is honored.

Every codec that reassembles a media unit spanning several RTP packets
(H.264 FU-A, H.265 FU, MJPEG fragment offsets) goes through
:class:`FragmentReassembler`. That is a hard rule, not a convenience:

A reorder buffer repairs out-of-order arrival. It does nothing about a packet
that is genuinely gone. Appending the fragment after a hole onto the fragment
before it produces a byte-for-byte plausible NAL assembled from two unrelated
pieces of the bitstream — which decodes to garbage or a green smear, with no
counter moving and no error raised. That silent-corruption path is the reason
this class exists and the reason hand-rolling the start/end/cap dance inside a
depacketizer is forbidden.

The rule is enforced by test, not convention: ``tests/test_reassembly.py`` runs
a hole-punch over every codec registered in ``PYAV_CODEC_NAMES``.
"""
from __future__ import annotations

from .stats import DepackStats

# Hard cap on reassembly buffer — prevents OOM on malformed or hostile streams.
# 8MB is ~4 uncompressed 1080p YUV frames, far above any single NAL unit a
# camera will legitimately emit.
MAX_FU_BYTES = 8 * 1024 * 1024

# Internal states.
_IDLE = 0       # nothing in flight
_ACTIVE = 1     # a unit is being assembled
_ABORTED = 2    # a unit was killed mid-flight; swallow the rest of it


class FragmentReassembler:
    """Assembles one media unit at a time from consecutive RTP payloads.

    Args:
        stats: Caller-owned counters. Every abandonment increments exactly one
            of ``fragments_dropped_on_loss`` / ``fu_cap_exceeded`` /
            ``fragments_truncated``, and every stray continuation increments
            ``orphaned_fragments``.
        max_bytes: Reassembly cap. Exceeding it abandons the unit.
    """

    __slots__ = ("_buf", "_max_bytes", "_state", "_stats")

    def __init__(self, stats: DepackStats, max_bytes: int = MAX_FU_BYTES):
        self._stats = stats
        self._max_bytes = max_bytes
        self._buf = bytearray()
        self._state = _IDLE

    @property
    def in_progress(self) -> bool:
        """True while a unit is being assembled and still viable.

        An aborted unit is *not* in progress — it is already dead, so a caller
        checking this at end of stream doesn't report it as still in flight.
        """
        return self._state == _ACTIVE

    def start(self, header: bytes) -> None:
        """Begin a new unit, seeded with its reconstructed header bytes.

        A unit already in flight never received its end fragment; it is
        discarded and counted as truncated.
        """
        if self._state == _ACTIVE:
            self._stats.fragments_truncated += 1
        self._buf = bytearray(header)
        self._state = _ACTIVE

    def append(self, data: bytes, lost_before: int = 0) -> None:
        """Add a continuation fragment.

        Abandons the unit when ``lost_before`` is nonzero — the bytes on either
        side of the hole belong to different places in the bitstream, so
        concatenating them fabricates a unit that was never sent.

        A continuation with no unit in flight is an orphan (we joined the
        stream mid-fragment). Continuations arriving after an abort belong to
        the unit we already killed, so they are swallowed silently rather than
        miscounted as orphans.
        """
        if self._state == _ABORTED:
            return
        if self._state != _ACTIVE:
            self._stats.orphaned_fragments += 1
            return
        if lost_before:
            self._abort("fragments_dropped_on_loss")
            return
        if len(self._buf) + len(data) > self._max_bytes:
            self._abort("fu_cap_exceeded")
            return
        self._buf.extend(data)

    def finish(self) -> bytes | None:
        """Complete the unit and return it, or ``None`` if there isn't one.

        Returns ``None`` for an abandoned unit — the caller must not emit
        partial reassembly. Resets to idle either way.
        """
        if self._state != _ACTIVE:
            self._state = _IDLE
            if self._buf:
                self._buf = bytearray()
            return None
        out = bytes(self._buf)
        self._buf = bytearray()
        self._state = _IDLE
        return out

    def reset(self) -> None:
        """Drop any unit in flight because a non-fragmented payload arrived.

        Counted as truncated: the fragmented unit that was in progress can
        never be completed now.

        The codecs call this once per non-fragmented payload, which on a
        stream of single-NAL packets is every packet — and the buffer is
        already empty almost every time, because the previous call left it
        that way. Rebinding unconditionally allocated a fresh ``bytearray``
        per packet to replace an empty one.
        """
        if self._state == _ACTIVE:
            self._stats.fragments_truncated += 1
        if self._buf:
            self._buf = bytearray()
        self._state = _IDLE

    def _abort(self, counter: str) -> None:
        setattr(self._stats, counter, getattr(self._stats, counter) + 1)
        self._buf = bytearray()
        self._state = _ABORTED
