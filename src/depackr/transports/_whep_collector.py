# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""A collector that is fed rather than reading — the WHEP wire shape.

``InterleavedCollector`` and ``DatagramCollector`` pull from a socket inside a
window. WHEP packets arrive by callback from aiortc's event loop, on another
thread. That is the only difference, and it stops here: this class presents the
same ``collect`` / ``packets`` / ``diagnose`` surface, so
:func:`~depackr.codec._collect_units.collect_access_units` and everything above
it never learns a third wire shape exists (``docs/transports.md`` §16).

**Buffered by payload type, selected at read.** Not an abstraction for its own
sake — it is the seam audio arrives through. depackr is video-only today by
omission rather than principle, and the DTLS tap already carries audio RTP:
aiortc splits RTCP off separately, so *all* media on the connection reaches
:meth:`feed`. Audio is filtered downstream, at selection, not at ingest.
Discarding unselected payload types here would make adding an audio track a
rewrite of the ingest path instead of a second selection. Nothing in this
module knows or cares how many codecs exist.

**Threading (§11c).** :meth:`feed` runs on the event loop; every other method
runs on the caller's thread. A lock is held only to append, to snapshot, or to
read counters — never while parsing — so the loop is not waiting on
depacketization.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Iterator

from ..depacketize.bitstream import diagnose_datagrams
from ..depacketize.packet import RtpPacket
from ..depacketize.source import DEFAULT_REORDER_WINDOW, datagram_source
from ..depacketize.stats import DepackStats
from ._collect import (
    MAX_COLLECT_BYTES,
    MIN_BYTES_BEFORE_EARLY_STOP,
)

#: How often a waiting :meth:`collect` wakes to check for silence. Matches the
#: socket collectors' select timeout so early-stop reacts on the same scale.
_POLL = 0.05

#: An RTP header is 12 bytes; anything shorter has no payload type to read.
_MIN_RTP_LEN = 12


class WhepCollector:
    """Accumulates decrypted RTP pushed from the tap, keyed by payload type.

    Args:
        payload_type: The payload type to read, or **every** payload type the
            answer resolved to a codec depackr can depacketize. A set, because
            binding to one is wrong: a WebRTC answer lists the same codec at
            one payload type per H.264 profile and transmits on whichever
            matches its publisher, which need not be the first. Packets on
            other types are still collected either way.
        reorder_window: Packets the source may hold back to repair reordering.
        ssrc: Pin to one SSRC. Defaults to locking onto the first seen.
    """

    __slots__ = ("_buckets", "_candidates", "_lock", "_mark",
                 "_reorder_window", "_reports", "_round_base", "_ssrc",
                 "_ssrc_by_pt", "_total")

    def __init__(self, payload_type: int | Iterable[int],
                 reorder_window: int = DEFAULT_REORDER_WINDOW,
                 ssrc: int | None = None):
        self._candidates = ({payload_type} if isinstance(payload_type, int)
                            else set(payload_type))
        self._reorder_window = reorder_window
        self._ssrc = ssrc
        self._lock = threading.Lock()
        self._buckets: dict[int, list[bytes]] = {}
        # Which SSRC carries which payload type, learned from the RTP headers.
        # RTCP identifies a stream by SSRC and a caller selects a track by
        # payload type, so without this mapping a sender report cannot be
        # attributed to the track it describes.
        self._ssrc_by_pt: dict[int, int] = {}
        self._reports: dict[int, object] = {}   # ssrc -> newest SenderReport
        self._total = 0
        # Bytes arrive whether or not a window is open, so a round is
        # measured between window *ends* rather than reset on entry —
        # otherwise packets landing in the gap are silently uncounted, and
        # `_collect_units` reads a zero as 'the source went quiet'.
        self._mark = 0        # total when the previous collect() finished
        self._round_base = 0  # what this round is counted from

    # ── Fed from the event loop thread ───────────────────────────────────────

    def feed(self, datagram: bytes) -> None:
        """Accept one decrypted RTP datagram. Cheap by contract.

        This is the sink handed to :class:`~depackr.transports._whep_tap.WhepTap`
        and runs on aiortc's event loop, so it does the least possible work:
        read the payload type out of the second byte and append. Parsing,
        ordering and loss accounting all happen later, on the caller's thread.

        A runt is dropped rather than raising. Whatever SRTP decrypted is what
        arrives, and an exception here would surface on the event loop thread,
        where it takes down the session rather than the capture.
        """
        if len(datagram) < _MIN_RTP_LEN:
            return
        payload_type = datagram[1] & 0x7F
        ssrc = int.from_bytes(datagram[8:12], "big")
        with self._lock:
            if self._total >= MAX_COLLECT_BYTES:
                return
            self._buckets.setdefault(payload_type, []).append(datagram)
            self._ssrc_by_pt[payload_type] = ssrc
            self._total += len(datagram)

    # ── The collector protocol, on the caller's thread ───────────────────────

    @property
    def bytes_read(self) -> int:
        with self._lock:
            return self._total

    @property
    def bytes_last_round(self) -> int:
        with self._lock:
            return self._total - self._round_base

    def collect(self, window: float, *, allow_early_stop: bool) -> None:
        """Wait out a collection window while the tap fills the buffer.

        There is nothing to read — packets arrive on their own — so this is a
        bounded wait that ends early on silence under the same rule the socket
        collectors use: only once enough has arrived that a gap more likely
        means the burst ended than that the source is starting slowly.
        """
        with self._lock:
            self._round_base = self._mark

        end_at = time.monotonic() + window
        seen_at_last_poll = self.bytes_read

        while True:
            remaining = end_at - time.monotonic()
            if remaining <= 0:
                self._close_round()
                return
            time.sleep(min(_POLL, remaining))

            with self._lock:
                total, this_round = self._total, self._total - self._round_base
            arrived = total > seen_at_last_poll
            seen_at_last_poll = total

            if (not arrived
                    and allow_early_stop
                    and total >= MIN_BYTES_BEFORE_EARLY_STOP
                    and this_round > 0):
                self._close_round()
                return

    def _close_round(self) -> None:
        """Mark where the next round starts. Not a reset: the caller reads
        ``bytes_last_round`` *after* ``collect`` returns."""
        with self._lock:
            self._mark = self._total

    def packets(self, stats: DepackStats,
                select: int | None = None) -> Iterator[RtpPacket]:
        """Ordered packets for one payload type.

        Args:
            stats: Caller-owned counters.
            select: Which payload type to read. Defaults to the busiest video
                candidate. Named ``select`` to match the interleaved collector,
                where the same argument is a channel — one word for "which
                track", so ``capture_clip`` can ask for audio without knowing
                which wire it is on.
        """
        wanted = (self.active_payload_type() if select is None else select)
        if wanted is None:
            return iter(())
        with self._lock:
            # Copy under the lock: the event loop may be appending, and
            # `datagram_source` is a generator that would otherwise iterate a
            # list mutating beneath it.
            datagrams = list(self._buckets.get(wanted, ()))
        return datagram_source(datagrams, reorder_window=self._reorder_window,
                               ssrc=self._ssrc, stats=stats)

    def active_payload_type(self) -> int | None:
        """The candidate payload type actually carrying media, or ``None``.

        Resolved from traffic rather than from SDP order, because SDP order is
        what got this wrong: an answer offering H.264 at both 99 and 101 was
        read as "99", and the publisher transmitted on 101 — 4MB of RTP and
        zero access units, with the payload type faithfully reported as the
        one nothing arrived on.

        The busiest candidate wins, so a stray packet on an unused profile
        cannot outvote the real track. Non-candidates are never eligible: an
        audio track must not be selected just for being loud.
        """
        with self._lock:
            counts = {pt: len(datagrams)
                      for pt, datagrams in self._buckets.items()
                      if pt in self._candidates and datagrams}
        if not counts:
            return None
        return max(counts, key=lambda pt: (counts[pt], -pt))

    def payload_types(self) -> dict[int, int]:
        """Datagram count per payload type seen — every track, not just ours.

        The honest answer to "why did this capture produce nothing": a stream
        that delivered only audio, or only a codec the answer did not promise,
        looks identical to silence without this.
        """
        with self._lock:
            return {pt: len(datagrams)
                    for pt, datagrams in self._buckets.items()}

    def diagnose(self) -> dict:
        """Wire diagnostics for the selected track, in the shared shape."""
        active = self.active_payload_type()
        with self._lock:
            datagrams = list(self._buckets.get(active, ()) if active else ())
        report = diagnose_datagrams(datagrams)
        # Not part of the shared shape, and deliberately additive: when the
        # selected track is empty this is the field that says whether anything
        # arrived at all.
        report["payload_types"] = self.payload_types()
        return report

    # ── RTCP, also fed from the event loop thread ────────────────────────────

    def feed_rtcp(self, datagram: bytes) -> None:
        """Accept one decrypted RTCP datagram and keep any sender reports.

        Newest wins per SSRC. An older report is not more accurate and holding
        a history would only invite averaging two measurements of a clock that
        may legitimately have been adjusted between them.
        """
        from ..depacketize.rtcp import iter_sender_reports

        found = list(iter_sender_reports(datagram))
        if not found:
            return
        with self._lock:
            for report in found:
                self._reports[report.ssrc] = report

    def sender_reports(self, select: int | None = None) -> list:
        """Sender reports for one payload type\'s stream.

        Matched through the SSRC seen on that track\'s RTP, because RTCP names
        a stream by SSRC while every other selector here is a payload type. A
        report for a track that has sent no RTP cannot be attributed and is not
        returned — guessing would pair the wrong clock with the wrong media,
        which is worse than falling back to arrival-order anchoring.
        """
        wanted = self.active_payload_type() if select is None else select
        with self._lock:
            ssrc = self._ssrc_by_pt.get(wanted)
            report = self._reports.get(ssrc) if ssrc is not None else None
        return [report] if report is not None else []
