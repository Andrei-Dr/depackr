# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Packet collectors — the transport-shaped half of frame capture.

:func:`~depackr.codec.capture.capture_frame` owns the retry policy: the window
schedule, the strict-window switch, the bandwidth-floor bail, the mid-IDR bonus,
keyframe selection and decode. None of that is socket-shaped — every decision
keys off depacketizer statistics, which come out identical no matter how the
bytes arrived.

What *is* socket-shaped is exactly three things, and a collector owns all three:

1. **The read mechanism.** A stream socket concatenates; a datagram socket
   preserves message boundaries. Only the transport knows which it has.
2. **The framing.** Interleaved ``$``-frames versus bare datagrams — i.e. which
   source turns the bytes into :class:`RtpPacket`.
3. **The wire diagnostics.** ``diagnose_rtp`` scans for ``$``-framing, so
   pointing it at UDP yields an empty report on exactly the failure it was meant
   to explain. Each collector returns the dumper that matches its wire.

One bit of retry state flows the other way: ``allow_early_stop``. The read loop
gives up early on silence once it has enough bytes, and ``capture_frame``
disables that after depacketization reports a fragment still in flight. The
*decision* stays in ``codec/`` where the statistics live; the collector only
receives the resulting boolean.

Collectors live here rather than in ``codec/`` because they own sockets, and
sockets belong to the transport layer. ``transports/`` imports ``codec/`` and
hands it a collector; ``codec/`` never reaches back for a descriptor.
"""
from __future__ import annotations

import select
import socket
from collections.abc import Iterator

from ..depacketize.bitstream import diagnose_datagrams, diagnose_rtp
from ..depacketize.packet import RtpPacket
from ..depacketize.source import (
    DEFAULT_REORDER_WINDOW,
    datagram_source,
    interleaved_source,
    iter_interleaved_frames,
)
from ..depacketize.stats import DepackStats

# Per-select timeout. Short enough that `allow_early_stop` reacts promptly to
# silence, long enough not to spin.
_POLL = 0.5

# Stop reading early only once this much has arrived — below it, silence is
# more likely a slow start than the end of a burst.
#
# A collector-level backstop, and deliberately still here now that it is not
# the only one.
#
# History worth keeping, because the floor was very nearly deleted as stale
# tuning: `_collect_units` used to derive `allow_early_stop` from "a usable
# keyframe is in hand", which is snap's stop condition. Clip inherited it while
# still owing the caller duration, and this floor — sitting above where a
# low-bitrate stream accumulates — was the only thing preventing clip from
# ending its own windows early. That rule now derives from `is_satisfied`
# (backlog L8), so the caller no longer asks for something unsafe.
#
# The floor stays as the original slow-start guard it was written to be: a
# lull before enough has arrived is more likely a source warming up than a
# burst ending. It also keeps a caller that passes `allow_early_stop` too
# eagerly from truncating itself, which matters for a component a third wire
# shape is about to reuse. Both directions pinned in tests/test_collect.py.
MIN_BYTES_BEFORE_EARLY_STOP = 50_000

# Hard ceiling per capture, so a firehose can't grow the buffer without bound.
MAX_COLLECT_BYTES = 4_000_000


class _BaseCollector:
    """Shared accumulation bookkeeping. Subclasses supply read + framing."""

    __slots__ = ("_last_round", "_sock", "_total")

    def __init__(self, sock: socket.socket):
        self._sock = sock
        self._total = 0
        self._last_round = 0

    @property
    def bytes_read(self) -> int:
        """Total bytes accumulated across every attempt so far."""
        return self._total

    @property
    def bytes_last_round(self) -> int:
        """Bytes accumulated during the most recent :meth:`collect`.

        Zero means the sender went quiet, which is how ``capture_frame``
        distinguishes "mid-keyframe, keep waiting" from "stalled, give up".
        """
        return self._last_round

    def _read_window(self, window: float, allow_early_stop: bool, read):
        """Pump ``read()`` until the window expires or the source stops.

        ``read`` returns the bytes-like it obtained, or ``None`` to end the
        round (a stream socket at EOF).

        The socket is only read when select says it is readable. That sounds
        obvious and is worth stating, because getting it wrong here does not
        surface as a wrong answer — an unguarded ``recv`` on an idle socket
        blocks forever, and the whole capture hangs with no error and no
        timeout. A socket timeout is set as well, so even a spurious readability
        signal (or a datagram consumed by another reader) can only cost one
        poll interval rather than the process.
        """
        from time import monotonic
        end_at = monotonic() + window
        self._last_round = 0
        self._sock.settimeout(_POLL)

        while True:
            remaining = end_at - monotonic()
            if remaining <= 0:
                return
            ready, _, _ = select.select([self._sock], [], [], min(_POLL, remaining))
            if not ready:
                # Silence. Give up early only once enough has arrived that a
                # gap most likely means the burst ended rather than a slow start.
                if (allow_early_stop
                        and self._total >= MIN_BYTES_BEFORE_EARLY_STOP
                        and self._last_round > 0):
                    return
                continue
            try:
                data = read()
            except TimeoutError:
                continue
            if data is None:
                return
            if data:
                self._total += len(data)
                self._last_round += len(data)
            if self._total >= MAX_COLLECT_BYTES:
                return


class InterleavedCollector(_BaseCollector):
    """RTSP interleaved RTP over a TCP stream socket.

    Args:
        sock: Connected TCP socket, post-PLAY.
        prebuf: Bytes already pulled from the kernel that lie *before* the
            socket cursor — the tail of the PLAY response, which the server
            frequently coalesces with the first ``$``-frames in one segment.
            Seeded as the first chunk so depacketization sees a contiguous
            stream from the very first frame. Dropping these means starting
            mid-FU-A, where the reassembler never sees a start bit and orphans
            every fragment of the opening keyframe.
        channel: Interleave channel to select (video is conventionally 0).
    """

    __slots__ = ("_channel", "_chunks")

    def __init__(self, sock: socket.socket, prebuf: bytes = b"", channel: int = 0):
        super().__init__(sock)
        self._chunks: list[bytes] = [prebuf] if prebuf else []
        self._total = len(prebuf)
        self._channel = channel

    def collect(self, window: float, *, allow_early_stop: bool) -> None:
        def _read():
            chunk = self._sock.recv(32768)
            if not chunk:
                return None            # peer closed — the stream is over
            self._chunks.append(chunk)
            return chunk

        self._read_window(window, allow_early_stop, _read)

    def packets(self, stats: DepackStats,
                select: int | None = None) -> Iterator[RtpPacket]:
        """Ordered packets for one interleaved channel.

        Args:
            stats: Caller-owned counters.
            select: Interleaved channel. Defaults to the one this collector was
                built for — conventionally 0 for video, with an audio track
                SETUP onto 2. The argument exists so a second track is a
                different *selection* over bytes already read, never a second
                read: both channels arrive multiplexed on one TCP socket, so
                there is only ever one buffer to select from.
        """
        channel = self._channel if select is None else select
        return interleaved_source(b"".join(self._chunks), channel, stats=stats)

    def sender_reports(self, select: int | None = None) -> list:
        """RTCP sender reports for a track, newest last.

        RTSP interleaves a track's RTCP on the channel *above* its RTP (RFC 2326
        §10.12), so video's reports are on 1 and an audio track SETUP onto 2 has
        its own on 3. Those bytes are already in the buffer — the collector
        keeps every channel and filters at read — so this costs a second scan
        and no extra wire traffic.
        """
        from ..depacketize.rtcp import iter_sender_reports

        channel = (self._channel if select is None else select) + 1
        raw = b"".join(self._chunks)
        return [report
                for frame in iter_interleaved_frames(raw, channel)
                for report in iter_sender_reports(frame)]

    def diagnose(self) -> dict:
        return diagnose_rtp(b"".join(self._chunks))


class DatagramCollector(_BaseCollector):
    """Bare RTP over a UDP socket — one datagram per read, boundaries preserved.

    Concatenating datagrams and scanning for framing would be wrong twice over:
    there is no ``$`` framing to find, and message boundaries are the only thing
    delimiting one packet from the next.

    Args:
        sock: Bound UDP socket.
        reorder_window: Packets the source may hold back to repair reordering.
        ssrc: Pin to one SSRC. Defaults to locking onto the first seen.
    """

    __slots__ = ("_datagrams", "_reorder_window", "_ssrc")

    def __init__(self, sock: socket.socket,
                 reorder_window: int = DEFAULT_REORDER_WINDOW,
                 ssrc: int | None = None):
        super().__init__(sock)
        self._datagrams: list[bytes] = []
        self._reorder_window = reorder_window
        self._ssrc = ssrc

    def collect(self, window: float, *, allow_early_stop: bool) -> None:
        def _read():
            # 65535 is the largest a UDP payload can be; reading less risks
            # silently truncating a jumbo datagram, corrupting a packet's tail
            # rather than failing loudly. An empty datagram is legal and simply
            # contributes nothing — unlike a stream socket, it does not mean EOF.
            datagram = self._sock.recv(65535)
            if datagram:
                self._datagrams.append(datagram)
            return datagram

        self._read_window(window, allow_early_stop, _read)

    def packets(self, stats: DepackStats,
                select: int | None = None) -> Iterator[RtpPacket]:
        """Ordered packets from the bound port.

        ``select`` is accepted for protocol parity and ignored: bare RTP is one
        stream per port with no signaling to describe a second, so there is
        nothing here to select between. Stated rather than left implicit — it is
        a property of the transport, not an omission.
        """
        return datagram_source(self._datagrams,
                               reorder_window=self._reorder_window,
                               ssrc=self._ssrc, stats=stats)

    def diagnose(self) -> dict:
        return diagnose_datagrams(self._datagrams)
