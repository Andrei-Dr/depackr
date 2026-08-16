# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Packet sources — the only way to obtain :class:`RtpPacket` streams.

A source owns **ordering, de-duplication, SSRC demux and loss accounting**, and
does all of it before a depacketizer ever sees a packet. That placement is
deliberate: a depacketizer must not be able to tell a reordering datagram source
from a trivially in-order TCP one, so the sequence logic can't be half-
implemented per transport.

Both public sources funnel through one private :func:`_ordered` implementation.
:func:`interleaved_source` runs it with ``window=0`` — a pass-through, but the
*same* code path, so the RTSP/TCP transport exercises the identical sequence
tracking that UDP depends on and the logic can't rot in a branch nobody runs.

Ordering alone is not enough. A reorder window fixes out-of-order arrival; it
does nothing about genuine loss. So loss is reported per-packet via
``RtpPacket.lost_before``, and
:class:`~depackr.depacketize.reassembly.FragmentReassembler` is the single place
that honors it. Splicing a fragmented NAL across a real hole emits a silently
corrupt access unit.
"""
from __future__ import annotations

import dataclasses
import heapq
import struct
from collections.abc import Iterable, Iterator

from .packet import RtpPacket, parse_rtp_packet
from .stats import DepackStats

# RTSP interleaved framing (RFC 2326 §10.12): '$' + channel + 16-bit length.
INTERLEAVE_MAGIC = 0x24
_INTERLEAVE_HEADER_LEN = 4

# A $-frame shorter than a full RTP header plus one payload byte is not RTP.
_MIN_FRAME_LEN = 13

_UNPACK_U16 = struct.Struct(">H").unpack_from

_SEQ_MOD = 1 << 16

DEFAULT_REORDER_WINDOW = 32

# RFC 3550 §A.1 plausibility bounds. Reordering needs a total order, and 16-bit
# sequence numbers don't provide one — a forward jump of 40000 and a backward
# jump of 25536 are the same arithmetic. These bounds pick an interpretation:
#
#   MAX_DROPOUT   forward distance still believable as a gap in one stream.
#   MAX_MISORDER  backward distance still believable as reordering.
#
# Anything outside both is treated as the sender having restarted its sequence
# numbering (a camera reboot mid-session does exactly this) rather than trusted
# as arithmetic. Without these bounds a large jump gets lifted to a *lower*
# extended sequence and the reorder heap faithfully emits it before packets that
# arrived earlier — the source silently violating the one thing it exists to
# guarantee, while reporting tens of thousands of fictional lost packets.
MAX_DROPOUT = 3000
MAX_MISORDER = 100

# A restart is only believed after a second, *consecutive* out-of-range packet
# confirms it (RFC 3550's MIN_SEQUENTIAL = 2). That rule lives entirely in the
# ``bad_seq`` handling in _ordered(): the first wild packet arms it, an accepted
# packet in between disarms it, and only the confirming packet resyncs. The
# unconfirmed packet is dropped and counted as out-of-range.
#
# There is no constant for the 2 — it is the shape of the code, not a tunable,
# and a named constant nothing reads is free to drift away from the behavior
# it claims to describe.


def iter_interleaved_frames(raw: bytes, channel: int = 0) -> Iterator[bytes]:
    """Yield bare RTP packets from an RTSP interleaved-TCP byte stream.

    Framing is ``'$' + channel(1) + length(2, big-endian) + RTP packet``.

    Resyncs byte-by-byte on anything that doesn't hold up as a frame. A 0x24
    byte landing inside a real payload (an FU-A continuation, an RTP timestamp)
    looks like a plausible frame header with an essentially random length;
    advancing a single byte keeps later real frames recoverable. Treating it as
    fatal instead drops every subsequent frame, which is what happens when a
    buffer starts mid-payload because a response reader over-consumed the tail
    of a PLAY response.
    """
    pos = 0
    end = len(raw)
    while pos < end - _INTERLEAVE_HEADER_LEN:
        if raw[pos] != INTERLEAVE_MAGIC:
            pos += 1
            continue
        length = _UNPACK_U16(raw, pos + 2)[0]
        frame_start = pos + _INTERLEAVE_HEADER_LEN
        frame_end = frame_start + length
        # Bogus length, too short to be RTP, or a body that fails the RFC 3550
        # §5.1 V=2 check: not a frame boundary. Advance one byte and rescan.
        if (frame_end > end
                or length < _MIN_FRAME_LEN
                or (raw[frame_start] >> 6) != 2):
            pos += 1
            continue
        if raw[pos + 1] == channel:
            yield raw[frame_start:frame_end]
        pos = frame_end


def _ordered(datagrams: Iterable[bytes], window: int,
             ssrc: int | None, stats: DepackStats) -> Iterator[RtpPacket]:
    """Parse, demux, order and loss-account a stream of bare RTP packets.

    The single ordering implementation shared by every transport.

    Args:
        datagrams: Bare RTP packets, in arrival order.
        window: How many packets may be held back to repair reordering.
            ``0`` emits in arrival order (correct for a reliable, in-order
            transport) while still tracking sequence and loss identically.
        ssrc: Pin to this SSRC. ``None`` locks onto the first one seen.
        stats: Counters to populate. Caller-owned.

    Yields:
        Packets in sequence order, with ``lost_before`` set on any packet
        preceded by a gap.
    """
    buffered: list[int] = []                        # heap of extended seqs
    pending: dict[int, tuple[RtpPacket, bool]] = {}  # ext seq -> (packet, was_reordered)
    locked_ssrc = ssrc

    cycles = 0                      # epoch base for max_seq, in units of 2**16
    max_seq: int | None = None      # highest 16-bit seq accepted so far
    bad_seq: int | None = None      # the seq that would confirm a restart
    expected: int | None = None     # next extended seq we expect to emit
    last_emitted: int | None = None
    highest_ext: int | None = None

    def _emit(ext_seq: int) -> RtpPacket | None:
        nonlocal expected, last_emitted
        packet, was_reordered = pending.pop(ext_seq)
        if expected is not None and ext_seq < expected:
            # The window advanced past this slot while the packet sat in the
            # buffer. Emitting now would hand the reassembler a fragment from
            # the wrong place in the bitstream.
            stats.packets_late += 1
            return None
        lost = 0 if expected is None else ext_seq - expected
        expected = ext_seq + 1
        last_emitted = ext_seq
        if was_reordered:
            # Counted here, not at arrival: a packet that arrives out of order
            # and still misses its slot is late, not recovered.
            stats.packets_reordered += 1
        if lost <= 0:
            return packet
        stats.packets_lost += lost
        return dataclasses.replace(packet, lost_before=lost)

    def _flush() -> Iterator[RtpPacket]:
        while buffered:
            out = _emit(heapq.heappop(buffered))
            if out is not None:
                yield out

    for datagram in datagrams:
        packet = parse_rtp_packet(datagram)
        if packet is None:
            continue

        if locked_ssrc is None:
            locked_ssrc = packet.ssrc
        elif packet.ssrc != locked_ssrc:
            stats.packets_wrong_ssrc += 1
            continue

        seq = packet.seq

        if max_seq is None:
            max_seq = seq
            ext_seq = seq
        else:
            udelta = (seq - max_seq) & 0xFFFF
            if udelta < MAX_DROPOUT:
                # Normal forward progression. A 16-bit value that went *down*
                # while moving forward is the sequence space wrapping.
                if seq < max_seq:
                    cycles += _SEQ_MOD
                max_seq = seq
                ext_seq = cycles + seq
            elif udelta <= _SEQ_MOD - MAX_MISORDER:
                # Too far forward to be a gap, too far back to be reordering.
                # Treat as a restart, but only once a second sequential packet
                # confirms it — a single wild sequence number is more likely
                # corruption than a reboot.
                if seq == bad_seq:
                    yield from _flush()
                    stats.source_resyncs += 1
                    cycles = 0
                    max_seq = seq
                    bad_seq = None
                    expected = None
                    last_emitted = None
                    highest_ext = None
                    ext_seq = seq
                else:
                    bad_seq = (seq + 1) & 0xFFFF
                    stats.packets_out_of_range += 1
                    continue
            else:
                # Within MAX_MISORDER behind max_seq: genuine reordering or a
                # duplicate. A seq *above* max_seq here belongs to the epoch
                # before the most recent wrap.
                ext_seq = cycles + seq
                if seq > max_seq:
                    ext_seq -= _SEQ_MOD

        # Reaching here means the packet was accepted, which is evidence the
        # stream did *not* restart — so the pending restart confirmation is
        # stale and must not carry over. The only path that keeps ``bad_seq``
        # alive is the ``continue`` above, i.e. consecutive out-of-range
        # packets, which is precisely what the two-packet rule is about.
        # Without this a wild sequence number arms a landmine indefinitely:
        # one unrelated out-of-range packet landing on the remembered value
        # hours later resyncs on a single observation and emits the corrupt
        # packet downstream.
        bad_seq = None

        if ext_seq in pending or ext_seq == last_emitted:
            # Still buffered, or an exact repeat of what we just emitted. The
            # second case is the only duplicate a window of 0 can recognize,
            # and it's the common one on a transport that shouldn't repeat at
            # all — worth naming precisely rather than lumping in with "late".
            stats.packets_duplicated += 1
            continue
        if expected is not None and ext_seq < expected - window:
            # Older than anything the window can still repair.
            stats.packets_late += 1
            continue

        was_reordered = highest_ext is not None and ext_seq < highest_ext
        if highest_ext is None or ext_seq > highest_ext:
            highest_ext = ext_seq

        pending[ext_seq] = (packet, was_reordered)
        heapq.heappush(buffered, ext_seq)

        while len(buffered) > window:
            out = _emit(heapq.heappop(buffered))
            if out is not None:
                yield out

    # Nothing may be stranded in the buffer at end of stream.
    yield from _flush()


def interleaved_source(raw: bytes, channel: int = 0, *,
                       stats: DepackStats | None = None) -> Iterator[RtpPacket]:
    """Packets from an RTSP interleaved-TCP byte stream.

    TCP delivers in order and without loss, so the reorder window is zero — but
    the packets still run through the shared ordering path. That matters for
    two reasons: a server can drop RTP before it ever sends (queue overflow), so
    ``lost_before`` is genuinely reachable here; and it keeps the sequence logic
    on a code path both transports execute.

    Args:
        raw: Interleaved ``$``-framed bytes, typically post-PLAY.
        channel: Interleaved channel to select (video is conventionally 0).
        stats: Optional caller-owned counters.
    """
    return _ordered(iter_interleaved_frames(raw, channel), window=0,
                    ssrc=None, stats=stats if stats is not None else DepackStats())


def datagram_source(datagrams: Iterable[bytes], *,
                    reorder_window: int = DEFAULT_REORDER_WINDOW,
                    ssrc: int | None = None,
                    stats: DepackStats | None = None) -> Iterator[RtpPacket]:
    """Packets from discrete datagrams — UDP, or decrypted SRTP from WebRTC.

    Args:
        datagrams: Bare RTP packets in arrival order. Unparseable buffers are
            skipped (an RTCP packet on a muxed port, a truncated read).
        reorder_window: How many packets may be held back to repair reordering.
            Larger tolerates more jitter at the cost of latency; packets older
            than the window are dropped and counted as ``packets_late``.
        ssrc: Pin to a specific SSRC. Defaults to locking onto the first seen.
        stats: Optional caller-owned counters.
    """
    return _ordered(datagrams, window=max(0, reorder_window),
                    ssrc=ssrc, stats=stats if stats is not None else DepackStats())
