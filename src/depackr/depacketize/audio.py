# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Per-codec RTP audio depacketizers.

Split out of ``codecs.py`` for size, not for layering — the dispatch table over
there stays the single registry, so a codec added here is covered by the loss
conformance suite on arrival exactly like a video one. Pure stdlib, same as
every other depacketizer.

**Audio's loss contract is a different shape, and the difference is structural
rather than a matter of strictness.** The video codecs fragment one frame across
several packets, so a hole mid-frame can be *spliced* into a unit that was never
sent — plausible bytes, garbage picture, no other symptom. Guarding against that
is what ``FragmentReassembler`` exists for.

G.711, G.726 and Opus never fragment: RFC 3551 and RFC 7587 put whole frames in
one packet and define no fragmentation header. There is no splice to prevent,
and the boundary is never ambiguous. What *can* go wrong instead is the timeline:
if a lost packet's duration is not left in the track, the audio plays back
shorter than it was and drifts further out of sync with the video after every
hole. So the rule here is the mirror image — take the timestamp off the packet,
never off a running sample count, and leave the gap where it fell.

The corollary catches people out, so it is stated: **a packet-aligned unit
beside a hole is `complete`.** Marking it damaged would look like the
conservative choice and would cost audio, because ``capture_clip`` drops
incomplete units — one lost packet would take its two intact neighbors with it.

AAC is the exception on both counts and lives further down: RFC 3640 does
fragment an oversized access unit across packets, so it routes through
``FragmentReassembler`` like the video codecs do.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

from .access import AccessUnit
from .packet import RtpPacket
from .reassembly import FragmentReassembler
from .stats import DepackStats


def access_units_packet_aligned(packets: Iterable[RtpPacket],
                                stats: DepackStats) -> Iterator[AccessUnit]:
    """Yield one access unit per RTP packet — G.711, G.726 and Opus.

    All three share this shape exactly, so they share the builder rather than
    getting three copies that can drift. What differs between them is how the
    *decoder* is configured (sample rate, code size, channel count), and that is
    read from SDP at the muxer, not here: the depacketizer's job is frames and
    timing, and the payload bytes pass through untouched.

    Args:
        packets: Ordered :class:`RtpPacket` stream from a source.
        stats: Caller-owned counters.

    Yields:
        One :class:`AccessUnit` per non-empty packet. ``keyframe`` is always
        ``True`` — none of these codecs predicts across frames, so any packet is
        a valid place to start decoding. ``complete`` is always ``True``; see the
        module docstring for why a hole does not damage its neighbors.
    """
    for pkt in packets:
        if not pkt.payload:
            # Legal RTP, no audio. Emitting a unit would hand the muxer a
            # zero-byte packet.
            continue
        stats.access_units += 1
        yield AccessUnit(timestamp=pkt.timestamp, data=pkt.payload,
                         keyframe=True, complete=True)


# ── AAC: two unrelated encapsulations behind one codec name ──────────────────
#
# `mpeg4-generic` (RFC 3640) and `MP4A-LATM` (RFC 6416) share no parsing code.
# The fmtp decides which, and getting it wrong produces bytes a decoder rejects
# rather than anything subtle — a rare mercy in this file.
#
# Both fragment an oversized access unit across packets, so both are held to the
# splice contract rather than the packet-aligned one.

#: AAC-LC produces 1024 samples per access unit. Used only to space access units
#: that share one RTP timestamp, which is the ordinary multi-AU-per-packet case.
_AAC_FRAME_SAMPLES = 1024


class _BitReader:
    """Just enough MSB-first bit reading for RFC 3640's AU headers."""

    __slots__ = ("_bit", "_data")

    def __init__(self, data: bytes):
        self._data = data
        self._bit = 0

    def read(self, width: int) -> int:
        value = 0
        for _ in range(width):
            byte = self._bit >> 3
            if byte >= len(self._data):
                raise ValueError("ran off the end of the AU header section")
            value = (value << 1) | ((self._data[byte] >> (7 - (self._bit & 7))) & 1)
            self._bit += 1
        return value


def access_units_mpeg4_generic(packets: Iterable[RtpPacket], stats: DepackStats,
                               size_length: int = 13, index_length: int = 3,
                               index_delta_length: int = 3
                               ) -> Iterator[AccessUnit]:
    """Yield AAC access units from RFC 3640 ``mpeg4-generic`` packets.

    The payload is an AU-header section — whose length is given **in bits**, a
    reliable place to go wrong — followed by the access units it describes. A
    packet usually carries several small AUs; a single AU larger than the MTU is
    instead spread over several packets, each repeating the *whole* AU's size in
    its header, with the marker bit on the last.

    Args:
        packets: Ordered :class:`RtpPacket` stream.
        stats: Caller-owned counters.
        size_length: fmtp ``sizeLength`` — bits of the AU-size field.
        index_length: fmtp ``indexLength`` — bits of the first AU-Index.
        index_delta_length: fmtp ``indexDeltaLength`` — bits of subsequent
            AU-Index-deltas.

    Interleaving is **refused, not guessed**. A non-zero AU-Index-delta means
    the sender reordered access units across packets, and emitting them in
    arrival order would produce audio that is subtly and permanently scrambled.
    Such packets are counted as unsupported and dropped.
    """
    fragment = FragmentReassembler(stats)
    pending_size = 0
    pending_ts = 0
    pending_have = 0

    for pkt in packets:
        payload = pkt.payload
        if len(payload) < 2:
            continue
        header_bits = (payload[0] << 8) | payload[1]
        header_bytes = (header_bits + 7) // 8
        data_start = 2 + header_bytes
        if header_bits == 0 or data_start > len(payload):
            continue

        per_header = size_length + index_length
        if per_header <= 0 or header_bits % per_header:
            # Header widths that do not divide the declared section are not the
            # widths this stream is using; the fmtp and the wire disagree.
            stats.unsupported_nal_types[0] += 1
            continue
        count = header_bits // per_header

        try:
            reader = _BitReader(payload[2:data_start])
            sizes = []
            for i in range(count):
                size = reader.read(size_length)
                index = reader.read(index_length if i == 0 else index_delta_length)
                if i and index:
                    raise ValueError("interleaved AU indices are not supported")
                sizes.append(size)
        except ValueError:
            stats.unsupported_nal_types[0] += 1
            continue

        body = payload[data_start:]

        # One header whose declared size exceeds what arrived: a fragment.
        if count == 1 and sizes[0] > len(body):
            if not fragment.in_progress:
                fragment.start(b"")
                pending_size, pending_ts, pending_have = sizes[0], pkt.timestamp, 0
                fragment.append(body)
            else:
                fragment.append(body, lost_before=pkt.lost_before)
            pending_have += len(body)
            if pkt.marker or pending_have >= pending_size:
                data = fragment.finish()
                if data:
                    stats.access_units += 1
                    yield AccessUnit(timestamp=pending_ts, data=bytes(data),
                                     keyframe=True, complete=True)
            continue

        # A fragment left dangling by a packet that starts a new AU.
        if fragment.in_progress:
            fragment.finish()
            stats.incomplete_fu = 1

        offset = 0
        for i, size in enumerate(sizes):
            if offset + size > len(body):
                break
            stats.access_units += 1
            yield AccessUnit(
                timestamp=pkt.timestamp + i * _AAC_FRAME_SAMPLES,
                data=body[offset:offset + size], keyframe=True, complete=True)
            offset += size


def access_units_latm(packets: Iterable[RtpPacket],
                      stats: DepackStats) -> Iterator[AccessUnit]:
    """Yield AAC access units from RFC 6416 ``MP4A-LATM`` packets.

    Far simpler than RFC 3640: the payload *is* an AudioMuxElement, with no
    header of its own, and an oversized one is split across packets with the
    marker bit on the last. There is nothing to parse — the decoder reads the
    LATM syntax — so the job is reassembly and boundaries.

    Configuration lives in the fmtp ``config=`` blob rather than on the wire,
    which is the same shape as H.264's ``sprop-parameter-sets`` and fails the
    same way: without it a decoder has nothing to initialize from.
    """
    fragment = FragmentReassembler(stats)
    started = False
    timestamp = 0

    for pkt in packets:
        if not pkt.payload:
            continue
        if not started:
            fragment.start(b"")
            timestamp = pkt.timestamp
            fragment.append(pkt.payload)
            started = True
        else:
            fragment.append(pkt.payload, lost_before=pkt.lost_before)

        if pkt.marker:
            data = fragment.finish()
            started = False
            if data:
                stats.access_units += 1
                yield AccessUnit(timestamp=timestamp, data=bytes(data),
                                 keyframe=True, complete=True)

    if started:
        data = fragment.finish()
        if data:
            stats.access_units += 1
            yield AccessUnit(timestamp=timestamp, data=bytes(data),
                             keyframe=True, complete=True)
