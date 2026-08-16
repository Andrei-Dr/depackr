"""Packet collectors — the transport-shaped half of capture.

The prebuf tests here are load-bearing and cannot be replaced by the real-wire
suite: MediaMTX does not coalesce its PLAY response with the first RTP frames
(measured: 0 leftover bytes), so the integration round-trip never reaches the
prebuf path at all. A regression in the seeding would sail past a green
real-wire run and only show up against a server that *does* coalesce — as a
mangled first keyframe, not an error.
"""
from __future__ import annotations

import socket
import time

from synth import interleave, make_rtp_datagram, make_rtp_pkt

from depackr.depacketize.stats import DepackStats
from depackr.transports._collect import (
    MIN_BYTES_BEFORE_EARLY_STOP,
    DatagramCollector,
    InterleavedCollector,
)

SPS = b"\x67\x42\x00\x1f\x96\x54"
PPS = b"\x68\xee\x31\xb2\x1b"


def _tcp_pair():
    return socket.socketpair()


# ── prebuf: the PLAY-response tail must seed the first read ──────────────────

def test_prebuf_bytes_are_counted_before_any_read():
    reader, writer = _tcp_pair()
    try:
        prebuf = interleave([SPS])
        collector = InterleavedCollector(reader, prebuf=prebuf)
        assert collector.bytes_read == len(prebuf), \
            "prebuf was dropped before the first collect()"
    finally:
        reader.close()
        writer.close()


def test_prebuf_packets_are_depacketized_without_reading_the_socket():
    """The whole point: bytes that arrived before the cursor still reach the
    depacketizer."""
    reader, writer = _tcp_pair()
    try:
        collector = InterleavedCollector(reader, prebuf=interleave([SPS, PPS]))
        stats = DepackStats()
        payloads = [p.payload for p in collector.packets(stats)]
        assert payloads == [SPS, PPS]
    finally:
        reader.close()
        writer.close()


def test_prebuf_precedes_bytes_read_from_the_socket():
    """Ordering matters as much as presence. prebuf holds the *earlier* bytes;
    appending it after the socket data would splice the stream backwards and
    strand the opening keyframe's FU-A start behind its own continuations.
    """
    reader, writer = _tcp_pair()
    try:
        collector = InterleavedCollector(reader, prebuf=interleave([SPS]))
        writer.sendall(interleave([PPS], start_seq=2))
        writer.close()
        collector.collect(0.3, allow_early_stop=True)

        stats = DepackStats()
        assert [p.payload for p in collector.packets(stats)] == [SPS, PPS]
    finally:
        reader.close()


def test_no_prebuf_is_the_unaffected_path():
    reader, writer = _tcp_pair()
    try:
        collector = InterleavedCollector(reader)
        assert collector.bytes_read == 0
        writer.sendall(interleave([SPS]))
        writer.close()
        collector.collect(0.3, allow_early_stop=True)
        assert [p.payload for p in collector.packets(DepackStats())] == [SPS]
    finally:
        reader.close()


# ── accumulation across attempts ─────────────────────────────────────────────

def test_collect_accumulates_across_attempts():
    """capture_frame pumps the same collector repeatedly; each window has to
    add to the last rather than replacing it."""
    reader, writer = _tcp_pair()
    try:
        collector = InterleavedCollector(reader)
        writer.sendall(interleave([SPS]))
        collector.collect(0.3, allow_early_stop=True)
        first = collector.bytes_read

        writer.sendall(interleave([PPS], start_seq=2))
        writer.close()
        collector.collect(0.3, allow_early_stop=True)

        assert collector.bytes_read > first
        assert collector.bytes_last_round > 0, "second round reported no new bytes"
        assert [p.payload for p in collector.packets(DepackStats())] == [SPS, PPS]
    finally:
        reader.close()


def test_bytes_last_round_is_zero_when_the_sender_goes_quiet():
    """This is the stall signal: capture_frame withholds the mid-IDR bonus
    window when nothing new arrived, because more waiting won't help."""
    reader, writer = _tcp_pair()
    try:
        collector = InterleavedCollector(reader)
        writer.sendall(interleave([SPS]))
        collector.collect(0.3, allow_early_stop=True)
        collector.collect(0.2, allow_early_stop=True)
        assert collector.bytes_last_round == 0
    finally:
        reader.close()
        writer.close()


# ── datagram collector ───────────────────────────────────────────────────────

def _udp_pair():
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx.connect(rx.getsockname())
    return rx, tx


def test_datagram_collector_preserves_message_boundaries():
    """Concatenating datagrams would be wrong twice: there is no $-framing to
    find, and the boundaries are the only thing separating packets."""
    rx, tx = _udp_pair()
    try:
        for seq, payload in enumerate([SPS, PPS], start=1):
            tx.send(make_rtp_datagram(seq=seq, payload=payload))
        collector = DatagramCollector(rx)
        collector.collect(0.3, allow_early_stop=False)

        assert [p.payload for p in collector.packets(DepackStats())] == [SPS, PPS]
        assert collector.bytes_read > 0
    finally:
        rx.close()
        tx.close()


def test_datagram_collector_repairs_reordering():
    rx, tx = _udp_pair()
    try:
        for seq in (1, 3, 2, 4):
            tx.send(make_rtp_datagram(seq=seq, payload=bytes([seq])))
        collector = DatagramCollector(rx, reorder_window=4)
        collector.collect(0.3, allow_early_stop=False)

        stats = DepackStats()
        assert [p.seq for p in collector.packets(stats)] == [1, 2, 3, 4]
        assert stats.packets_reordered == 1
    finally:
        rx.close()
        tx.close()


# ── the diagnostics polymorphism ─────────────────────────────────────────────

def test_each_collector_returns_diagnostics_for_its_own_wire():
    """diagnose_rtp scans for $-framing, so pointing it at UDP reports zero
    packets — an empty diagnostic on exactly the failure it should explain.
    Each collector has to answer with the dumper matching its wire."""
    reader, writer = _tcp_pair()
    rx, tx = _udp_pair()
    try:
        tcp = InterleavedCollector(reader, prebuf=make_rtp_pkt(payload=SPS, seq=1))
        tx.send(make_rtp_datagram(seq=1, payload=SPS))
        udp = DatagramCollector(rx)
        udp.collect(0.3, allow_early_stop=False)

        assert tcp.diagnose()["packets"] == 1
        assert udp.diagnose()["packets"] == 1, \
            "datagram collector fell back to the $-framing dumper"
        # Same key shape, so one formatter serves both transports.
        assert set(tcp.diagnose()) == set(udp.diagnose())
    finally:
        for s in (reader, writer, rx, tx):
            s.close()


# ── the read loop must never block ───────────────────────────────────────────
#
# Regression for a hang, which is the worst shape a bug can take: no error, no
# timeout, no wrong answer to notice — the capture simply never returns. The
# first version of the shared read loop signaled "keep going" when select had
# timed out but the window had not expired, and the caller then called a
# blocking recv() on an idle socket. It survived every hermetic test because
# their windows were shorter than one poll interval, and only surfaced against a
# real encoder where the window is seconds long.

def test_interleaved_collect_returns_when_the_socket_stays_idle():
    """Window longer than the internal poll interval, nothing ever sent."""
    reader, writer = _tcp_pair()
    try:
        collector = InterleavedCollector(reader)
        started = time.monotonic()
        collector.collect(1.2, allow_early_stop=True)
        elapsed = time.monotonic() - started

        assert elapsed < 5.0, "collect() blocked on an idle socket"
        assert collector.bytes_read == 0
    finally:
        reader.close()
        writer.close()


def test_datagram_collect_returns_when_the_socket_stays_idle():
    rx, tx = _udp_pair()
    try:
        collector = DatagramCollector(rx)
        started = time.monotonic()
        collector.collect(1.2, allow_early_stop=True)
        elapsed = time.monotonic() - started

        assert elapsed < 5.0, "collect() blocked on an idle socket"
        assert collector.bytes_read == 0
    finally:
        rx.close()
        tx.close()


def test_collect_returns_after_a_gap_longer_than_the_poll_interval():
    """Data, then a silence longer than one poll, then the window ends. The
    idle stretch in the middle is where the blocking read used to strand."""
    rx, tx = _udp_pair()
    try:
        tx.send(make_rtp_datagram(seq=1, payload=SPS))
        collector = DatagramCollector(rx)
        started = time.monotonic()
        collector.collect(1.5, allow_early_stop=False)
        elapsed = time.monotonic() - started

        assert elapsed < 5.0, "collect() stranded in the gap after the burst"
        assert collector.bytes_read > 0
        assert [p.payload for p in collector.packets(DepackStats())] == [SPS]
    finally:
        rx.close()
        tx.close()


def test_a_small_stream_does_not_early_stop_even_when_permitted():
    """`MIN_BYTES_BEFORE_EARLY_STOP` is a real guard, not stale tuning.

    Backlog L6 read the 50KB floor as a constant tuned for one workload that a
    smaller read would never reach, and it was nearly deleted on that basis.
    Measuring said the opposite: at the time it was the only thing stopping
    clip from cutting its own windows short, because `_collect_units` derived
    `allow_early_stop` from "keyframe in hand" — snap's stop condition — while
    clip still owed the caller duration.

    That rule now derives from `is_satisfied` (L8), so the caller no longer
    asks for something unsafe. The floor stays as what it was written to be: a
    lull before enough has arrived is more likely a slow start than a burst
    ending, and a component about to serve a third wire shape should not
    truncate itself for a caller that asks too eagerly.

    So: permitted, below the floor, with a real gap mid-window — and it must
    still spend the window.
    """
    rx, tx = _udp_pair()
    try:
        tx.send(make_rtp_datagram(seq=1, payload=SPS))
        collector = DatagramCollector(rx)
        started = time.monotonic()
        collector.collect(1.5, allow_early_stop=True)
        elapsed = time.monotonic() - started

        assert collector.bytes_read < MIN_BYTES_BEFORE_EARLY_STOP, (
            "fixture must stay below the floor for this test to mean anything"
        )
        assert elapsed >= 1.4, (
            f"returned after {elapsed:.2f}s of a 1.5s window — the byte floor "
            f"no longer protects a low-bitrate clip from stopping early"
        )
    finally:
        rx.close()
        tx.close()


def test_early_stop_does_fire_once_the_floor_is_cleared():
    """Non-vacuity for the test above: the mechanism itself still works.

    Without this, a floor of infinity would pass the previous test.
    """
    rx, tx = _udp_pair()
    try:
        # Push past the floor, then go quiet.
        payload = b"\x00" * 1200
        sent = 0
        seq = 1
        while sent < MIN_BYTES_BEFORE_EARLY_STOP + 20_000:
            datagram = make_rtp_datagram(seq=seq, payload=payload)
            tx.send(datagram)
            sent += len(datagram)
            seq += 1

        collector = DatagramCollector(rx)
        started = time.monotonic()
        collector.collect(4.0, allow_early_stop=True)
        elapsed = time.monotonic() - started

        assert collector.bytes_read >= MIN_BYTES_BEFORE_EARLY_STOP
        assert elapsed < 3.0, (
            f"spent {elapsed:.2f}s of a 4s window after the source went quiet "
            f"with the floor cleared — early stop never fired"
        )
    finally:
        rx.close()
        tx.close()


def test_collect_honors_its_window_rather_than_running_long():
    rx, tx = _udp_pair()
    try:
        collector = DatagramCollector(rx)
        started = time.monotonic()
        collector.collect(0.8, allow_early_stop=False)
        elapsed = time.monotonic() - started
        assert 0.7 <= elapsed < 2.5, f"window not honored: {elapsed:.2f}s"
    finally:
        rx.close()
        tx.close()
