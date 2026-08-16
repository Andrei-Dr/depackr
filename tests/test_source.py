"""Packet sources — ordering, loss accounting and SSRC demux.

The load-bearing property under test: `interleaved_source` and
`datagram_source` funnel through the *same* ordering implementation, so the
sequence/loss logic cannot rot in a branch only one transport exercises.
A depacketizer must not be able to tell which source it was handed.
"""
from __future__ import annotations

from synth import make_rtp_datagram, make_rtp_pkt

from depackr.depacketize.source import datagram_source, interleaved_source
from depackr.depacketize.stats import DepackStats


def _payloads(pkts):
    return [p.payload for p in pkts]


def _seqs(pkts):
    return [p.seq for p in pkts]


# ── interleaved (RTSP over TCP) ──────────────────────────────────────────────

def test_interleaved_yields_packets_in_order():
    raw = b"".join(make_rtp_pkt(seq=n, payload=bytes([n])) for n in (1, 2, 3))
    assert _payloads(interleaved_source(raw)) == [b"\x01", b"\x02", b"\x03"]


def test_interleaved_filters_by_channel():
    raw = (make_rtp_pkt(channel=0, seq=1, payload=b"\x01")
           + make_rtp_pkt(channel=1, seq=2, payload=b"\x02")
           + make_rtp_pkt(channel=0, seq=2, payload=b"\x03"))
    assert _payloads(interleaved_source(raw, channel=0)) == [b"\x01", b"\x03"]


def test_interleaved_resyncs_past_a_bogus_dollar_byte():
    """A 0x24 inside a payload parses as a plausible $-frame with a random
    length. Advancing one byte keeps later real frames recoverable; the old
    `break` dropped every frame after the first misaligned 0x24."""
    good = make_rtp_pkt(seq=1, payload=b"\x67\x42")
    raw = b"\x24\x00\xff\xff" + good
    assert _payloads(interleaved_source(raw)) == [b"\x67\x42"]


def test_interleaved_skips_non_rtp_framing():
    """$-frame whose length fits but whose body is not RTP (V != 2)."""
    junk = b"\x24\x00\x00\x0e" + b"\x00" * 14
    good = make_rtp_pkt(seq=1, payload=b"\x67\x42")
    assert _payloads(interleaved_source(junk + good)) == [b"\x67\x42"]


def test_interleaved_reports_a_server_side_gap():
    """TCP is lossless, but a server can drop RTP before it ever sends. The
    gap has to surface here or a fragment gets spliced across the hole."""
    stats = DepackStats()
    raw = (make_rtp_pkt(seq=1, payload=b"\x01")
           + make_rtp_pkt(seq=4, payload=b"\x02"))
    pkts = list(interleaved_source(raw, stats=stats))
    assert [p.lost_before for p in pkts] == [0, 2]
    assert stats.packets_lost == 2


# ── datagram (UDP / decrypted SRTP) ──────────────────────────────────────────

def test_datagram_passthrough_in_order():
    grams = [make_rtp_datagram(seq=n, payload=bytes([n])) for n in (1, 2, 3)]
    assert _payloads(datagram_source(grams)) == [b"\x01", b"\x02", b"\x03"]


def test_datagram_reorders_within_window():
    grams = [make_rtp_datagram(seq=n, payload=bytes([n])) for n in (1, 3, 2, 4)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))
    assert _seqs(pkts) == [1, 2, 3, 4]
    assert stats.packets_reordered == 1
    assert stats.packets_lost == 0


def test_datagram_reordered_packets_report_no_loss():
    """Out-of-order is not loss. Marking it as loss would make the reassembler
    abandon a perfectly recoverable fragment."""
    grams = [make_rtp_datagram(seq=n) for n in (1, 3, 2, 4)]
    pkts = list(datagram_source(grams, reorder_window=4))
    assert [p.lost_before for p in pkts] == [0, 0, 0, 0]


def test_datagram_drops_duplicates():
    grams = [make_rtp_datagram(seq=n) for n in (1, 2, 2, 3)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))
    assert _seqs(pkts) == [1, 2, 3]
    assert stats.packets_duplicated == 1


def test_datagram_recovers_a_packet_arriving_just_inside_the_window():
    """seq 3 is skipped and turns up two slots later — inside a window of 3,
    so the buffer still has room to slot it back in."""
    grams = [make_rtp_datagram(seq=n) for n in (1, 2, 4, 5, 3, 6)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=3, stats=stats))
    assert _seqs(pkts) == [1, 2, 3, 4, 5, 6]
    assert stats.packets_reordered == 1
    assert stats.packets_lost == 0
    assert stats.packets_late == 0


def test_datagram_drops_a_packet_arriving_just_outside_the_window():
    """The mirror case, one slot further out. seq 3 is genuinely gone by the
    time it shows up.

    Two things must hold, and the second is the one that matters: the hole is
    accounted as loss when the stream advances past it, and the late arrival is
    NOT resurrected into the output out of order — that would hand the
    reassembler a fragment from the wrong place in the bitstream.
    """
    grams = [make_rtp_datagram(seq=n) for n in (1, 2, 4, 5, 6, 7, 3, 8)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=2, stats=stats))

    assert 3 not in _seqs(pkts)
    assert _seqs(pkts) == sorted(_seqs(pkts))          # never emitted out of order
    assert _seqs(pkts) == [1, 2, 4, 5, 6, 7, 8]
    assert stats.packets_lost == 1                      # the hole, counted at seq 4
    assert stats.packets_late == 1                      # the doomed arrival, counted
    # And the packet after the hole carries the gap so reassembly can abandon.
    assert [p.lost_before for p in pkts] == [0, 0, 1, 0, 0, 0, 0]


def test_reordered_counts_only_packets_actually_put_back_in_place():
    """`packets_reordered` means recovered. A packet that arrives out of order
    and still misses its slot is late — counting it as both makes the two
    counters contradict each other and hides that the window was too small."""
    grams = [make_rtp_datagram(seq=n) for n in (10, 11, 12, 13, 14, 15, 16, 9)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))

    assert 9 not in _seqs(pkts)
    assert stats.packets_late == 1
    assert stats.packets_reordered == 0


def test_datagram_reports_real_loss():
    grams = [make_rtp_datagram(seq=n) for n in (1, 2, 6)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=2, stats=stats))
    assert [p.lost_before for p in pkts] == [0, 0, 3]
    assert stats.packets_lost == 3


def test_datagram_handles_sequence_wraparound():
    """16-bit seq wraps every 65536 packets — roughly every 40s of 1080p."""
    grams = [make_rtp_datagram(seq=n & 0xFFFF, payload=bytes([i]))
             for i, n in enumerate((0xFFFE, 0xFFFF, 0x0000, 0x0001))]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))
    assert _seqs(pkts) == [0xFFFE, 0xFFFF, 0x0000, 0x0001]
    assert stats.packets_lost == 0
    assert stats.packets_late == 0


def test_datagram_reorders_across_wraparound():
    grams = [make_rtp_datagram(seq=n) for n in (0xFFFF, 0x0001, 0x0000, 0x0002)]
    pkts = list(datagram_source(grams, reorder_window=4))
    assert _seqs(pkts) == [0xFFFF, 0x0000, 0x0001, 0x0002]


def test_datagram_locks_to_first_ssrc():
    """One UDP port can carry several sources; interleaving them would splice
    two unrelated bitstreams together."""
    grams = [make_rtp_datagram(seq=1, ssrc=0xAAAA, payload=b"\x01"),
             make_rtp_datagram(seq=1, ssrc=0xBBBB, payload=b"\x02"),
             make_rtp_datagram(seq=2, ssrc=0xAAAA, payload=b"\x03")]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=2, stats=stats))
    assert _payloads(pkts) == [b"\x01", b"\x03"]
    assert stats.packets_wrong_ssrc == 1


def test_datagram_honors_a_pinned_ssrc():
    grams = [make_rtp_datagram(seq=1, ssrc=0xAAAA, payload=b"\x01"),
             make_rtp_datagram(seq=1, ssrc=0xBBBB, payload=b"\x02")]
    pkts = list(datagram_source(grams, reorder_window=2, ssrc=0xBBBB))
    assert _payloads(pkts) == [b"\x02"]


def test_datagram_flushes_the_buffer_at_end_of_stream():
    """Nothing may be stranded in the reorder buffer when the source ends."""
    grams = [make_rtp_datagram(seq=n) for n in (1, 2, 3)]
    assert _seqs(datagram_source(grams, reorder_window=64)) == [1, 2, 3]


def test_datagram_skips_unparseable_datagrams():
    grams = [make_rtp_datagram(seq=1, payload=b"\x01"),
             b"\x00\x01\x02",
             make_rtp_datagram(seq=2, payload=b"\x02")]
    assert _payloads(datagram_source(grams, reorder_window=2)) == [b"\x01", b"\x02"]


# ── sequence-space plausibility (RFC 3550 §A.1) ──────────────────────────────
#
# 16-bit sequence numbers cannot distinguish a large forward jump from a
# backward one — 40000 ahead and 25536 behind are the same arithmetic. Without
# plausibility bounds the jump reads as backwards, gets lifted to a *lower*
# extended sequence, and the reorder heap dutifully emits it ahead of packets
# that arrived earlier: the source violating the single guarantee it exists to
# provide, while reporting tens of thousands of fictional lost packets.

def test_large_forward_jump_never_emits_out_of_order():
    grams = [make_rtp_datagram(seq=n) for n in (100, 101, 40000, 40001, 40002)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))

    seqs = _seqs(pkts)
    assert seqs.index(100) < seqs.index(40001), \
        "emitted a post-jump packet before packets that arrived earlier"
    assert seqs == [100, 101, 40001, 40002]
    assert stats.packets_out_of_range == 1   # the unconfirmed first jump packet
    assert stats.source_resyncs == 1
    assert stats.packets_lost == 0, "fabricated loss from modular arithmetic"


def test_sender_sequence_restart_resyncs_instead_of_reporting_mass_loss():
    """A camera rebooting mid-session restarts its numbering on the same SSRC."""
    grams = [make_rtp_datagram(seq=n) for n in (5000, 5001, 5002, 1, 2, 3, 4)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))

    assert _seqs(pkts) == [5000, 5001, 5002, 2, 3, 4]
    assert stats.source_resyncs == 1
    assert stats.packets_lost == 0
    assert stats.packets_out_of_range == 1


def test_a_single_wild_sequence_number_is_dropped_not_treated_as_restart():
    """One implausible seq is more likely corruption than a reboot; a restart
    is only believed once a second, sequential packet confirms it."""
    grams = [make_rtp_datagram(seq=n) for n in (100, 101, 40000, 102, 103)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))

    assert _seqs(pkts) == [100, 101, 102, 103]
    assert stats.packets_out_of_range == 1
    assert stats.source_resyncs == 0
    assert stats.packets_lost == 0


def test_restart_evidence_does_not_survive_normal_traffic():
    """The two-packet confirmation means two *consecutive* observations.

    ``bad_seq`` records the sequence number that would confirm a restart. Held
    across intervening normal traffic it decays into a landmine: a wild packet
    now, hours of healthy stream, then one unrelated wild packet that happens
    to land on the remembered value, and the source resyncs on a single
    observation — exactly the evidence standard the mechanism exists to raise.

    RFC 3550's reference ``update_seq`` has the same hole; it only rearms
    ``bad_seq`` inside ``init_seq``. Clearing it whenever a packet is accepted
    is a strictly more conservative reading: it can only make a resync harder
    to trigger, never easier, and a real restart re-arms it on its very next
    packet.
    """
    seqs = [100, 101, 40000, *range(102, 111), 40001]
    grams = [make_rtp_datagram(seq=n) for n in seqs]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))

    assert _seqs(pkts) == [100, 101, *range(102, 111)]
    assert stats.source_resyncs == 0, (
        "resynced on a stale bad_seq — the second wild packet was unrelated to "
        "the first and confirmed nothing"
    )
    assert stats.packets_out_of_range == 2, "both wild packets dropped"
    assert stats.packets_lost == 0


def test_a_restart_still_confirms_on_the_packet_after_normal_traffic():
    """Non-vacuity for the clear above: it must not disarm real detection.

    A sender that restarts emits consecutive numbers, so the confirmation
    lands on the packet immediately after the first wild one and no accepted
    packet gets in between to clear the evidence.
    """
    seqs = [*range(100, 110), 40000, 40001, 40002]
    grams = [make_rtp_datagram(seq=n) for n in seqs]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))

    assert stats.source_resyncs == 1
    assert stats.packets_out_of_range == 1
    assert _seqs(pkts) == [*range(100, 110), 40001, 40002]


def test_a_gap_inside_max_dropout_is_loss_not_a_restart():
    """The boundary on the other side: a believable gap stays loss."""
    grams = [make_rtp_datagram(seq=n) for n in (100, 101, 2000, 2001)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=4, stats=stats))

    assert _seqs(pkts) == [100, 101, 2000, 2001]
    assert stats.source_resyncs == 0
    assert stats.packets_lost == 1898
    assert [p.lost_before for p in pkts] == [0, 0, 1898, 0]


def test_misorder_inside_max_misorder_is_still_repaired():
    """Reordering just inside the backward bound must not read as a restart."""
    grams = [make_rtp_datagram(seq=n) for n in (500, 560, 561, 510, 562)]
    stats = DepackStats()
    pkts = list(datagram_source(grams, reorder_window=8, stats=stats))

    assert _seqs(pkts) == [500, 510, 560, 561, 562]
    assert stats.source_resyncs == 0
    assert stats.packets_out_of_range == 0


# ── the shared-ordering invariant ────────────────────────────────────────────

def test_both_sources_agree_on_loss_for_the_same_packet_sequence():
    """Same logical packets, two wire shapes, identical ordering output.

    This is the guardrail for the one-_ordered()-implementation rule: if the
    TCP path ever grows its own sequence handling, these diverge.
    """
    seqs = (10, 11, 15, 16)
    interleaved = b"".join(make_rtp_pkt(seq=n, payload=bytes([n])) for n in seqs)
    grams = [make_rtp_datagram(seq=n, payload=bytes([n])) for n in seqs]

    tcp_stats, udp_stats = DepackStats(), DepackStats()
    tcp = list(interleaved_source(interleaved, stats=tcp_stats))
    udp = list(datagram_source(grams, reorder_window=0, stats=udp_stats))

    assert [(p.seq, p.lost_before, p.payload) for p in tcp] == \
           [(p.seq, p.lost_before, p.payload) for p in udp]
    assert tcp_stats.packets_lost == udp_stats.packets_lost == 3
