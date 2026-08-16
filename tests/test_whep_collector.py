"""The WHEP collector: push-fed, read like every other collector.

The existing collectors pull from a socket inside a window. WHEP arrives by
callback from an event loop on another thread, so this one is fed rather than
reading — but it presents the same three methods, because
`collect_access_units` and everything above it must not learn that a third wire
shape exists (`docs/transports.md` §16).

Two design constraints are load-bearing here and both are about *later*:

* **Bucket by payload type, select at read.** depackr is a video-only tool
  today by omission, not by principle; audio on clips is a planned sprint. The
  DTLS tap already carries audio RTP — it is filtered out downstream, not at
  ingest — so a future audio track must be able to join without restructuring
  `collect()`/`packets()`. Discarding unselected payload types at ingest would
  be the expensive-to-widen layer.
* **Nothing here knows how many codecs exist.** The constraint set is two
  today and grows to VP8/VP9/AV1 later.
"""
from __future__ import annotations

import threading
import time

import pytest
from synth import make_rtp_datagram

from depackr.depacketize.stats import DepackStats
from depackr.transports._whep_collector import WhepCollector

SPS = b"\x67\x42\x00\x1f"
VIDEO_PT = 103
AUDIO_PT = 111


def _video(seq: int, payload: bytes = SPS) -> bytes:
    return make_rtp_datagram(seq=seq, payload=payload, pt=VIDEO_PT)


def _audio(seq: int) -> bytes:
    return make_rtp_datagram(seq=seq, payload=b"\xde\xad", pt=AUDIO_PT, ssrc=2)


def test_fed_datagrams_come_back_as_packets():
    collector = WhepCollector(payload_type=VIDEO_PT)
    collector.feed(_video(1))
    collector.feed(_video(2))

    packets = list(collector.packets(DepackStats()))

    assert [p.seq for p in packets] == [1, 2]
    assert [p.payload for p in packets] == [SPS, SPS]


def test_byte_counters_match_the_other_collectors():
    collector = WhepCollector(payload_type=VIDEO_PT)
    one, two = _video(1), _video(2)
    collector.feed(one)

    assert collector.bytes_read == len(one)

    collector.collect(0.05, allow_early_stop=False)
    collector.feed(two)

    assert collector.bytes_read == len(one) + len(two)


# ── The audio seam ───────────────────────────────────────────────────────────

def test_only_the_selected_payload_type_is_depacketized():
    collector = WhepCollector(payload_type=VIDEO_PT)
    collector.feed(_video(1))
    collector.feed(_audio(1))
    collector.feed(_video(2))

    packets = list(collector.packets(DepackStats()))

    assert [p.seq for p in packets] == [1, 2]
    assert all(p.payload == SPS for p in packets)


def test_unselected_payload_types_are_kept_not_dropped():
    """The audio sprint's entire ingest path, arriving early.

    Audio RTP already reaches the tap — it is only filtered downstream. If it
    were discarded here, adding audio later would mean reopening ingest rather
    than selecting a second bucket.
    """
    collector = WhepCollector(payload_type=VIDEO_PT)
    collector.feed(_video(1))
    collector.feed(_audio(1))
    collector.feed(_audio(2))

    assert collector.payload_types() == {VIDEO_PT: 1, AUDIO_PT: 2}


def test_a_second_track_can_be_read_without_touching_ingest():
    """Proof the seam is real: same buffer, different selection."""
    collector = WhepCollector(payload_type=VIDEO_PT)
    collector.feed(_video(1))
    collector.feed(_audio(1))
    collector.feed(_audio(2))

    audio = list(collector.packets(DepackStats(), select=AUDIO_PT))

    assert [p.seq for p in audio] == [1, 2]
    assert all(p.payload == b"\xde\xad" for p in audio)


def test_selecting_a_payload_type_that_never_arrived_is_empty_not_an_error():
    collector = WhepCollector(payload_type=VIDEO_PT)
    collector.feed(_audio(1))

    assert list(collector.packets(DepackStats())) == []
    assert collector.payload_types() == {AUDIO_PT: 1}, \
        "diagnostics must still show what did arrive"


# ── Window semantics, matching transports/_collect.py ────────────────────────

def test_collect_spends_its_window_when_nothing_arrives():
    collector = WhepCollector(payload_type=VIDEO_PT)
    started = time.monotonic()
    collector.collect(0.6, allow_early_stop=False)

    assert 0.5 <= time.monotonic() - started < 2.0


def test_bytes_last_round_reports_only_the_current_window():
    collector = WhepCollector(payload_type=VIDEO_PT)
    collector.feed(_video(1))
    collector.collect(0.05, allow_early_stop=False)
    first = collector.bytes_last_round

    collector.collect(0.05, allow_early_stop=False)

    assert first > 0, "bytes fed before the window count toward it"
    assert collector.bytes_last_round == 0, "a silent window reports zero"


def test_early_stop_fires_once_the_floor_is_cleared():
    from depackr.transports._collect import MIN_BYTES_BEFORE_EARLY_STOP

    collector = WhepCollector(payload_type=VIDEO_PT)
    seq = 1
    while collector.bytes_read < MIN_BYTES_BEFORE_EARLY_STOP + 5_000:
        collector.feed(_video(seq, payload=b"\x41" * 1100))
        seq += 1

    started = time.monotonic()
    collector.collect(4.0, allow_early_stop=True)

    assert time.monotonic() - started < 3.0, "early stop never fired"


def test_a_small_stream_does_not_early_stop():
    """Same floor as the socket collectors, for the same reason — see the
    long note in transports/_collect.py."""
    collector = WhepCollector(payload_type=VIDEO_PT)
    collector.feed(_video(1))

    started = time.monotonic()
    collector.collect(0.8, allow_early_stop=True)

    assert time.monotonic() - started >= 0.7


# ── Threading (§11c) ─────────────────────────────────────────────────────────

def test_feeding_from_another_thread_while_collecting_loses_nothing():
    """`feed` runs on aiortc's event loop; `collect` runs on the caller's."""
    collector = WhepCollector(payload_type=VIDEO_PT)
    count = 300

    def producer():
        for seq in range(1, count + 1):
            collector.feed(_video(seq))
            time.sleep(0.001)

    thread = threading.Thread(target=producer)
    thread.start()
    collector.collect(0.5, allow_early_stop=False)
    thread.join(timeout=5)

    assert collector.payload_types()[VIDEO_PT] == count
    assert len(list(collector.packets(DepackStats()))) == count


def test_reading_while_a_feed_is_in_flight_returns_a_stable_snapshot():
    """`packets()` must not iterate a list another thread is appending to."""
    collector = WhepCollector(payload_type=VIDEO_PT)
    for seq in range(1, 51):
        collector.feed(_video(seq))

    stop = threading.Event()

    def producer():
        seq = 51
        while not stop.is_set():
            collector.feed(_video(seq))
            seq += 1
            # Throttled deliberately. An unthrottled feeder makes this test
            # quadratic — the bucket grows without bound while every read
            # copies and re-parses all of it — which is 16s of measuring the
            # producer rather than the concurrency being tested.
            time.sleep(0.001)

    thread = threading.Thread(target=producer)
    thread.start()
    try:
        for _ in range(20):
            list(collector.packets(DepackStats()))
    finally:
        stop.set()
        thread.join(timeout=5)


# ── Protocol conformance ─────────────────────────────────────────────────────

def test_it_presents_the_same_surface_as_the_socket_collectors():
    """`collect_access_units` must not be able to tell the wires apart."""
    from depackr.transports._collect import DatagramCollector

    for name in ("collect", "packets", "diagnose", "bytes_read",
                 "bytes_last_round"):
        assert hasattr(WhepCollector(payload_type=VIDEO_PT), name), name
        assert hasattr(DatagramCollector.__new__(DatagramCollector), name) or \
            hasattr(DatagramCollector, name), name


def test_diagnose_reports_the_datagram_wire_shape():
    collector = WhepCollector(payload_type=VIDEO_PT)
    collector.feed(_video(1))
    collector.feed(_audio(1))

    report = collector.diagnose()

    assert isinstance(report, dict)
    assert report, "an empty report explains nothing about a failed capture"


def test_the_buffer_is_capped():
    """A firehose must not grow the buffer without bound, exactly as in
    transports/_collect.py."""
    from depackr.transports._collect import MAX_COLLECT_BYTES

    collector = WhepCollector(payload_type=VIDEO_PT)
    big = b"\x80" + bytes([VIDEO_PT]) + b"\x00" * 1400
    fed = 0
    while fed < MAX_COLLECT_BYTES + 200_000:
        collector.feed(big)
        fed += len(big)

    assert collector.bytes_read <= MAX_COLLECT_BYTES + len(big)


@pytest.mark.parametrize("junk", [b"", b"\x80", b"\x80\x67"])
def test_runt_datagrams_are_ignored_without_raising(junk):
    """The tap hands us whatever SRTP decrypted; a short read must not take
    down the event loop thread."""
    collector = WhepCollector(payload_type=VIDEO_PT)
    collector.feed(junk)

    assert list(collector.packets(DepackStats())) == []


# ── Multi-profile answers: binding to one PT is the bug ──────────────────────
#
# Pion answers with the same codec at two payload types, one per H.264 profile,
# and transmits on whichever matches its publisher. Selecting by SDP order
# bound depackr to 99 while the media was on 101: 4MB of RTP, zero access
# units, and a faithful report of the wrong payload type.

def test_it_reads_whichever_candidate_actually_carries_media():
    collector = WhepCollector(payload_type={99, 101, 103})
    for seq in range(1, 6):
        collector.feed(make_rtp_datagram(seq=seq, payload=SPS, pt=101))

    assert collector.active_payload_type() == 101
    assert [p.seq for p in collector.packets(DepackStats())] == [1, 2, 3, 4, 5]


def test_the_first_candidate_is_not_preferred_when_it_is_silent():
    """The exact Broadcast Box shape: 99 offered first, media on 101."""
    collector = WhepCollector(payload_type={99, 101})
    for seq in range(1, 4):
        collector.feed(make_rtp_datagram(seq=seq, payload=SPS, pt=101))

    assert collector.active_payload_type() == 101
    assert len(list(collector.packets(DepackStats()))) == 3


def test_the_busiest_candidate_wins():
    """Both readable and both carrying something: take the real track, not
    whichever happened to arrive first."""
    collector = WhepCollector(payload_type={99, 101})
    collector.feed(make_rtp_datagram(seq=1, payload=SPS, pt=99))
    for seq in range(1, 20):
        collector.feed(make_rtp_datagram(seq=seq, payload=SPS, pt=101, ssrc=7))

    assert collector.active_payload_type() == 101


def test_a_non_candidate_track_is_never_selected():
    """Audio must not be mistaken for the video track just by being loud."""
    collector = WhepCollector(payload_type={99, 101})
    for seq in range(1, 30):
        collector.feed(_audio(seq))
    collector.feed(make_rtp_datagram(seq=1, payload=SPS, pt=99))

    assert collector.active_payload_type() == 99


def test_no_media_on_any_candidate_reports_none():
    collector = WhepCollector(payload_type={99, 101})
    collector.feed(_audio(1))

    assert collector.active_payload_type() is None
    assert list(collector.packets(DepackStats())) == []
    assert collector.payload_types() == {AUDIO_PT: 1}


def test_a_single_payload_type_still_works_unwrapped():
    """The MediaMTX shape — one PT — must not need a set at the call site."""
    collector = WhepCollector(payload_type=96)
    collector.feed(make_rtp_datagram(seq=1, payload=SPS, pt=96))

    assert collector.active_payload_type() == 96
    assert len(list(collector.packets(DepackStats()))) == 1
