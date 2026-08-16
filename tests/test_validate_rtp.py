"""validate_rtp_stream against a real UDP socket, driven adversarially.

Everything here sends over loopback UDP rather than mocking, because the point
is the receive path. But loopback never reorders, drops or restarts a sequence
space on its own — so the cases that actually matter are *synthesized*: packets
are handed to the socket in a deliberately hostile order, with holes punched and
sequence numbers restarted mid-stream.

That is the division of labor set in Phase 0: the integration suite proves the
happy path against a real server, and these prove the machinery survives the
conditions a clean local wire structurally cannot produce.
"""
from __future__ import annotations

import socket
import threading
import time

import pytest
from synth import make_fu_a_payload, make_rtp_datagram

import depackr
from depackr import validate_rtp_stream

SPS = b"\x67\x42\x00\x1f\x96\x54"
PPS = b"\x68\xee\x31\xb2\x1b"
IDR = b"\x65" + b"\x11" * 60

SDP_H264 = (
    "v=0\r\n"
    "m=video 5004 RTP/AVP 96\r\n"
    "a=rtpmap:96 H264/90000\r\n"
)


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _send(port: int, datagrams) -> None:
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        for d in datagrams:
            tx.sendto(d, ("127.0.0.1", port))
    finally:
        tx.close()


def _exchange(datagrams, sdp, read_timeout, kw):
    """One attempt: start the validator, feed it, collect the result."""
    port = _free_udp_port()
    box: dict = {}

    def _run():
        try:
            box["result"] = validate_rtp_stream(
                f"rtp://127.0.0.1:{port}", sdp=sdp,
                read_timeout=read_timeout, **kw)
        except BaseException as exc:            # surface, never hang the join
            box["error"] = exc

    worker = threading.Thread(target=_run, daemon=True)
    worker.start()
    try:
        # Give the validator time to bind. Probing the port would be worse than
        # a short wait: a probe *is* a bind, so it steals the port from the
        # validator and turns a readiness check into the very race it was
        # meant to remove (observed as EADDRINUSE). The wait is not load-bearing
        # for correctness — a miss produces zero bytes, which the caller retries.
        time.sleep(0.05)
        _send(port, datagrams)
    finally:
        worker.join(timeout=read_timeout * 8 + 5.0)

    if "error" in box:
        raise box["error"]
    assert "result" in box, "validator thread never finished"
    return box["result"]


def _validate(datagrams, *, sdp=SDP_H264, read_timeout=0.3, attempts=3, **kw):
    """Run the validator against a live UDP socket and feed it the datagrams.

    Retries only when the exchange itself failed to deliver — the validator
    hadn't bound in time, or the port was taken. A product failure (packets
    arrived and something was wrong with them) is returned on the first attempt
    and never retried, so a real bug can't be papered over by a second try.
    """
    for attempt in range(attempts):
        result = _exchange(datagrams, sdp, read_timeout, kw)
        delivered = result.error not in ("no_rtp_data",) and not (
            result.error or "").startswith("socket:")
        if delivered or attempt == attempts - 1:
            return result
    raise AssertionError("unreachable")


def _frame(start_seq=1, ts=900):
    """SPS + PPS + a fragmented IDR — three FU-A packets."""
    payloads = [
        SPS, PPS,
        make_fu_a_payload(start=True, end=False, payload_data=b"\x11" * 200),
        make_fu_a_payload(start=False, end=False, payload_data=b"\x22" * 200),
        make_fu_a_payload(start=False, end=True, payload_data=b"\x44" * 200),
    ]
    return [make_rtp_datagram(seq=start_seq + i, timestamp=ts, payload=p)
            for i, p in enumerate(payloads)]


# ── the basic gate ───────────────────────────────────────────────────────────

def test_clean_stream_validates():
    result = _validate(_frame())
    assert result.ok is True, result.error
    assert result.transport == "rtp"
    assert result.rtp is not None
    assert result.rtp.clean is True


def test_silence_is_not_success():
    """Nothing arrived. The whole point of the liveness gate."""
    result = validate_rtp_stream(f"rtp://127.0.0.1:{_free_udp_port()}",
                                 sdp=SDP_H264, read_timeout=0.2)
    assert result.ok is False
    assert result.error == "no_rtp_data"


def test_non_rtp_noise_is_not_success():
    """Datagrams arrive but none of them are RTP — bytes flowing is not the
    same as a stream working."""
    result = _validate([b"not rtp at all" * 4] * 5, sdp=None)
    assert result.ok is False
    assert result.error in ("unknown_codec", "no_access_units")


def test_bad_url_fails_before_binding_anything():
    result = validate_rtp_stream("rtsp://198.51.100.23/live")
    assert result.ok is False
    assert result.error.startswith("url_parse:")


# ── codec resolution, the problem RTP creates by having no signaling ────────

def test_codec_comes_from_the_supplied_sdp():
    result = _validate(_frame(), sdp=SDP_H264)
    assert result.ok is True


def test_codec_is_sniffed_when_no_sdp_is_supplied():
    """No SDP and a dynamic payload type: the payload bytes are all there is."""
    result = _validate(_frame(), sdp=None)
    assert result.ok is True, result.error


def test_sniffing_reads_past_a_leading_fragment_continuation():
    """The first packet may be a mid-fragment whose leading byte describes the
    fragmentation rather than the codec. Sniffing one packet would give up."""
    tail = [make_rtp_datagram(seq=1, timestamp=900,
                              payload=make_fu_a_payload(start=False, end=False,
                                                        payload_data=b"\x22" * 80))]
    result = _validate(tail + _frame(start_seq=2, ts=1800), sdp=None)
    assert result.ok is True, result.error


def test_static_payload_type_resolves_without_rtpmap():
    """RFC 3551 assigns PT 26 to JPEG, so an SDP with no a=rtpmap still
    identifies the codec."""
    from depackr.transports.rtp import _codec_from_sdp
    sdp = depackr.parse_sdp("v=0\r\nm=video 5004 RTP/AVP 26\r\n")
    assert _codec_from_sdp(sdp) == "mjpeg"


# ── the adversarial cases loopback cannot produce on its own ─────────────────

def test_reordered_packets_are_repaired():
    frame = _frame()
    shuffled = [frame[0], frame[2], frame[1], frame[3], frame[4]]

    result = _validate(shuffled, reorder_window=8)

    assert result.ok is True, result.error
    assert result.rtp.packets_recovered >= 1
    assert result.rtp.packets_missing == 0
    assert result.rtp.clean is True


def test_a_hole_mid_fragment_is_reported_and_the_unit_abandoned():
    frame = _frame()
    del frame[3]   # sequence 4 never arrives, mid-FU-A

    result = _validate(frame)

    assert result.rtp.packets_missing == 1
    assert result.rtp.fragments_dropped == 1
    assert result.rtp.clean is False


def test_a_second_ssrc_on_the_same_port_is_demuxed_out():
    """One UDP port can carry several sources; interleaving them would splice
    two unrelated bitstreams into one."""
    mine = _frame()
    intruder = [make_rtp_datagram(seq=900 + i, timestamp=5000, ssrc=0xBEEF,
                                  payload=b"\x41" + b"\x99" * 50)
                for i in range(3)]

    result = _validate(mine[:2] + intruder + mine[2:])

    assert result.rtp.packets_from_other_sources == 3
    assert result.ok is True, result.error


def test_a_mid_stream_sequence_restart_resyncs():
    """A camera rebooting keeps its SSRC and restarts numbering from a low
    value. Without RFC 3550 plausibility bounds this reads as a ~60000-packet
    backward jump and the stream never recovers."""
    first = _frame(start_seq=40000, ts=900)
    restarted = _frame(start_seq=3, ts=1800)

    result = _validate(first + restarted)

    assert result.rtp.source_restarts == 1
    assert result.rtp.packets_missing == 0, "fabricated loss from the restart"
    assert result.ok is True, result.error


def test_duplicated_packets_do_not_double_count():
    frame = _frame()
    result = _validate(frame + [frame[-1]])
    assert result.rtp.packets_duplicated >= 1
    assert result.ok is True, result.error


# ── dispatch ─────────────────────────────────────────────────────────────────

def test_routes_through_the_public_validate():
    port = _free_udp_port()
    result = depackr.validate(f"rtp://127.0.0.1:{port}", sdp=SDP_H264,
                              read_timeout=0.2)
    assert result.transport == "rtp"
    assert result.ok is False   # nothing is sending


def test_sdp_can_be_a_file_path(tmp_path):
    """ffmpeg writes an .sdp file when it publishes plain RTP, so a path is the
    form callers most often already have."""
    sdp_file = tmp_path / "stream.sdp"
    sdp_file.write_text(SDP_H264, encoding="utf-8")
    result = _validate(_frame(), sdp=str(sdp_file))
    assert result.ok is True, result.error


def test_a_missing_sdp_file_is_reported_not_swallowed():
    result = validate_rtp_stream(f"rtp://127.0.0.1:{_free_udp_port()}",
                                 sdp="/nonexistent/path/to.sdp",
                                 read_timeout=0.1)
    assert result.ok is False
    assert result.error.startswith("sdp_read:")


@pytest.mark.parametrize("url", [
    "rtp://0.0.0.0",              # no port
    "rtp://admin:pw@0.0.0.0:5004",  # userinfo
])
def test_malformed_urls_fail_cleanly(url):
    result = validate_rtp_stream(url)
    assert result.ok is False
    assert result.error.startswith("url_parse:")
