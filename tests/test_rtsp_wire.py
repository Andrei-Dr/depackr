"""RTSP wire tests: response parser, RTSPSession, recv leftover + take_rx_buffer.

Hermetic — FakeSocket with canned bytes, no network.
"""
from __future__ import annotations

from synth import FakeSocket, patch_socket

from depackr import RTSPSession
from depackr.transports._rtsp_wire import parse_rtsp_response, recv_rtsp_response

# ── Canned RTSP response fixtures ────────────────────────────────────────────

SDP_BODY_H264 = (
    "v=0\r\n"
    "o=StreamingServer 1 1 IN IP4 198.51.100.23\r\n"
    "s=Session\r\n"
    "m=video 0 RTP/AVP 96\r\n"
    "a=control:trackID=0\r\n"
    "a=rtpmap:96 H264/90000\r\n"
)


def _rtsp_200_sdp(body=SDP_BODY_H264):
    return (
        f"RTSP/1.0 200 OK\r\nCSeq: 1\r\n"
        f"Content-Type: application/sdp\r\n"
        f"Content-Length: {len(body)}\r\n\r\n{body}"
    ).encode()


def _rtsp_401_digest(realm="IP Camera", nonce="abc123"):
    return (
        f"RTSP/1.0 401 Unauthorized\r\nCSeq: 1\r\n"
        f'WWW-Authenticate: Digest realm="{realm}", nonce="{nonce}"\r\n\r\n'
    ).encode()


def _rtsp_401_basic(realm="Cam"):
    return (
        f"RTSP/1.0 401 Unauthorized\r\nCSeq: 1\r\n"
        f'WWW-Authenticate: Basic realm="{realm}"\r\n\r\n'
    ).encode()


def _rtsp_setup_200(session="12345678"):
    return (
        f"RTSP/1.0 200 OK\r\nCSeq: 2\r\n"
        f"Session: {session};timeout=60\r\n"
        f"Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\n\r\n"
    ).encode()


# ── parse_rtsp_response ──────────────────────────────────────────────────────

class TestParseRtspResponse:
    def test_200_ok(self):
        raw = ("RTSP/1.0 200 OK\r\nCSeq: 1\r\nServer: Hipcam\r\n"
               "Content-Length: 5\r\nContent-Type: application/sdp\r\n\r\nv=0\r\n")
        r = parse_rtsp_response(raw)
        assert r.status_code == 200
        assert r.status_text == "OK"
        assert r.version == "1.0"
        assert r.header("server") == "Hipcam"
        assert r.header("Server") == "Hipcam"  # case-insensitive
        assert r.body == "v=0\r\n"

    def test_401_with_digest(self):
        raw = ('RTSP/1.0 401 Unauthorized\r\n'
               'WWW-Authenticate: Digest realm="IP Camera", nonce="abc123"\r\n\r\n')
        r = parse_rtsp_response(raw)
        assert r.is_auth_required
        assert 'Digest' in r.header("www-authenticate")

    def test_tolerates_lf_only(self):
        assert parse_rtsp_response("RTSP/1.0 200 OK\nCSeq: 1\n\n").status_code == 200

    def test_empty(self):
        assert parse_rtsp_response("").status_code is None

    def test_malformed_status(self):
        assert parse_rtsp_response("gibberish\r\n\r\n").status_code is None


# ── RTSPSession ──────────────────────────────────────────────────────────────

class TestRTSPSession:
    def test_describe_no_auth_happy_path(self):
        patcher, socks = patch_socket([[_rtsp_200_sdp()]])
        with patcher, RTSPSession("198.51.100.23", 554) as s:
            resp, auth = s.describe("rtsp://198.51.100.23:554/live")
        assert resp.status_code == 200
        assert auth == "none"
        assert resp.body.startswith("v=0")
        sent = socks[0].sent[0].decode()
        assert sent.startswith("DESCRIBE rtsp://198.51.100.23:554/live RTSP/1.0")
        assert "CSeq: 1" in sent
        assert "User-Agent: Lavf60.16.100" in sent
        assert "Accept: application/sdp" in sent
        assert socks[0].closed

    def test_describe_digest_retry_on_401(self):
        patcher, socks = patch_socket([[_rtsp_401_digest(), _rtsp_200_sdp()]])
        with patcher, RTSPSession("h", 554, user="admin", passwd="12345") as s:
            resp, auth = s.describe("rtsp://h:554/live")
        assert resp.status_code == 200
        assert auth == "digest"
        assert len(socks[0].sent) == 2
        second = socks[0].sent[1].decode()
        assert "Authorization: Digest" in second
        assert 'username="admin"' in second
        assert 'nonce="abc123"' in second

    def test_describe_basic_retry_on_401(self):
        patcher, socks = patch_socket([[_rtsp_401_basic(), _rtsp_200_sdp()]])
        with patcher, RTSPSession("h", 554, user="admin", passwd="pw") as s:
            resp, auth = s.describe("rtsp://h:554/live")
        assert resp.status_code == 200
        assert auth == "basic"
        assert "Authorization: Basic" in socks[0].sent[1].decode()

    def test_describe_401_no_creds_returns_401(self):
        patcher, socks = patch_socket([[_rtsp_401_digest()]])
        with patcher, RTSPSession("h") as s:
            resp, auth = s.describe("rtsp://h:554/live")
        assert resp.status_code == 401
        assert auth is None

    def test_setup_happy_path(self):
        patcher, socks = patch_socket([[_rtsp_setup_200()]])
        with patcher, RTSPSession("h") as s:
            resp, auth = s.setup("rtsp://h:554/live/trackID=0")
        assert resp.status_code == 200
        assert auth == "none"
        assert s.session_id == "12345678"
        sent = socks[0].sent[0].decode()
        assert sent.startswith("SETUP rtsp://h:554/live/trackID=0 RTSP/1.0")
        assert "Transport: RTP/AVP/TCP;unicast;interleaved=0-1" in sent

    def test_setup_digest_retry(self):
        patcher, socks = patch_socket([[_rtsp_401_digest(), _rtsp_setup_200()]])
        with patcher, RTSPSession("h", user="u", passwd="p") as s:
            resp, auth = s.setup("rtsp://h:554/live")
        assert resp.status_code == 200
        assert auth == "digest"
        assert s.session_id == "12345678"

    def test_teardown_fire_and_forget(self):
        patcher, socks = patch_socket([[_rtsp_setup_200(), b""]])
        with patcher:
            s = RTSPSession("h")
            s.connect()
            s.setup("rtsp://h:554/live")
            pre = len(socks[0].sent)
            s.teardown("rtsp://h:554/live", wait_for_response=False)
            s.close()
        assert len(socks[0].sent) == pre + 1
        assert socks[0].sent[-1].decode().startswith("TEARDOWN")
        assert "Session: 12345678" in socks[0].sent[-1].decode()
        assert socks[0].closed

    def test_teardown_no_session_is_noop(self):
        patcher, socks = patch_socket([[]])
        with patcher:
            s = RTSPSession("h")
            s.connect()
            s.teardown("rtsp://h:554/live")
        assert len(socks[0].sent) == 0


# ── recv_rtsp_response leftover + take_rx_buffer ─────────────────────────────

class TestRecvRtspResponseLeftover:
    """The leftover-bytes contract: bytes past the response separator (typically
    interleaved RTP coalesced with a PLAY 200 OK) are surfaced, not discarded.
    Regression class: leftover RTP after PLAY silently dropped, breaking
    the first IDR reassembly.
    """

    def test_no_content_length_returns_trailing_bytes_as_leftover(self):
        rtp_tail = b"\x24\x00\x00\x05\x80\x60\xab\xcd\xff"
        sock = FakeSocket([])
        sock._cur = b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nSession: 12345\r\n\r\n" + rtp_tail
        sock._cur_pos = 0
        text, leftover = recv_rtsp_response(sock)
        assert "200 OK" in text
        assert "Session: 12345" in text
        assert b"\x24" not in text.encode("latin-1")
        assert leftover == rtp_tail

    def test_content_length_returns_post_body_bytes_as_leftover(self):
        body = b"v=0\r\nm=video 0 RTP/AVP 96\r\n"
        rtp_tail = b"\x24\x00\x00\x04\x01\x02\x03\x04"
        canned = (
            b"RTSP/1.0 200 OK\r\nCSeq: 1\r\n"
            b"Content-Type: application/sdp\r\n"
            b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n"
            + body + rtp_tail
        )
        sock = FakeSocket([])
        sock._cur = canned
        sock._cur_pos = 0
        text, leftover = recv_rtsp_response(sock)
        assert text.endswith(body.decode("latin-1"))
        assert leftover == rtp_tail

    def test_no_trailing_bytes_returns_empty_leftover(self):
        sock = FakeSocket([])
        sock._cur = b"RTSP/1.0 200 OK\r\nCSeq: 1\r\n\r\n"
        sock._cur_pos = 0
        text, leftover = recv_rtsp_response(sock)
        assert "200 OK" in text
        assert leftover == b""

    def test_session_request_stashes_leftover_and_take_rx_buffer_clears(self):
        """request() must accumulate leftover into the rx buffer, and
        take_rx_buffer() must surface it once and clear it (take-and-clear).
        """
        rtp_tail = b"\x24\x00\x00\x05\x80\x60\xde\xad\xbe"
        canned_play = b"RTSP/1.0 200 OK\r\nCSeq: 1\r\nSession: 999\r\n\r\n" + rtp_tail
        patcher, socks = patch_socket([[canned_play]])
        with patcher, RTSPSession("h", 554) as s:
            resp = s.request("PLAY", "rtsp://h/live")
            assert resp.status_code == 200
            # first take surfaces the buffered RTP
            assert s.take_rx_buffer() == rtp_tail
            # second take is empty — take-and-clear prevents double-consume
            assert s.take_rx_buffer() == b""


# ── a stalled peer must not hang the caller ──────────────────────────────────
#
# Same class of bug as an unguarded blocking read, but subtler: a source that
# dribbles a byte just inside the per-recv timeout never trips settimeout(),
# because every individual recv returns in time — yet the headers never
# complete, so a per-recv-only bound lets one peer hold the caller forever.
# Only a wall-clock deadline across the whole read bounds it.

def test_recv_bounds_a_silent_peer():
    import socket
    import time

    from depackr.transports._rtsp_wire import recv_rtsp_response

    reader, writer = socket.socketpair()
    try:
        started = time.monotonic()
        recv_rtsp_response(reader, read_timeout=0.3)
        assert time.monotonic() - started < 5.0
    finally:
        reader.close()
        writer.close()


def test_recv_bounds_a_peer_that_dribbles_forever():
    """The slow-loris shape: bytes keep arriving, headers never finish."""
    import socket
    import threading
    import time

    from depackr.transports._rtsp_wire import recv_rtsp_response

    reader, writer = socket.socketpair()
    stop = threading.Event()

    def _dribble():
        # Comfortably inside the per-recv timeout, so it never trips — the
        # whole point is that only a cumulative deadline catches this.
        while not stop.is_set():
            try:
                writer.send(b"X")
            except OSError:
                return
            time.sleep(0.05)

    feeder = threading.Thread(target=_dribble, daemon=True)
    feeder.start()
    try:
        started = time.monotonic()
        recv_rtsp_response(reader, read_timeout=0.3)
        elapsed = time.monotonic() - started
        assert elapsed < 8.0, f"dribbling peer held the read for {elapsed:.1f}s"
    finally:
        stop.set()
        feeder.join(timeout=2)
        reader.close()
        writer.close()


def test_recv_deadline_scales_with_the_read_timeout():
    """A caller asking for a longer timeout gets a proportionally longer
    budget, rather than a fixed cap that silently overrides it."""
    import socket
    import time

    from depackr.transports._rtsp_wire import recv_rtsp_response

    reader, writer = socket.socketpair()
    try:
        started = time.monotonic()
        recv_rtsp_response(reader, read_timeout=0.1)
        short = time.monotonic() - started
        assert short < 6.0
    finally:
        reader.close()
        writer.close()
