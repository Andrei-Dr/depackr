"""`validate_whep_stream` / `clip_whep_stream` against a real WHEP server.

The server is local and built out of aiortc — an HTTP endpoint that accepts an
SDP offer, answers it with a video track, and hands back `201` + `Location` +
the answer, exactly as RFC 9725 says. So this is not a mock: real ICE, real
DTLS, real SRTP, real H.264 RTP arriving over loopback, depacketized by our own
code. No external binaries and no network.

What it cannot cover is H.265, because aiortc has no H.265 *encoder* and so
cannot play the sending half. That row is proven against MediaMTX on the wire
instead — which is the point of §15a's "no upstream precedent" caveat, not a
gap in this file.
"""
from __future__ import annotations

import asyncio
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("aiortc")
pytest.importorskip("av")

import depackr
from depackr.transports._whep_loop import LoopThread
from depackr.transports.whep import (
    _negotiated_codecs,
    clip_whep_stream,
    validate_whep_stream,
)

# ── The real MediaMTX 1.20.0 answer, kept verbatim as a fixture ──────────────
MEDIAMTX_H265_ANSWER = (
    "v=0\r\n"
    "o=- 0 0 IN IP4 0.0.0.0\r\n"
    "s=-\r\n"
    "t=0 0\r\n"
    "m=video 0 UDP/TLS/RTP/SAVPF 96\r\n"
    "c=IN IP4 0.0.0.0\r\n"
    "a=rtpmap:96 H265/90000\r\n"
    "a=sendonly\r\n"
    "a=mid:0\r\n"
)


# Broadcast Box / Pion: same codec at two payload types, one per H.264
# profile, and the media is not necessarily on the first.
PION_H264_ANSWER = (
    "v=0\r\n"
    "o=- 0 0 IN IP4 0.0.0.0\r\n"
    "s=-\r\n"
    "t=0 0\r\n"
    "m=video 0 UDP/TLS/RTP/SAVPF 99 101 103\r\n"
    "c=IN IP4 0.0.0.0\r\n"
    "a=rtpmap:99 H264/90000\r\n"
    "a=fmtp:99 level-asymmetry-allowed=1;packetization-mode=1;"
    "profile-level-id=42001f\r\n"
    "a=rtpmap:101 H264/90000\r\n"
    "a=fmtp:101 level-asymmetry-allowed=1;packetization-mode=1;"
    "profile-level-id=42e01f\r\n"
    "a=rtpmap:103 H265/90000\r\n"
    "a=sendonly\r\n"
    "a=mid:0\r\n"
)


def test_the_negotiated_codec_comes_from_the_real_answer():
    """Server-assigned, so read back rather than assumed."""
    _, candidates = _negotiated_codecs(MEDIAMTX_H265_ANSWER)

    assert candidates == {96: "hevc"}


def test_a_renumbered_payload_type_is_honored():
    answer = MEDIAMTX_H265_ANSWER.replace("SAVPF 96", "SAVPF 108") \
                                 .replace("rtpmap:96", "rtpmap:108")
    _, candidates = _negotiated_codecs(answer)

    assert candidates == {108: "hevc"}


def test_an_unreadable_codec_is_not_offered_as_a_candidate():
    """H.263 is the stand-in: a real RTP video codec depackr cannot read.

    Third occupant of this role, and the rotation is the point. VP8 held it
    until VP8 became readable; AV1 replaced it and lasted exactly one phase
    before AV1 became readable too. Each time the test went red the moment its
    stand-in shipped — which is the guard working, not failing, because a test
    whose "unreadable" codec quietly became readable would otherwise pass on
    the absence of a `SDP_TO_PYAV` row rather than on the filter doing its job.

    H.263 should outlast the others: it is genuinely out of scope rather than
    merely not-yet-done, so nothing on the roadmap makes it readable. If that
    ever changes, swap it again and leave this note.
    """
    answer = MEDIAMTX_H265_ANSWER.replace("H265/90000", "H263/90000")
    _, candidates = _negotiated_codecs(answer)

    assert candidates == {}


def test_every_readable_payload_type_in_a_pion_answer_is_a_candidate():
    """The Broadcast Box shape, and the bug it caused.

    Pion lists H.264 twice — one payload type per profile — plus H.265, then
    transmits on whichever profile matches its publisher. Taking the m-line's
    first entry bound depackr to 99 while the media was on 101: 4MB of RTP,
    zero access units, and a payload type reported faithfully and uselessly.
    All three are candidates now; traffic picks.
    """
    _, candidates = _negotiated_codecs(PION_H264_ANSWER)

    assert candidates == {99: "h264", 101: "h264", 103: "hevc"}


def test_a_bad_url_never_opens_a_connection():
    result = validate_whep_stream("https://media.example/whep")

    assert result.ok is False
    assert result.transport == "whep"
    assert "url_parse" in result.error


# ── A local WHEP server ──────────────────────────────────────────────────────

def _prepend_decoy_pt(answer_sdp: str) -> tuple[str, int]:
    """Advertise a second H.264 payload type ahead of the real one.

    Reproduces the Pion shape without needing Pion: the answer lists the same
    codec twice, one entry per profile, and the first of them never carries a
    packet. The decoy has to be a payload type the server did *not* select —
    picking one blind collides with the real choice and proves nothing.
    """
    real_pt = None
    for line in answer_sdp.split("\r\n"):
        if line.startswith("m=video "):
            real_pt = int(line.split("SAVPF ", 1)[1].split()[0])
            break
    assert real_pt is not None, answer_sdp
    # Our offer carries H.264 at two payload types; the decoy is the other.
    decoy = 101 if real_pt != 101 else 99

    out = []
    injected = False
    for line in answer_sdp.split("\r\n"):
        if line.startswith("m=video "):
            head, _, pts = line.partition("SAVPF ")
            out.append(f"{head}SAVPF {decoy} {pts}")
            continue
        out.append(line)
        if line.startswith("a=rtpmap:") and not injected:
            out.append(f"a=rtpmap:{decoy} H264/90000")
            out.append(f"a=fmtp:{decoy} level-asymmetry-allowed=1;"
                       f"packetization-mode=1;profile-level-id=42001f")
            injected = True
    return "\r\n".join(out), decoy


class WhepServer:
    """A minimal RFC 9725 endpoint backed by aiortc, on loopback.

    H.264 only, by codec preference — which also mirrors the external
    implementations depackr will meet first.
    """

    def __init__(self, decoy_first_pt: bool = False):
        # When set, the answer advertises a second H.264 payload type
        # *first* while the server keeps transmitting on the one it really
        # negotiated — the Broadcast Box / Pion shape, where the m-line's
        # first entry carries nothing.
        self._decoy_first_pt = decoy_first_pt
        self.decoy_pt: int | None = None
        self._loop = LoopThread()
        self._sessions: dict[str, object] = {}
        self.offers_seen: list[str] = []
        server_self = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                offer = self.rfile.read(length).decode()
                server_self.offers_seen.append(offer)
                try:
                    answer, session_id = server_self._answer(offer)
                except Exception as e:                       # pragma: no cover
                    self.send_response(500)
                    body = str(e).encode()
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                payload = answer.encode()
                self.send_response(201)
                self.send_header("Content-Type", "application/sdp")
                # Relative, exactly as MediaMTX answers.
                self.send_header("Location", f"/session/{session_id}")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_DELETE(self):
                session_id = self.path.rsplit("/", 1)[-1]
                server_self._close(session_id)
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._http.serve_forever,
                                        daemon=True)
        self._thread.start()
        host, port = self._http.server_address[:2]
        self.url = f"whep+http://{host}:{port}/live/whep"

    def _answer(self, offer_sdp: str) -> tuple[str, str]:
        import av
        from aiortc import (
            RTCConfiguration,
            RTCPeerConnection,
            RTCSessionDescription,
        )
        from aiortc.mediastreams import VideoStreamTrack
        from aiortc.rtcrtpsender import RTCRtpSender

        class _Bars(VideoStreamTrack):
            async def recv(self):
                pts, tb = await self.next_timestamp()
                frame = av.VideoFrame(320, 240, "yuv420p")
                for plane in frame.planes:
                    plane.update(bytes(plane.buffer_size))
                frame.pts, frame.time_base = pts, tb
                return frame

        async def negotiate():
            pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
            pc.addTrack(_Bars())
            # H.264 only: aiortc has no H.265 encoder, and a server that
            # speaks one codec is the realistic external case anyway.
            h264 = [c for c in RTCRtpSender.getCapabilities("video").codecs
                    if c.mimeType == "video/H264"]
            for transceiver in pc.getTransceivers():
                transceiver.setCodecPreferences(h264)
            await pc.setRemoteDescription(
                RTCSessionDescription(offer_sdp, "offer"))
            await pc.setLocalDescription(await pc.createAnswer())
            return pc, pc.localDescription.sdp

        pc, answer = self._loop.run(negotiate(), timeout=30)
        if self._decoy_first_pt:
            answer, self.decoy_pt = _prepend_decoy_pt(answer)
        session_id = str(uuid.uuid4())
        self._sessions[session_id] = pc
        return answer, session_id

    def _close(self, session_id: str) -> None:
        pc = self._sessions.pop(session_id, None)
        if pc is not None:
            try:
                self._loop.run(pc.close(), timeout=10)
            except Exception:
                pass

    def close(self) -> None:
        for session_id in list(self._sessions):
            self._close(session_id)
        self._http.shutdown()
        self._http.server_close()
        self._thread.join(timeout=5)
        self._loop.close()


@pytest.fixture
def whep_server():
    server = WhepServer()
    try:
        yield server
    finally:
        server.close()


def test_validate_reports_media_flowing(whep_server):
    """End to end: offer, answer, ICE, DTLS, SRTP, RTP, our depacketizer."""
    result = validate_whep_stream(whep_server.url, read_timeout=3.0)

    assert result.ok is True, result.error
    assert result.transport == "whep"
    assert result.whep.http_status == 201
    assert result.whep.codec == "H264"
    assert result.whep.payload_type is not None
    assert result.error is None


def test_the_offer_carries_the_constraint(whep_server):
    """What we send is what §15b decided: every codec in scope, both H.264
    profiles, and H.265 advertised even though this server will not take it."""
    validate_whep_stream(whep_server.url, read_timeout=2.0)

    offer = whep_server.offers_seen[0]
    assert "H264" in offer
    assert "H265" in offer
    assert "VP8" in offer
    assert "rtx" not in offer, "an out-of-scope codec reached the wire"


def test_the_relative_location_is_resolved_to_the_server(whep_server):
    result = validate_whep_stream(whep_server.url, read_timeout=2.0)

    assert result.whep.resource is not None
    assert result.whep.resource.startswith("http://127.0.0.1:")
    assert "/session/" in result.whep.resource


def test_the_session_is_deleted_on_the_way_out(whep_server):
    validate_whep_stream(whep_server.url, read_timeout=2.0)

    assert whep_server._sessions == {}, "session left open on the server"


def test_capture_produces_a_frame(whep_server):
    result = validate_whep_stream(whep_server.url, read_timeout=6.0,
                                  do_capture=True)

    assert result.ok is True, result.error
    assert result.capture is not None and result.capture.success, \
        result.capture.error if result.capture else "no capture"
    assert result.capture.width == 320
    assert result.capture.height == 240
    assert result.rtp is not None, "depackr's own counters must be populated"


def test_clip_writes_a_playable_file(whep_server, tmp_path):
    out = tmp_path / "clip.mp4"
    result = clip_whep_stream(whep_server.url, str(out), seconds=1.0,
                              read_timeout=6.0)

    assert result.success is True, result.error
    assert out.exists() and out.stat().st_size > 0
    assert result.frames > 1, "a clip of one frame is a snapshot"


def test_the_scheme_dispatch_reaches_it(whep_server):
    result = depackr.validate(whep_server.url, read_timeout=2.0)

    assert result.ok is True, result.error


def test_the_cli_validates_a_whep_url(whep_server, capsys):
    """`depackr validate whep://…` dispatches and reports the WHEP detail.

    The CLI routes on scheme, so it needed no new subcommand — but it printed
    only RTSP detail, so a WHEP validation reported nothing about the
    negotiation it had just completed.
    """
    from depackr.cli.main import main

    exit_code = main(["validate", whep_server.url, "--read-timeout", "3"])
    out = capsys.readouterr().out

    assert exit_code == 0, out
    assert "ok:       True" in out
    assert "codec:    H264" in out, out
    assert "post:     201" in out, out


def test_the_cli_passes_a_bearer_token_through(whep_server):
    """Hosted WHEP services and Broadcast Box authenticate with a token, so a
    CLI that cannot send one cannot reach them."""
    from depackr.cli.main import main

    seen = {}

    class Auth(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            seen["authorization"] = self.headers.get("Authorization")
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()

    http = ThreadingHTTPServer(("127.0.0.1", 0), Auth)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    host, port = http.server_address[:2]
    try:
        main(["validate", f"whep+http://{host}:{port}/live/whep",
              "--token", "streamkey123"])
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)

    assert seen["authorization"] == "Bearer streamkey123"


def test_the_token_is_not_forced_on_transports_without_one(capsys):
    """rtsp:// has no bearer concept. Passing the flag anyway must not turn a
    scheme mismatch into a TypeError from inside the dispatch."""
    from depackr.cli.main import main

    main(["validate", "rtsp://198.51.100.23:554/live",
          "--connect-timeout", "0.2", "--read-timeout", "0.2"])
    out = capsys.readouterr().out

    assert "ok:       False" in out
    assert "TypeError" not in out


def test_the_cli_clips_a_whep_url(whep_server, tmp_path):
    from depackr.cli.main import main

    out = tmp_path / "cli.mp4"
    exit_code = main(["clip", whep_server.url, str(out),
                      "--seconds", "1", "--read-timeout", "6"])

    assert exit_code == 0
    assert out.exists() and out.stat().st_size > 0


def test_a_refusing_endpoint_reports_its_status():
    """A server that answers but not with 201."""
    class Refuse(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = json.dumps({"error": "no such stream"}).encode()
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    http = ThreadingHTTPServer(("127.0.0.1", 0), Refuse)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    host, port = http.server_address[:2]
    try:
        result = validate_whep_stream(f"whep+http://{host}:{port}/nope")
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)

    assert result.ok is False
    assert result.whep.http_status == 404
    assert result.error == "whep_post_404"


def test_an_unreachable_endpoint_fails_without_hanging():
    result = validate_whep_stream("whep+http://127.0.0.1:1/whep", timeout=2.0)

    assert result.ok is False
    assert result.error
    assert result.elapsed_ms < 20_000


def test_no_event_loop_threads_are_left_behind(whep_server):
    """Every session owns a loop thread; leaking one per capture would be a
    slow death in a process that validates many streams."""
    before = {t.name for t in threading.enumerate()
              if t.name == "depackr-whep-loop"}
    for _ in range(3):
        validate_whep_stream(whep_server.url, read_timeout=1.0)

    lingering = [t for t in threading.enumerate()
                 if t.name == "depackr-whep-loop" and t.is_alive()]
    assert len(lingering) <= len(before), \
        f"{len(lingering)} loop threads still alive after 3 captures"


def test_it_runs_from_inside_a_callers_event_loop(whep_server):
    """§13's reentrancy hazard, end to end rather than on the primitive."""
    async def caller():
        return await asyncio.get_running_loop().run_in_executor(
            None, lambda: validate_whep_stream(whep_server.url,
                                               read_timeout=2.0))

    result = asyncio.run(caller())

    assert result.ok is True, result.error


def test_media_on_a_later_payload_type_is_still_captured():
    """The Broadcast Box regression, end to end.

    The answer advertises a decoy H.264 payload type first; the server
    transmits on the one it actually negotiated. Binding by SDP order gave
    zero access units off megabytes of RTP. Traffic decides now.
    """
    server = WhepServer(decoy_first_pt=True)
    try:
        result = validate_whep_stream(server.url, read_timeout=6.0,
                                      do_capture=True)
    finally:
        server.close()

    assert result.ok is True, result.error
    assert result.capture is not None and result.capture.success, \
        result.capture.error if result.capture else "no capture"
    assert result.whep.payload_type != server.decoy_pt, (
        f"bound to decoy pt {server.decoy_pt}, which never carries a packet"
    )
    assert result.whep.tracks_seen, "no per-track diagnostics recorded"


def test_a_silent_session_reports_which_tracks_did_arrive():
    """"Sent nothing" and "sent a track we did not select" are different
    faults; without the breakdown they are the same empty result."""
    server = WhepServer(decoy_first_pt=True)
    try:
        result = validate_whep_stream(server.url, read_timeout=2.0)
    finally:
        server.close()

    assert result.ok is True
    assert isinstance(result.whep.tracks_seen, dict)
