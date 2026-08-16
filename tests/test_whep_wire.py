"""The WHEP HTTP exchange, against a real loopback server.

POST an SDP offer, get `201 Created` with a `Location` and the answer in the
body, `DELETE` that location to stop (RFC 9725). No aiortc anywhere near this
— the exchange takes an offer string and returns an answer string, which is
what makes it testable before a peer connection exists.

A real `http.server` rather than a mocked `urlopen`: the interesting failures
here are header-shaped (a relative `Location`, a missing one, a redirect
changing the base) and mocking the client away would test the mock. Loopback
only, same as `test_rtp_wire.py` uses real sockets.
"""
from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from depackr.transports._whep_wire import delete_resource, post_offer

OFFER = "v=0\r\no=- 0 0 IN IP4 0.0.0.0\r\ns=-\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n"
ANSWER = "v=0\r\no=- 1 1 IN IP4 0.0.0.0\r\ns=-\r\nm=video 9 UDP/TLS/RTP/SAVPF 96\r\n"


class _Recorder:
    """What the server saw, so the request itself can be asserted on."""

    def __init__(self):
        self.requests: list[dict] = []


@pytest.fixture
def whep_server():
    """Spawn a scripted WHEP endpoint. `script(handler)` decides the reply."""
    state = {"handle": None, "rec": _Recorder()}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):        # keep the suite quiet
            pass

        def _record(self, method):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length).decode() if length else ""
            state["rec"].requests.append({
                "method": method,
                "path": self.path,
                "body": body,
                "content_type": self.headers.get("Content-Type"),
                "authorization": self.headers.get("Authorization"),
            })

        def do_POST(self):
            self._record("POST")
            state["handle"](self)

        def do_DELETE(self):
            self._record("DELETE")
            state["handle"](self)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]

    def configure(handle):
        state["handle"] = handle
        return f"http://{host}:{port}"

    configure.rec = state["rec"]
    try:
        yield configure
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _reply(handler, status, *, body="", headers=None):
    payload = body.encode()
    handler.send_response(status)
    for key, value in (headers or {}).items():
        handler.send_header(key, value)
    handler.send_header("Content-Length", str(len(payload)))
    handler.end_headers()
    if payload:
        handler.wfile.write(payload)


def test_happy_path_returns_the_answer_and_an_absolute_resource(whep_server):
    base = whep_server(lambda h: _reply(
        h, 201, body=ANSWER,
        headers={"Content-Type": "application/sdp",
                 "Location": "/live/whep/session/abc"}))

    got = post_offer(f"{base}/live/whep", OFFER)

    assert got.status == 201
    assert got.error is None
    assert got.answer_sdp == ANSWER
    assert got.resource_url == f"{base}/live/whep/session/abc"


def test_the_offer_is_posted_as_sdp(whep_server):
    base = whep_server(lambda h: _reply(
        h, 201, body=ANSWER, headers={"Location": "/r/1"}))

    post_offer(f"{base}/live/whep", OFFER)

    sent = whep_server.rec.requests[0]
    assert sent["method"] == "POST"
    assert sent["path"] == "/live/whep"
    assert sent["body"] == OFFER
    assert sent["content_type"] == "application/sdp"
    assert sent["authorization"] is None, "no token was given; none should be sent"


def test_a_token_is_sent_as_bearer(whep_server):
    base = whep_server(lambda h: _reply(
        h, 201, body=ANSWER, headers={"Location": "/r/1"}))

    post_offer(f"{base}/live/whep", OFFER, token="s3cret")

    assert whep_server.rec.requests[0]["authorization"] == "Bearer s3cret"


# ── Location resolution: the classic WHEP client bug ─────────────────────────

def test_a_relative_location_resolves_against_the_endpoint(whep_server):
    """Servers routinely answer with a path, not a URL. Treating it as
    absolute produces a DELETE to a nonexistent host and a leaked session."""
    base = whep_server(lambda h: _reply(
        h, 201, body=ANSWER, headers={"Location": "/sessions/xyz"}))

    got = post_offer(f"{base}/live/whep", OFFER)

    assert got.resource_url == f"{base}/sessions/xyz"


def test_a_document_relative_location_resolves_against_the_path(whep_server):
    """No leading slash: relative to the *directory* of the request URL,
    per RFC 3986 §5.2 — not to the site root."""
    base = whep_server(lambda h: _reply(
        h, 201, body=ANSWER, headers={"Location": "session/xyz"}))

    got = post_offer(f"{base}/live/whep", OFFER)

    assert got.resource_url == f"{base}/live/session/xyz"


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirected_offer_is_refused_rather_than_followed(whep_server, status):
    """An offer must arrive as a POST or not at all.

    urllib will not follow 307/308 for a POST, and for 301/302/303 it follows
    them *as a GET* — which would send no offer, get something that is not an
    SDP answer, and fail later with a status that explains nothing. Neither
    behavior is one to inherit silently, so all 3xx are refused here with the
    redirect target named, which is the actionable part.

    This also settles the resolution base: since no redirect is followed, the
    base for a relative `Location` is always the URL posted to.
    """
    def handle(h):
        if h.path == "/live/whep":
            _reply(h, status, headers={"Location": "/edge/2/whep"})
        else:                                  # pragma: no cover - must not run
            _reply(h, 201, body=ANSWER, headers={"Location": "session/xyz"})

    base = whep_server(handle)
    got = post_offer(f"{base}/live/whep", OFFER)

    assert got.status == status
    assert got.error == f"whep_redirect_{status}"
    assert got.resource_url is None
    assert "/edge/2/whep" in (got.redirect_to or ""), "say where it pointed"
    assert [r["path"] for r in whep_server.rec.requests] == ["/live/whep"], \
        "the offer must not be replayed anywhere, as POST or as GET"


def test_an_absolute_location_is_left_alone(whep_server):
    other = "https://edge.example/sessions/xyz"
    base = whep_server(lambda h: _reply(
        h, 201, body=ANSWER, headers={"Location": other}))

    assert post_offer(f"{base}/live/whep", OFFER).resource_url == other


def test_a_missing_location_is_an_error_not_a_silent_none(whep_server):
    """Without it there is no way to tear the session down. Better to fail
    the setup than to leave the server holding a resource forever."""
    base = whep_server(lambda h: _reply(
        h, 201, body=ANSWER, headers={"Content-Type": "application/sdp"}))

    got = post_offer(f"{base}/live/whep", OFFER)

    assert got.error == "whep_no_location"
    assert got.resource_url is None


# ── Failure shapes ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("status", [400, 401, 404, 500, 503])
def test_a_non_201_reports_its_status(whep_server, status):
    base = whep_server(lambda h: _reply(h, status, body="nope"))

    got = post_offer(f"{base}/live/whep", OFFER)

    assert got.status == status
    assert got.error == f"whep_post_{status}"
    assert got.answer_sdp == ""


def test_a_201_with_no_answer_body_is_an_error(whep_server):
    base = whep_server(lambda h: _reply(h, 201, headers={"Location": "/r/1"}))

    got = post_offer(f"{base}/live/whep", OFFER)

    assert got.error == "whep_empty_answer"


def test_a_connection_refused_surfaces_as_oserror():
    """The caller's transport layer owns socket errors, as it does for RTSP."""
    with pytest.raises(OSError):
        post_offer("http://127.0.0.1:1/live/whep", OFFER, timeout=2.0)


# ── Teardown ─────────────────────────────────────────────────────────────────

def test_delete_targets_the_resource_and_carries_the_token(whep_server):
    base = whep_server(lambda h: _reply(h, 200))

    status = delete_resource(f"{base}/sessions/xyz", token="s3cret")

    assert status == 200
    sent = whep_server.rec.requests[-1]
    assert sent["method"] == "DELETE"
    assert sent["path"] == "/sessions/xyz"
    assert sent["authorization"] == "Bearer s3cret"


@pytest.mark.parametrize("status", [404, 405, 500])
def test_delete_is_best_effort(whep_server, status):
    """Teardown runs on the way out, often after something already went
    wrong. A server that refuses it must not turn a captured clip into a
    failure — mirrors the RTSP teardown, which does not wait for a reply."""
    base = whep_server(lambda h: _reply(h, status))

    assert delete_resource(f"{base}/sessions/xyz") == status


def test_delete_swallows_a_dead_server():
    assert delete_resource("http://127.0.0.1:1/sessions/xyz", timeout=2.0) == 0
