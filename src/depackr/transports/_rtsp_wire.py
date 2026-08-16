# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""RTSP wire mechanics: response parsing + the stateful RTSPSession.

RTSP-specific (this is the one transport-coupled layer). The RTP payload it
surfaces after PLAY is fed to the shared depacketize core.
"""
from __future__ import annotations

import re
import socket
import time
from dataclasses import dataclass, field
from typing import Self

from ..constants import (
    CRLF,
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_READ_TIMEOUT,
    DEFAULT_TRANSPORT,
    DEFAULT_USER_AGENT,
)
from ..net.auth import build_basic_auth, build_digest_auth, parse_digest_challenge


@dataclass
class RtspResponse:
    """Parsed RTSP response. Use .raw for debugging, structured fields otherwise."""
    status_code: int | None
    status_text: str = ""
    version: str = ""
    headers: dict[str, str] = field(default_factory=dict)  # lowercased keys
    body: str = ""
    raw: str = ""

    def header(self, name: str) -> str | None:
        """Case-insensitive header lookup."""
        return self.headers.get(name.lower())

    @property
    def is_success(self) -> bool:
        return self.status_code == 200

    @property
    def is_auth_required(self) -> bool:
        return self.status_code == 401


_STATUS_LINE_RE = re.compile(r"^RTSP/(\d+\.\d+)\s+(\d+)\s*(.*?)(?:\r?\n|$)")


def parse_rtsp_response(raw: str) -> RtspResponse:
    """Parse a raw RTSP response string into an RtspResponse.

    Tolerates both \\r\\n and \\n line endings (some servers are sloppy).
    Returns an RtspResponse with status_code=None if the status line can't
    be parsed (caller can check this for hard failures).
    """
    out = RtspResponse(status_code=None, raw=raw)
    if not raw:
        return out

    # Split headers from body (try \r\n\r\n first, fall back to \n\n)
    sep_idx = raw.find("\r\n\r\n")
    if sep_idx == -1:
        sep_idx = raw.find("\n\n")
        sep_len = 2
    else:
        sep_len = 4
    if sep_idx == -1:
        header_block = raw
        out.body = ""
    else:
        header_block = raw[:sep_idx]
        out.body = raw[sep_idx + sep_len:]

    # Status line
    m = _STATUS_LINE_RE.match(header_block)
    if m:
        out.version = m.group(1)
        out.status_code = int(m.group(2))
        out.status_text = m.group(3).rstrip()
        header_lines = header_block[m.end():].splitlines()
    else:
        header_lines = header_block.splitlines()

    # Header parsing — case-insensitive keys. Tolerant of leading whitespace
    # and multi-line values (uncommon in RTSP but RFC 2326 allows).
    for line in header_lines:
        line = line.rstrip()
        if not line:
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            out.headers[k.strip().lower()] = v.strip()

    return out


def recv_rtsp_response(sock: socket.socket, read_timeout: float = DEFAULT_READ_TIMEOUT,
                        max_bytes: int = 65536) -> tuple[str, bytes]:
    """Read one RTSP response from a connected socket.

    Loops: reads until \\r\\n\\r\\n seen, then reads exactly Content-Length more
    bytes of body (if CL header present). Without CL, returns what we have.

    Returns a two-tuple ``(text, leftover)``:

      - ``text``     — the fully-formed RTSP response (headers + body) as a
                       latin-1 string.
      - ``leftover`` — bytes the kernel handed us that lie BEYOND the parsed
                       response. Critical for streaming methods (PLAY) where
                       the server begins sending interleaved RTP ``$``-frames
                       immediately after the response headers; if those bytes
                       ride along in the same TCP segment as the headers, a
                       greedy recv would consume them. If those bytes are
                       silently discarded, capture starts reading mid-RTP-payload,
                       which collapses FU-A reassembly across the entire IDR
                       access unit (no start bit seen → every fragment orphaned).
                       RTSPSession.request() stashes this buffer on the session;
                       the validation path drains it before its first read.
                       Bug class: leftover RTP silently dropped

    Args:
        sock: Connected socket with at least a pending response.
        read_timeout: Per-recv timeout seconds.
        max_bytes: Safety cap to prevent runaway reads on malicious/misbehaving
                   servers (default 64KB — well above typical SDP sizes).

    Returns:
        (decoded response string, leftover bytes after the response).
    """
    buf = b""
    # Wall-clock deadline for the whole response read, not just per-recv. A
    # slow-loris source that dribbles one byte just under the per-recv timeout
    # never trips settimeout() — each recv returns in time — yet never completes
    # the headers, so a per-recv-only bound lets a single stalled camera hang
    # caller indefinitely. The deadline caps the
    # total wait; each recv's socket timeout is shrunk to the remaining budget
    # so a mid-recv stall trips too. Budget scales with read_timeout.
    deadline = time.monotonic() + max(read_timeout * 3, read_timeout + 5.0)

    def _remaining() -> float:
        return deadline - time.monotonic()

    # Phase 1: read headers to \r\n\r\n (or \n\n)
    while b"\r\n\r\n" not in buf and b"\n\n" not in buf:
        rem = _remaining()
        if rem <= 0:
            return buf.decode("latin-1", "replace"), b""
        sock.settimeout(min(read_timeout, rem))
        try:
            chunk = sock.recv(4096)
        except TimeoutError:
            # Partial response — no clean separator means no clean leftover.
            return buf.decode("latin-1", "replace"), b""
        if not chunk:
            break
        buf += chunk
        if len(buf) >= max_bytes:
            break

    # Find header/body boundary
    sep_idx = buf.find(b"\r\n\r\n")
    sep_len = 4
    if sep_idx == -1:
        sep_idx = buf.find(b"\n\n")
        sep_len = 2
    if sep_idx == -1:
        return buf.decode("latin-1", "replace"), b""

    headers = buf[:sep_idx]
    after_sep = buf[sep_idx + sep_len:]

    # Phase 2: if Content-Length present, read exactly that many body bytes,
    # then split off any trailing leftover. Without Content-Length, the body
    # is empty by definition (RTSP responses with no CL have no body) and
    # everything after the separator is leftover RTP/streaming data.
    m = re.search(rb"(?im)^Content-Length:\s*(\d+)", headers)
    if m:
        need = int(m.group(1))
        while len(after_sep) < need and len(buf) < max_bytes:
            rem = _remaining()
            if rem <= 0:
                break
            sock.settimeout(min(read_timeout, rem))
            try:
                chunk = sock.recv(min(4096, need - len(after_sep)))
            except TimeoutError:
                break
            if not chunk:
                break
            after_sep += chunk
            buf += chunk
        body = after_sep[:need]
        leftover = after_sep[need:]
    else:
        body = b""
        leftover = after_sep

    return (headers + b"\r\n\r\n" + body).decode("latin-1", "replace"), leftover


class RTSPSession:
    """Single-connection RTSP session with CSeq tracking and auth state.

    Use this when you need multiple requests on the same socket — e.g. the
    same-socket digest pattern (bare DESCRIBE → 401 → DESCRIBE+auth on same
    socket, where the nonce from the 401 is valid ONLY on that connection).

    For one-shot DESCRIBE+SETUP probes, prefer validate_rtsp_stream() which
    wraps this class.

    Usage:
        with RTSPSession("198.51.100.23", 554, user="admin", passwd="123456") as s:
            resp = s.describe("/live")
            if resp.is_success:
                resp = s.setup("/live")
                s.teardown("/live")  # fire-and-forget

    Attributes:
        cseq: Monotonically-incrementing request counter (starts at 1).
        session_id: SETUP-established RTSP Session header value, if any.
        last_realm, last_nonce: Cached from most recent Digest challenge.
    """

    def __init__(self, host: str, port: int = 554,
                 user: str | None = None, passwd: str | None = None,
                 timeout: float = DEFAULT_CONNECT_TIMEOUT,
                 read_timeout: float = DEFAULT_READ_TIMEOUT,
                 user_agent: str = DEFAULT_USER_AGENT):
        self.host = host
        self.port = port
        self.user = user
        self.passwd = passwd
        self.timeout = timeout
        self.read_timeout = read_timeout
        self.user_agent = user_agent
        self.sock: socket.socket | None = None
        self.cseq = 0
        self.session_id: str | None = None
        self.last_realm: str | None = None
        self.last_nonce: str | None = None
        # Leftover bytes captured by recv_rtsp_response that lie BEYOND the
        # parsed response — populated whenever a streaming response (PLAY)
        # was delivered in the same TCP segment as the first interleaved RTP
        # `$`-frames. The capture path drains this via take_rx_buffer() before
        # reading from the socket so the depacketizer never starts mid-payload.
        # Stays b"" for non-streaming responses (DESCRIBE/SETUP/OPTIONS/TEARDOWN
        # have nothing to follow them, so the kernel buffer is clean).
        self._rx_buf: bytes = b""

    def __enter__(self) -> Self:
        self.connect()
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def connect(self) -> None:
        """Open the TCP socket. Raises socket.timeout / OSError on failure."""
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)

    def close(self) -> None:
        """Close the socket, ignoring errors. Resets session state."""
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None

    def take_rx_buffer(self) -> bytes:
        """Take ownership of leftover post-response RTP bytes, clearing the slot.

        After a streaming response (PLAY), the server may coalesce its 200 OK
        with the first interleaved RTP ``$``-frames in one TCP segment;
        recv_rtsp_response stashes those trailing bytes here. The capture path
        calls this exactly once to seed its first read window, then reads more
        from the socket. Take-and-clear semantics prevent double-consumption on
        a subsequent request on the same session.

        Returns the buffered bytes (possibly b"") and resets the slot to b"".
        """
        buf = self._rx_buf
        self._rx_buf = b""
        return buf

    def _build_request(self, method: str, uri: str,
                       extras: dict[str, str] | None = None) -> bytes:
        self.cseq += 1
        lines = [f"{method} {uri} RTSP/1.0", f"CSeq: {self.cseq}",
                 f"User-Agent: {self.user_agent}"]
        if extras:
            for k, v in extras.items():
                lines.append(f"{k}: {v}")
        return (CRLF.join(lines) + CRLF + CRLF).encode()

    def request(self, method: str, uri: str,
                extras: dict[str, str] | None = None) -> RtspResponse:
        """Send one request, receive full response, parse and return."""
        if self.sock is None:
            raise RuntimeError("RTSPSession not connected; call connect() first")
        self.sock.sendall(self._build_request(method, uri, extras))
        raw, leftover = recv_rtsp_response(self.sock, self.read_timeout)
        # Append any post-response bytes onto the session prebuf rather than
        # discarding them. Concatenation (not replacement) handles the rare
        # case of multiple back-to-back streaming requests on one socket
        # before the capture path drains the buffer.
        if leftover:
            self._rx_buf += leftover
        resp = parse_rtsp_response(raw)
        # Update cached auth state from challenges
        www = resp.header("www-authenticate")
        if www:
            challenge = parse_digest_challenge(www)
            if challenge.get("nonce"):
                self.last_realm = challenge.get("realm")
                self.last_nonce = challenge.get("nonce")
        return resp

    def _auth_for(self, method: str, uri: str,
                  mode: str | None) -> str | None:
        """Build the Authorization header value for the given auth mode.

        mode ∈ {"basic", "digest", None}. Returns None if no creds set or no
        usable auth context (e.g. digest without a cached nonce).
        """
        if not self.user:
            return None
        if mode == "basic":
            return build_basic_auth(self.user, self.passwd or "")
        if mode == "digest":
            if not self.last_nonce:
                return None
            return build_digest_auth(method, uri,
                                     self.last_realm or "", self.last_nonce,
                                     self.user, self.passwd or "")
        return None

    def describe(self, uri: str) -> tuple[RtspResponse, str | None]:
        """Send DESCRIBE with same-socket 401→retry auth flow.

        Returns (response, auth_method_used) where auth_method_used is one of
        "none" / "basic" / "digest" / None (for failure before auth).

        Always same-socket for the retry — that's required for Digest (nonce
        tied to connection).
        """
        resp = self.request("DESCRIBE", uri, extras={"Accept": "application/sdp"})
        if resp.status_code == 200:
            return resp, "none"
        if resp.status_code == 401 and self.user:
            www = resp.header("www-authenticate") or ""
            # Prefer Digest if offered
            if "Digest" in www:
                auth = self._auth_for("DESCRIBE", uri, "digest")
                if auth:
                    resp2 = self.request("DESCRIBE", uri,
                                         extras={"Accept": "application/sdp",
                                                 "Authorization": auth})
                    return resp2, "digest"
            if "Basic" in www or not www:
                auth = self._auth_for("DESCRIBE", uri, "basic")
                if auth:
                    resp2 = self.request("DESCRIBE", uri,
                                         extras={"Accept": "application/sdp",
                                                 "Authorization": auth})
                    return resp2, "basic"
        return resp, None

    def setup(self, uri: str, transport: str = DEFAULT_TRANSPORT
              ) -> tuple[RtspResponse, str | None]:
        """Send SETUP with same-socket 401→retry auth flow.

        Captures the Session header for teardown(). Returns (response,
        auth_method_used) — same convention as describe().

        Once a session exists, its identifier rides on every later SETUP. That
        is what makes a second track *join* the presentation (RFC 2326 §12.37)
        rather than open a session of its own — without it a server either
        refuses the second SETUP or hands back a separate session that the
        single PLAY never starts, and the audio channel stays silent with no
        error anywhere.
        """
        extras = {"Transport": transport}
        if self.session_id:
            extras["Session"] = self.session_id
        resp = self.request("SETUP", uri, extras=extras)
        if resp.status_code == 401 and self.user:
            www = resp.header("www-authenticate") or ""
            if "Digest" in www:
                auth = self._auth_for("SETUP", uri, "digest")
                if auth:
                    resp = self.request("SETUP", uri,
                                        extras={**extras, "Authorization": auth})
                    if resp.status_code == 200:
                        self._capture_session(resp)
                        return resp, "digest"
            elif "Basic" in www or not www:
                auth = self._auth_for("SETUP", uri, "basic")
                if auth:
                    resp = self.request("SETUP", uri,
                                        extras={**extras, "Authorization": auth})
                    if resp.status_code == 200:
                        self._capture_session(resp)
                        return resp, "basic"
            return resp, None
        if resp.status_code == 200:
            self._capture_session(resp)
            return resp, "none"
        return resp, None

    def _capture_session(self, resp: RtspResponse) -> None:
        """Extract Session ID from SETUP response (strips ';timeout=60' etc.)."""
        sid = resp.header("session")
        if sid:
            self.session_id = sid.split(";")[0].strip()

    def teardown(self, uri: str, wait_for_response: bool = False) -> None:
        """Fire-and-forget TEARDOWN. Does NOT read the response by default.

        Kernel flushes the outgoing packet on close; server receives and
        tears down. We don't wait — moves on ~0ms faster.

        Args:
            uri: Same URI used for SETUP (typically the control URL).
            wait_for_response: If True, read and discard response (~read_timeout
                               cost). Default False.
        """
        if self.sock is None or not self.session_id:
            return
        try:
            self.sock.sendall(self._build_request(
                "TEARDOWN", uri, extras={"Session": self.session_id}))
            if wait_for_response:
                recv_rtsp_response(self.sock, self.read_timeout)
        except Exception:
            pass
