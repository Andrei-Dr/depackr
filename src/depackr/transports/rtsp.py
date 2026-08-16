# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""RTSP transport entrypoints: the DESCRIBE→SETUP→PLAY liveness gate.

``validate_rtsp_stream`` is the canonical, transport-qualified entrypoint.
Siblings (``validate_rtp_stream``, and ``validate_whep_stream`` to come) return
the same shared ``StreamValidation`` and reuse the depacketize/capture
core — this module is the only RTSP-specific validation code.
"""
from __future__ import annotations

import re
import select
import socket
import time
from dataclasses import dataclass

from ..constants import (
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_READ_TIMEOUT,
    DEFAULT_TRANSPORT,
    DEFAULT_USER_AGENT,
)
from ..net.auth import parse_digest_challenge
from ..net.sdp import parse_sdp, resolve_control_url
from ..net.url import build_rtsp_url, parse_rtsp_url
from ._collect import InterleavedCollector
from ._result import RtpDetail, RtspDetail, StreamValidation
from ._rtsp_wire import RtspResponse, RTSPSession


def _play(s: RTSPSession, uri: str,
          user: str | None, passwd: str | None):
    """Send PLAY, retrying once with auth if the server challenges.

    Some servers (D-Link DCS, Uniview) require credentials on every request,
    not just DESCRIBE and SETUP, and may rotate the digest nonce per request.
    """
    extras = {"Session": s.session_id} if s.session_id else {}
    resp = s.request("PLAY", uri, extras=extras or None)
    if resp.status_code != 401 or not (user or passwd):
        return resp

    www = resp.header("www-authenticate") or ""
    auth_hdr = None
    if "Digest" in www:
        challenge = parse_digest_challenge(www)
        if challenge.get("nonce"):
            s.last_nonce = challenge["nonce"]
            s.last_realm = challenge.get("realm", s.last_realm)
        auth_hdr = s._auth_for("PLAY", uri, "digest")
    elif "Basic" in www or not www:
        auth_hdr = s._auth_for("PLAY", uri, "basic")
    if not auth_hdr:
        return resp

    return s.request("PLAY", uri, extras={**extras, "Authorization": auth_hdr})


def validate_rtsp_stream(url: str,
                          fallback_creds: tuple[str, str] | None = None,
                          timeout: float = DEFAULT_CONNECT_TIMEOUT,
                          read_timeout: float = DEFAULT_READ_TIMEOUT,
                          user_agent: str = DEFAULT_USER_AGENT,
                          transport: str = DEFAULT_TRANSPORT,
                          do_capture: bool = False) -> StreamValidation:
    """Canonical RTSP stream validation gate.

    Full pipeline: fresh socket → DESCRIBE (with same-socket 401→auth retry)
    → SETUP → PLAY → verify RTP data arrives → optional frame capture → TEARDOWN.

    Args:
        url: Full rtsp URL (tolerant parser handles unencoded passwords).
        fallback_creds: (user, passwd) to use if URL has no embedded userinfo.
        timeout: TCP connect timeout (seconds).
        read_timeout: Per-recv timeout for PLAY data (seconds).
        user_agent: User-Agent header to send.
        transport: Transport header for SETUP.
        do_capture: If True, capture a JPEG frame via RTP depacketize + PyAV
            decode after PLAY succeeds (requires the [capture] extra). Result
            stored in StreamValidation.capture. Additive — validation outcome
            (ok) is independent of capture success.

    Returns:
        StreamValidation with ok=True only if PLAY delivered RTP data.

    Notes:
        - Catches all socket/parse errors internally; populates .error field.
        - SETUP URL derived from a=control: in SDP, fallback to DESCRIBE URL.
    """
    t0 = time.time()
    try:
        parsed = parse_rtsp_url(url)
    except ValueError as e:
        return StreamValidation(url=url, ok=False, transport="rtsp",
                                error=f"url_parse: {e}",
                                elapsed_ms=int((time.time() - t0) * 1000))

    host = parsed["host"]
    port = parsed["port"]
    path = parsed["path"]
    user = parsed["user"] or (fallback_creds[0] if fallback_creds else None)
    passwd = parsed["passwd"] or (fallback_creds[1] if fallback_creds else None)

    result = StreamValidation(url=url, ok=False, transport="rtsp",
                              host=host, port=port, rtsp=RtspDetail())

    # Describe URI (no userinfo — RTSP Request-URI omits userinfo per RFC 2326)
    describe_uri = f"rtsp://{host}:{port}{path}"

    try:
        with RTSPSession(host, port, user=user, passwd=passwd,
                         timeout=timeout, read_timeout=read_timeout,
                         user_agent=user_agent) as s:
            # One handshake implementation, shared with clip. Note that
            # `describe_retries` is deliberately not offered here — validation
            # reports what the server said, and a retry would make
            # `describe_code` mean "the attempt we stopped on". See backlog L7.
            play = _establish_play(s, describe_uri, transport, user, passwd)
            _apply_handshake(result, play)

            if not play.playing:
                result.error = play.error
                _release(s, play)
                result.elapsed_ms = int((time.time() - t0) * 1000)
                return result

            if do_capture:
                _capture_into(result, s, play, read_timeout)
            else:
                _gate_on_data(result, s, play, read_timeout)

            # TEARDOWN follows PLAY's scope: whichever URL the server accepted
            # for PLAY is the one it recognizes for this session.
            _release(s, play)

    except TimeoutError as e:
        result.error = f"timeout: {e}"
    except OSError as e:
        result.error = f"socket: {type(e).__name__}: {e}"
    except Exception as e:
        result.error = f"{type(e).__name__}: {str(e)[:120]}"

    result.elapsed_ms = int((time.time() - t0) * 1000)
    return result


def discover_rtsp_paths(host: str, candidates: list[tuple[int, str]],
                         fallback_creds: tuple[str, str] | None = None,
                         stop_on_first: bool = True,
                         **kwargs) -> list[StreamValidation]:
    """Try a list of (port, path) candidates until one validates or all fail.

    Use this for vendor-default path discovery on cameras whose SDP didn't
    advertise a usable stream. Opt-in per caller.

    Args:
        host: Target hostname/IP.
        candidates: List of (port, path) tuples to try in order.
        fallback_creds: (user, passwd) to attach to each URL.
        stop_on_first: Return after first successful validation. If False,
                       probe all candidates (expensive but complete).
        **kwargs: Forwarded to validate_rtsp_stream (timeout, user_agent, etc.)

    Returns:
        List of StreamValidation results. All candidates if stop_on_first=False,
        or up-to-and-including first success if stop_on_first=True.
    """
    results: list[StreamValidation] = []
    user, passwd = fallback_creds if fallback_creds else (None, None)
    for port, path in candidates:
        url = build_rtsp_url(host, port, path, user, passwd)
        v = validate_rtsp_stream(url, fallback_creds=None, **kwargs)
        results.append(v)
        if v.ok and stop_on_first:
            break
    return results


#: Interleaved channel pair the audio track is SETUP onto. 0-1 carries video's
#: RTP and RTCP by convention, so a second track takes the next pair.
AUDIO_CHANNEL = 2


def _interleaved_on(transport: str, channel: int) -> str:
    """Re-aim an interleaved Transport header at another channel pair.

    Derived from whatever the caller passed rather than built from a template,
    so a customized Transport keeps its other parameters. A non-interleaved
    transport comes back untouched: there is nothing to renumber, and audio over
    UDP would need its own port pair, which is a different feature.
    """
    return re.sub(r"interleaved=\d+-\d+",
                  f"interleaved={channel}-{channel + 1}", transport)


@dataclass
class _PlaySession:
    """A live RTSP session that has reached PLAY, with its first bytes in hand."""
    sdp: dict
    prebuf: bytes
    play_uri: str
    setup_uri: str
    server: str | None = None
    sdp_bytes: int = 0
    describe_code: int | None = None
    describe_auth: str | None = None
    setup_code: int | None = None
    setup_auth: str | None = None
    session_id: str | None = None
    error: str | None = None
    #: Interleaved channel the audio track was SETUP onto, or ``None`` when
    #: there is no audio track or the server refused it. A refusal is not an
    #: error — the video clip stands either way.
    audio_channel: int | None = None
    audio_setup_code: int | None = None

    @property
    def playing(self) -> bool:
        return self.error is None


#: First backoff before a retried DESCRIBE, doubling per attempt. Long enough
#: for firmware to finish releasing a torn-down session, short enough that a
#: bounded retry does not dominate the call.
_DESCRIBE_RETRY_DELAY = 0.5


def _describe_with_retry(s: RTSPSession, describe_uri: str,
                         retries: int) -> tuple[RtspResponse, str | None]:
    """DESCRIBE, optionally re-asking a 404 a bounded number of times.

    Firmware that serves one RTSP session per host answers 404 — not 453, not
    503 — while it is still releasing the session a previous client just tore
    down. The path exists; the camera is momentarily not admitting it. Asking
    again a moment later succeeds.

    Only 404 is retried, and only when the caller asked for it. The status is
    overloaded — it is also the ordinary answer for a wrong path — so a retry
    on by default would tax the common case and make a reported 404 mean less.
    The knowledge that this URL is supposed to exist lives with the caller, so
    the decision does too.

    Retries reuse the open session. The stale session belongs to the camera,
    not to us; reconnecting would add a TCP handshake and another auth round
    trip to fix nothing.
    """
    resp, auth = s.describe(describe_uri)
    for attempt in range(retries):
        if resp.status_code != 404:
            break
        time.sleep(_DESCRIBE_RETRY_DELAY * (2 ** attempt))
        resp, auth = s.describe(describe_uri)
    return resp, auth


def _setup_audio(s: RTSPSession, out: _PlaySession, describe_uri: str,
                 transport: str) -> None:
    """SETUP the audio track alongside the video one, if there is one.

    Runs between the video SETUP and PLAY, because one PLAY starts every track
    the session has by then. Best effort throughout: no audio section, no
    control URL, a non-interleaved transport or an outright refusal all leave
    ``audio_channel`` at ``None`` and the video capture untouched. Audio is
    additive to a clip and must never be able to cost one.
    """
    audio_uri = resolve_control_url(out.sdp, describe_uri, media="audio")
    if not audio_uri:
        return

    audio_transport = _interleaved_on(transport, AUDIO_CHANNEL)
    if audio_transport == transport:
        # Nothing was renumbered, so the caller is not on interleaved TCP.
        # Sharing video's channel pair would interleave the two tracks into
        # one byte stream and corrupt both.
        return

    resp, _ = s.setup(audio_uri, transport=audio_transport)
    out.audio_setup_code = resp.status_code
    if resp.status_code == 200:
        out.audio_channel = AUDIO_CHANNEL


def _audio_request(play: _PlaySession):
    """The audio selection for a session that SETUP one, else ``None``.

    Two things both have to be true — the SDP advertised a codec depackr can
    depacketize, *and* the server accepted the second SETUP — and neither
    implies the other. A camera can describe an audio track and then refuse to
    stream it, which is why the channel is read off the session rather than
    assumed from the SDP.
    """
    from ..codec.audio_out import AudioRequest
    from ..depacketize.codecs import audio_format_from_sdp

    if play.audio_channel is None:
        return None
    fmt = audio_format_from_sdp(play.sdp)
    return AudioRequest(fmt=fmt, select=play.audio_channel) if fmt else None


def _establish_play(s: RTSPSession, describe_uri: str, transport: str,
                    user: str | None, passwd: str | None,
                    describe_retries: int = 0,
                    want_audio: bool = False) -> _PlaySession:
    """Run DESCRIBE → SETUP → PLAY and report where it got to.

    Shared by validation, clip capture and the `probe` CLI so the handshake —
    including the aggregate-versus-track PLAY URL dance below — has exactly one
    implementation. That claim used to be false: `probe` carried a second copy
    that PLAYed the track URL with no fallback, so the troubleshooting command
    was the one entrypoint that failed against a strict server.
    `test_probe_does_not_build_its_own_handshake` now holds the line.
    """
    out = _PlaySession(sdp={}, prebuf=b"", play_uri=describe_uri,
                       setup_uri=describe_uri)

    dresp, dauth = _describe_with_retry(s, describe_uri, describe_retries)
    out.describe_code, out.describe_auth = dresp.status_code, dauth
    out.server = dresp.header("server")
    if dresp.status_code != 200:
        out.error = f"describe_{dresp.status_code}"
        return out

    out.sdp = parse_sdp(dresp.body)
    out.sdp_bytes = len(dresp.body)
    out.setup_uri = resolve_control_url(out.sdp, describe_uri)

    sresp, sauth = s.setup(out.setup_uri, transport=transport)
    out.setup_code, out.setup_auth = sresp.status_code, sauth
    if sresp.status_code != 200:
        out.error = f"setup_{sresp.status_code}"
        return out
    out.session_id = s.session_id

    if want_audio:
        _setup_audio(s, out, describe_uri, transport)

    # PLAY targets the *aggregate* (presentation) URL, not the per-track
    # control URL SETUP used. RFC 2326 §10.5 scopes PLAY to the presentation,
    # and that is what ffmpeg, VLC and live555 send. Cameras are lax about it,
    # so aiming PLAY at the track URL worked for a long time — until a strict
    # server refused: MediaMTX answers 400 to a PLAY on `…/cam/trackID=0` and
    # 200 to the same PLAY on `…/cam`.
    out.play_uri = describe_uri
    play_resp = _play(s, out.play_uri, user, passwd)
    # Fall back to the track URL for a server that wants it the other way
    # round — that is depackr's long-standing behavior and it works against
    # lax cameras, so the path stays reachable rather than relying solely on
    # the presentation-scope fix.
    if play_resp.status_code >= 400 and out.setup_uri != out.play_uri:
        out.play_uri = out.setup_uri
        play_resp = _play(s, out.play_uri, user, passwd)
    if play_resp.status_code != 200:
        out.error = f"play_rejected_{play_resp.status_code}"
        return out

    # Drain RTP bytes that rode on the same TCP segment as the 200 OK.
    out.prebuf = s.take_rx_buffer()
    return out


def _apply_handshake(result: StreamValidation, play: _PlaySession) -> None:
    """Project what the handshake observed onto the public result.

    Everything here is set regardless of how far the exchange got — a 404 still
    reports the ``Server`` header it came with, and a refused SETUP still
    reports the SDP that preceded it.
    """
    result.server = play.server
    result.sdp = play.sdp
    result.sdp_bytes = play.sdp_bytes
    result.rtsp.describe_code = play.describe_code
    result.rtsp.describe_auth = play.describe_auth
    result.rtsp.setup_code = play.setup_code
    result.rtsp.setup_auth = play.setup_auth
    result.rtsp.session_id = play.session_id


def _release(s: RTSPSession, play: _PlaySession) -> None:
    """TEARDOWN, but only if SETUP actually left a session on the server.

    ``session_id`` is the marker: it is set exactly when SETUP returned 200, so
    a refused DESCRIBE or SETUP tears nothing down, while a refused PLAY still
    releases the session SETUP created.
    """
    if play.session_id:
        s.teardown(play.play_uri, wait_for_response=False)


def _capture_into(result: StreamValidation, s: RTSPSession, play: _PlaySession,
                  read_timeout: float) -> None:
    """Depacketize and decode a frame, recording it on the result.

    Additive to validation: ``ok`` still means RTP arrived.
    """
    from ..codec.capture import capture_frame

    codec_fmt = _resolve_codec(play.sdp, play.prebuf, s.sock, read_timeout)
    if not codec_fmt:
        # Unknown after both the SDP rtpmap and the RTP first-byte sniff. A
        # working stream either declares its codec or emits a recognizable NAL
        # on its first frame, so this is non-video noise post-PLAY (a zero-fill
        # or RTCP-only source) or framing we cannot depacketize.
        result.ok = False
        result.error = "unknown_codec"
        return

    # The collector owns the prebuf seeding: those are the PLAY-response tail
    # bytes the server coalesced with the first $-frames. Losing them starts
    # the depacketizer mid-FU-A, where no start bit is ever seen and every
    # fragment of the opening keyframe is orphaned.
    cap = capture_frame(InterleavedCollector(s.sock, prebuf=play.prebuf),
                        codec_fmt, read_timeout, sdp=play.sdp)
    result.capture = cap
    if cap.stats is not None:
        result.rtp = RtpDetail.from_stats(cap.stats)
    result.ok = cap.rtp_bytes > 0


def _gate_on_data(result: StreamValidation, s: RTSPSession, play: _PlaySession,
                  read_timeout: float) -> None:
    """The PLAY gate: proof a stream is real, not just politely answered.

    Some firmware returns 200 OK to everything and then sends nothing, so a
    successful PLAY is not evidence on its own. Bytes are.
    """
    if play.prebuf:
        # Already proof that data is flowing — no need to read again.
        result.ok = True
    else:
        try:
            ready, _, _ = select.select([s.sock], [], [], read_timeout)
            if ready and s.sock.recv(4096):
                result.ok = True
        except OSError:
            pass
    if not result.ok:
        result.error = "play_no_data"


def _resolve_codec(sdp: dict, prebuf: bytes, sock, read_timeout: float) -> str | None:
    """SDP rtpmap first, then sniff the first interleaved frame."""
    from ..depacketize.bitstream import detect_codec_from_rtp
    from ..depacketize.codecs import SDP_TO_PYAV

    name = (sdp.get("video") or {}).get("codec", {}).get("name")
    codec_fmt = SDP_TO_PYAV.get((name or "").upper())
    if codec_fmt:
        return codec_fmt

    sniff = prebuf
    try:
        if len(sniff) < 64:
            ready, _, _ = select.select([sock], [], [], min(read_timeout, 2.0))
            if ready:
                sniff = sniff + sock.recv(4096, socket.MSG_PEEK)
        for i in range(len(sniff) - 16):
            if sniff[i] == 0x24 and sniff[i + 1] == 0:
                codec_fmt = detect_codec_from_rtp(sniff[i + 16:])
                if codec_fmt:
                    return codec_fmt
    except Exception:
        pass
    return None


def clip_rtsp_stream(url: str, out_path: str, seconds: float = 5.0,
                     fallback_creds: tuple[str, str] | None = None,
                     timeout: float = DEFAULT_CONNECT_TIMEOUT,
                     read_timeout: float = DEFAULT_READ_TIMEOUT,
                     user_agent: str = DEFAULT_USER_AGENT,
                     transport: str = DEFAULT_TRANSPORT,
                     describe_retries: int = 0,
                     audio: bool = False,
                     auto: bool = False):
    """Capture a short clip from an RTSP stream. Requires the ``[capture]`` extra.

    Args:
        auto: Write a container the codec can actually go into when the
            requested one cannot carry it, instead of refusing (§26b). Lossless
            — substituting a container is a remux — and reported on
            ``ClipResult.substituted_from``. Never re-encodes.
        audio: Also carry the audio track, when the SDP advertises one depackr
            can read. Off by default, so every existing caller is unaffected.
            Additive and unable to fail the clip: audio is SETUP on interleaved
            channel 2, read out of the same buffer the video came from, and
            written into the same file — and if any of that does not work out
            the clip is still written, with ``ClipResult.audio`` saying why not.
        describe_retries: Re-ask a DESCRIBE that answers 404, up to this many
            times, backing off between attempts. Off by default: 404 is the
            ordinary answer for a wrong path, so retrying it unasked would slow
            the common case and soften what the reported code means. Turn it on
            when the URL is known to be good and the camera serves one session
            at a time — such firmware answers 404 for a moment after a previous
            client disconnects, then describes normally.
    """
    from ..codec.clip import ClipResult, capture_clip

    try:
        parsed = parse_rtsp_url(url)
    except ValueError as e:
        return ClipResult(success=False, error=f"url_parse: {e}")

    host, port, path = parsed["host"], parsed["port"], parsed["path"]
    user = parsed["user"] or (fallback_creds[0] if fallback_creds else None)
    passwd = parsed["passwd"] or (fallback_creds[1] if fallback_creds else None)
    describe_uri = f"rtsp://{host}:{port}{path}"

    try:
        with RTSPSession(host, port, user=user, passwd=passwd, timeout=timeout,
                         read_timeout=read_timeout, user_agent=user_agent) as s:
            play = _establish_play(s, describe_uri, transport, user, passwd,
                                   describe_retries=describe_retries,
                                   want_audio=audio)
            if not play.playing:
                return ClipResult(success=False, error=play.error)

            codec_fmt = _resolve_codec(play.sdp, play.prebuf, s.sock, read_timeout)
            if not codec_fmt:
                return ClipResult(success=False, error="unknown_codec")

            result = capture_clip(
                InterleavedCollector(s.sock, prebuf=play.prebuf),
                codec_fmt, out_path, seconds=seconds, sdp=play.sdp,
                read_timeout=read_timeout, auto=auto,
                audio=_audio_request(play) if audio else None)
            s.teardown(play.play_uri, wait_for_response=False)
            return result
    except OSError as e:
        return ClipResult(success=False, error=f"socket: {type(e).__name__}: {e}")
    except Exception as e:
        return ClipResult(success=False, error=f"{type(e).__name__}: {str(e)[:120]}")
