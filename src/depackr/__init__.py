# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""depackr — verify, snapshot, and depacketize RTP/RTSP video streams.

Transport-qualified entrypoints (``validate_rtsp_stream``) are the canonical
API; scheme-dispatch sugar (``validate``) is a convenience over them. The
depacketize core is transport-agnostic so future transports (WebRTC, RTP-direct)
reuse it without forking.
"""
from __future__ import annotations

from ._version import __version__
from .codec.capture import CaptureResult, capture_frame
from .constants import (
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_READ_TIMEOUT,
    DEFAULT_TRANSPORT,
    DEFAULT_USER_AGENT,
    STATIC_VIDEO_PT_CODEC,
)
from .depacketize import (
    AccessUnit,
    DepackStats,
    RtpPacket,
    datagram_source,
    depacketize,
    detect_codec_from_rtp,
    diagnose_rtp,
    get_last_stats,
    interleaved_source,
    iter_access_units,
    iter_rtp_payloads,
)
from .net import (
    build_basic_auth,
    build_digest_auth,
    build_rtsp_url,
    parse_digest_challenge,
    parse_rtp_url,
    parse_rtsp_url,
    parse_sdp,
    parse_whep_url,
    resolve_control_url,
)
from .transports import (
    RtpDetail,
    RtspDetail,
    RTSPSession,
    StreamValidation,
    WhepDetail,
    clip_rtp_stream,
    clip_rtsp_stream,
    clip_whep_stream,
    discover_rtsp_paths,
    validate_rtp_stream,
    validate_rtsp_stream,
    validate_whep_stream,
)

# ── Scheme-dispatch sugar ─────────────────────────────────────────────────────
#
# Convenience routers over the transport-qualified entrypoints. The qualified
# names (validate_rtsp_stream, build_rtsp_url, ...) remain the canonical API;
# these dispatch on the URL scheme / transport kwarg so the common case is a
# one-liner. Adding a transport is a single dict entry, not an if-ladder.

_VALIDATE_DISPATCH = {
    "rtsp": validate_rtsp_stream,
    "rtp": validate_rtp_stream,
    "whep": validate_whep_stream,
    "whep+http": validate_whep_stream,
}
_CLIP_DISPATCH = {
    "rtsp": clip_rtsp_stream,
    "rtp": clip_rtp_stream,
    "whep": clip_whep_stream,
    "whep+http": clip_whep_stream,
}
_BUILD_URL_DISPATCH = {
    "rtsp": build_rtsp_url,
}
_PARSE_URL_DISPATCH = {
    "rtsp": parse_rtsp_url,
    "rtp": parse_rtp_url,
    # Parsing lands before the transport does: `parse_url` understands a
    # whep URL while `validate` does not yet accept one. Honest rather
    # than symmetrical — the helper exists and is tested.
    "whep": parse_whep_url,
    "whep+http": parse_whep_url,
}


def _scheme_of(url: str) -> str:
    return url.split("://", 1)[0].lower() if "://" in url else ""


def validate(url: str, **kwargs):
    """Validate a stream, dispatching on the URL scheme.

    Shortcut over the transport-qualified entrypoints (e.g.
    :func:`validate_rtsp_stream`). ``rtsp://...`` routes to RTSP; future
    schemes route to their siblings.

    Raises:
        ValueError: if no validator is registered for the URL's scheme.
    """
    scheme = _scheme_of(url)
    fn = _VALIDATE_DISPATCH.get(scheme)
    if fn is None:
        raise ValueError(
            f"no validator registered for scheme {scheme!r} — "
            f"supported: {sorted(_VALIDATE_DISPATCH)}"
        )
    return fn(url, **kwargs)


def capture_clip_from_url(url: str, out_path: str, **kwargs):
    """Capture a short clip, dispatching on the URL scheme.

    Shortcut over the transport-qualified clip entrypoints
    (:func:`clip_rtsp_stream`, :func:`clip_rtp_stream`).

    Raises:
        ValueError: if no clip capturer is registered for the URL's scheme.
    """
    scheme = _scheme_of(url)
    fn = _CLIP_DISPATCH.get(scheme)
    if fn is None:
        raise ValueError(
            f"no clip capturer registered for scheme {scheme!r} — "
            f"supported: {sorted(_CLIP_DISPATCH)}"
        )
    return fn(url, out_path, **kwargs)


def build_url(host: str, *args, transport: str = "rtsp", **kwargs) -> str:
    """Build a stream URL for the given transport (default ``rtsp``).

    Shortcut over the transport-qualified builders (e.g. :func:`build_rtsp_url`).

    Raises:
        ValueError: if no builder is registered for ``transport``.
    """
    fn = _BUILD_URL_DISPATCH.get(transport.lower())
    if fn is None:
        raise ValueError(
            f"no URL builder registered for transport {transport!r} — "
            f"supported: {sorted(_BUILD_URL_DISPATCH)}"
        )
    return fn(host, *args, **kwargs)


def parse_url(url: str) -> dict:
    """Parse a stream URL, dispatching on its scheme.

    Shortcut over the transport-qualified parsers (e.g. :func:`parse_rtsp_url`).

    Raises:
        ValueError: if no parser is registered for the URL's scheme.
    """
    scheme = _scheme_of(url)
    fn = _PARSE_URL_DISPATCH.get(scheme)
    if fn is None:
        raise ValueError(
            f"no URL parser registered for scheme {scheme!r} — "
            f"supported: {sorted(_PARSE_URL_DISPATCH)}"
        )
    return fn(url)


__all__ = [
    "__version__",
    # scheme-dispatch sugar
    "validate",
    "build_url",
    "parse_url",
    # transport-qualified entrypoints
    "validate_rtsp_stream",
    "validate_whep_stream",
    "validate_rtp_stream",
    "discover_rtsp_paths",
    "clip_rtsp_stream",
    "clip_whep_stream",
    "clip_rtp_stream",
    "capture_clip_from_url",
    "StreamValidation",
    "RtspDetail",
    "WhepDetail",
    "RtpDetail",
    "RTSPSession",
    # shared depacketize core — packets in, access units out
    "RtpPacket",
    "interleaved_source",
    "datagram_source",
    "AccessUnit",
    "iter_access_units",
    "depacketize",
    "diagnose_rtp",
    "iter_rtp_payloads",
    "detect_codec_from_rtp",
    "DepackStats",
    "get_last_stats",
    # shared codec/capture
    "CaptureResult",
    "capture_frame",
    # shared net leaves
    "parse_sdp",
    "resolve_control_url",
    "build_rtsp_url",
    "parse_rtsp_url",
    "parse_rtp_url",
    "parse_whep_url",
    "build_basic_auth",
    "parse_digest_challenge",
    "build_digest_auth",
    # constants
    "DEFAULT_USER_AGENT",
    "DEFAULT_TRANSPORT",
    "DEFAULT_CONNECT_TIMEOUT",
    "DEFAULT_READ_TIMEOUT",
    "STATIC_VIDEO_PT_CODEC",
]
