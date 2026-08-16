# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Stream URL building + tolerant parsing.

The RTSP parser handles legacy unencoded userinfo (e.g. passwords like ``?*``)
that Python's ``urllib.parse.urlparse`` mis-splits by treating ``?`` as a
query-string separator.

The RTP parser covers a different shape entirely: an ``rtp://`` URL names a
*local bind*, not a peer. See :func:`parse_rtp_url`.
"""
from __future__ import annotations

import ipaddress
import re
from typing import Any
from urllib.parse import quote, unquote

# Reserved chars in URI userinfo (RFC 3986 §3.2.1). Any char NOT in
# unreserved/sub-delims/":" must be percent-encoded. We use safe="" in quote()
# to be conservative — it encodes everything except unreserved. A tiny bit of
# over-encoding is harmless; under-encoding breaks parsing.
_USERINFO_SAFE = ""  # quote everything except unreserved (conservative)


def build_rtsp_url(host: str, port: int = 554, path: str = "/",
                   user: str | None = None, passwd: str | None = None) -> str:
    """Build a properly percent-encoded rtsp:// URL.

    Critical: user/passwd are percent-encoded per RFC 3986 userinfo production.
    This prevents a password containing special characters (e.g. ``?``, ``*``,
    ``@``, ``/``) from producing a malformed URL that downstream parsers
    (e.g. Python's urlparse) mis-interpret.

    Args:
        host: Hostname or IP (no brackets for IPv6 — not supported yet).
        port: RTSP port (default 554).
        path: URL path, may include query string (e.g. "/cam/realmonitor?channel=1").
              Passed through as-is — caller responsible for path encoding if needed.
        user: Username, or None for no userinfo.
        passwd: Password, or None. If user is None, passwd is ignored.

    Returns:
        Properly-formed rtsp URL string.

    Examples:
        >>> build_rtsp_url("198.51.100.23", 554, "/live", "admin", "?*")
        'rtsp://admin:%3F%2A@198.51.100.23:554/live'
        >>> build_rtsp_url("198.51.100.23", 554, "/")
        'rtsp://198.51.100.23:554/'
    """
    if not path.startswith("/"):
        path = "/" + path
    if user:
        u = quote(user, safe=_USERINFO_SAFE)
        p = quote(passwd or "", safe=_USERINFO_SAFE)
        return f"rtsp://{u}:{p}@{host}:{port}{path}"
    return f"rtsp://{host}:{port}{path}"


# Tolerant URL parser. Python's urllib.parse.urlparse treats `?` in userinfo
# as a query-string separator, which breaks on unencoded passwords containing
# `?` (e.g. `?*`). We find the userinfo@host boundary manually: last `@` before
# the first `/` following the `rtsp://` prefix.
_RTSP_URL_RE = re.compile(
    r"""^rtsp://
        (?:(?P<userinfo>[^/]*)@)?   # optional userinfo (greedy @ split done below)
        (?P<host>[^:/]+)             # host (no colon, no slash)
        (?::(?P<port>\d+))?          # optional port
        (?P<path>/.*)?               # path+query, may be absent
        $""",
    re.VERBOSE,
)


def parse_rtsp_url(url: str) -> dict[str, Any]:
    """Parse an rtsp URL tolerantly — handles legacy unencoded userinfo.

    Robust to the ``rtsp://admin:?*@host:554/path`` pattern that Python's
    urllib.parse.urlparse misparses (treats the ``?`` as query separator).

    Strategy: find the LAST ``@`` before the FIRST ``/`` following ``rtsp://``.
    Everything before that ``@`` is userinfo; everything after is host[:port]/path.
    Within userinfo, split on the FIRST ``:`` — user:password.

    Returns:
        {host, port, path, user, passwd} — all fields present; missing ones None.
        path always starts with "/" if present.

    Raises:
        ValueError: if URL doesn't start with rtsp:// or is otherwise unparseable.

    Examples:
        >>> parse_rtsp_url("rtsp://admin:?*@198.51.100.23:554/live")
        {'host': '198.51.100.23', 'port': 554, 'path': '/live', 'user': 'admin', 'passwd': '?*'}
        >>> parse_rtsp_url("rtsp://198.51.100.23/")
        {'host': '198.51.100.23', 'port': 554, 'path': '/', 'user': None, 'passwd': None}
    """
    if not url or not url.lower().startswith("rtsp://"):
        raise ValueError(f"Not an rtsp URL: {url!r}")

    rest = url[7:]  # strip "rtsp://"

    # Find first "/" — separates authority (userinfo@host:port) from path+query
    slash = rest.find("/")
    if slash == -1:
        authority, path = rest, "/"
    else:
        authority, path = rest[:slash], rest[slash:]

    # Find LAST "@" in authority — userinfo@hostport
    at = authority.rfind("@")
    if at >= 0:
        userinfo = authority[:at]
        hostport = authority[at + 1:]
    else:
        userinfo = ""
        hostport = authority

    # Split userinfo on FIRST ":". Distinguish:
    #   "admin:"   → user="admin", passwd=""  (explicitly empty password)
    #   "admin"    → user="admin", passwd=None (no password field)
    # Both are valid RFC 3986 — downstream matters (some servers reject
    # missing-colon form, some require explicit empty password).
    # Percent-decoding via unquote is idempotent on unencoded specials, so
    # safe for both properly-encoded and legacy-malformed URLs.
    if userinfo:
        if ":" in userinfo:
            user_raw, passwd_raw = userinfo.split(":", 1)
            user = unquote(user_raw) if user_raw else None
            passwd = unquote(passwd_raw)   # may be "" — preserved intentionally
        else:
            user = unquote(userinfo)
            passwd = None
    else:
        user, passwd = None, None

    # Split hostport — but handle IPv6 literals [::1]:554 in the future (not today)
    if ":" in hostport:
        host, port_s = hostport.rsplit(":", 1)
        try:
            port = int(port_s)
        except ValueError:
            raise ValueError(f"Invalid port in URL: {url!r}")
    else:
        host, port = hostport, 554

    return {"host": host, "port": port, "path": path, "user": user, "passwd": passwd}


# ── RTP-direct ────────────────────────────────────────────────────────────────

def parse_rtp_url(url: str) -> dict[str, Any]:
    """Parse an ``rtp://`` URL, which names a **local bind**, not a peer.

    This is the one scheme in the library whose URL points inward. Plain RTP has
    no handshake: the sender is already pushing datagrams and depackr is the
    receiver, so ``rtp://0.0.0.0:5004`` means "bind UDP 5004 on all interfaces
    and read what arrives". ffmpeg uses the same convention for ``-i rtp://…``,
    so it is at least a familiar surprise.

    A multicast bind address means joining that group rather than merely
    listening, which is a different syscall path — flagged here so the receiver
    doesn't have to re-sniff the address itself.

    Returns:
        ``{host, port, multicast, family}``. ``host`` is the bind address
        (``0.0.0.0`` when the URL omits it), ``family`` is ``"ipv4"`` or
        ``"ipv6"``.

    Raises:
        ValueError: wrong scheme, missing/invalid port, or userinfo present.

    Examples:
        >>> parse_rtp_url("rtp://0.0.0.0:5004")
        {'host': '0.0.0.0', 'port': 5004, 'multicast': False, 'family': 'ipv4'}
        >>> parse_rtp_url("rtp://239.255.0.1:5004")["multicast"]
        True
    """
    if not url or not url.lower().startswith("rtp://"):
        raise ValueError(f"Not an rtp URL: {url!r}")

    rest = url[6:]
    # Trailing path is meaningless for a bind; tolerate and ignore it so a
    # copy-pasted "rtp://addr:port/" doesn't fail on a stray slash.
    rest = rest.split("/", 1)[0]

    if "@" in rest:
        raise ValueError(
            f"rtp URL must not carry userinfo — plain RTP has no "
            f"authentication and credentials here mean this was meant to be "
            f"an rtsp URL: {url!r}"
        )

    # IPv6 literals are bracketed, so the port separator is the colon *after*
    # the closing bracket rather than the last colon in the string.
    if rest.startswith("["):
        end = rest.find("]")
        if end == -1:
            raise ValueError(f"Unterminated IPv6 literal in URL: {url!r}")
        host = rest[1:end]
        tail = rest[end + 1:]
        if not tail.startswith(":"):
            raise ValueError(f"rtp URL needs an explicit port to bind: {url!r}")
        port_s = tail[1:]
        family = "ipv6"
    else:
        if ":" not in rest:
            raise ValueError(f"rtp URL needs an explicit port to bind: {url!r}")
        host, port_s = rest.rsplit(":", 1)
        family = "ipv4"

    try:
        port = int(port_s)
    except ValueError:
        raise ValueError(f"Invalid port in URL: {url!r}") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"Invalid port in URL, out of range 1-65535: {url!r}")

    # An empty host binds every interface, matching the usual sockets idiom.
    if not host:
        host = "::" if family == "ipv6" else "0.0.0.0"

    multicast = False
    try:
        multicast = ipaddress.ip_address(host).is_multicast
    except ValueError:
        # A hostname rather than a literal. Resolution is the receiver's job;
        # whether it lands on a multicast group is not knowable here.
        pass

    return {"host": host, "port": port, "multicast": multicast, "family": family}


# `whep://` is TLS, `whep+http://` is plaintext. Aliases rather than a bare
# `https://` entry in the dispatch table, which would mean depackr claiming
# every HTTPS URL it is handed. The plaintext alias is not cosmetic: the
# integration harness runs MediaMTX on loopback without TLS.
_WHEP_SCHEMES = {"whep": ("https", 443), "whep+http": ("http", 80)}


def parse_whep_url(url: str) -> dict[str, Any]:
    """Parse a ``whep://`` / ``whep+http://`` URL into an HTTP endpoint.

    Unlike :func:`parse_rtp_url`, the path is load-bearing — it selects the
    stream — and so is the query string, which real services use for stream
    selection and sometimes credentials. Both are preserved verbatim.

    Returns:
        ``{endpoint, scheme, host, port, secure}``. ``endpoint`` is the URL to
        POST the SDP offer to, with a redundant default port omitted so it
        matches what the server sees in its own configuration.

    Raises:
        ValueError: wrong scheme, malformed authority, bad port, or userinfo
            (WHEP authenticates with a Bearer token, RFC 9725 §4).

    Examples:
        >>> parse_whep_url("whep://media.example/live/whep")["endpoint"]
        'https://media.example/live/whep'
        >>> parse_whep_url("whep+http://198.51.100.23:8889/cam/whep")["secure"]
        False
    """
    if not url or "://" not in url:
        raise ValueError(f"Not a whep URL: {url!r}")

    alias, rest = url.split("://", 1)
    alias = alias.lower()
    if alias not in _WHEP_SCHEMES:
        raise ValueError(
            f"Not a whep URL: {url!r} — expected one of "
            f"{sorted(_WHEP_SCHEMES)}://"
        )
    scheme, default_port = _WHEP_SCHEMES[alias]

    authority, sep, tail = rest.partition("/")
    path = f"/{tail}" if sep else "/"

    if "@" in authority:
        raise ValueError(
            f"whep URL must not carry userinfo: {url!r} — WHEP authenticates "
            f"with a Bearer token, so pass it as the token= argument rather "
            f"than embedding credentials that would be sent as basic auth"
        )

    # IPv6 literals are bracketed, so the port separator is the colon *after*
    # the closing bracket rather than the last colon in the string.
    if authority.startswith("["):
        end = authority.find("]")
        if end == -1:
            raise ValueError(f"Unterminated IPv6 literal in URL: {url!r}")
        host, port_tail = authority[1:end], authority[end + 1:]
        bracketed = True
    else:
        host, _, port_s = authority.partition(":")
        port_tail = f":{port_s}" if port_s else ""
        bracketed = False

    if not host:
        raise ValueError(f"whep URL has no host: {url!r}")

    if port_tail:
        if not port_tail.startswith(":"):
            raise ValueError(f"Malformed authority in URL: {url!r}")
        try:
            port = int(port_tail[1:])
        except ValueError:
            raise ValueError(f"Invalid port in URL: {url!r}") from None
        if not 1 <= port <= 65535:
            raise ValueError(f"Invalid port in URL, out of range 1-65535: {url!r}")
    else:
        port = default_port

    shown_host = f"[{host}]" if bracketed else host
    # Omit the port when it is the scheme default: a redundant `:443` is not
    # wrong, but it shows up in Host headers and some servers compare a
    # returned Location against the URL they think they published.
    netloc = shown_host if port == default_port else f"{shown_host}:{port}"

    return {
        "endpoint": f"{scheme}://{netloc}{path}",
        "scheme": scheme,
        "host": host,
        "port": port,
        "secure": scheme == "https",
    }
