# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""HTTP/RTSP Basic + Digest authentication header construction.

Reusable across RTSP and any HTTP-ish transport. Supports RFC 2069 simple
digest and RFC 2617 qop="auth" with nc + cnonce.
"""
from __future__ import annotations

import base64
import hashlib
import re


def build_basic_auth(user: str, passwd: str) -> str:
    """Build an HTTP/RTSP Basic Authorization header VALUE (no leading name).

    Example:
        >>> build_basic_auth("admin", "password")
        'Basic YWRtaW46cGFzc3dvcmQ='
    """
    token = base64.b64encode(f"{user}:{passwd}".encode()).decode()
    return f"Basic {token}"


# Known Digest parameters we extract from WWW-Authenticate challenge.
# `stale` and `algorithm` are informational — we don't currently branch on
# them but callers may.
_DIGEST_PARAM_RE = re.compile(
    r'(\w+)=(?:"([^"]*)"|([^",\s]+))', re.IGNORECASE
)


def parse_digest_challenge(www_auth: str) -> dict[str, str | None]:
    """Parse a WWW-Authenticate: Digest ... value into a dict.

    Args:
        www_auth: The header VALUE (without "WWW-Authenticate:" prefix).
                  May or may not include the leading "Digest " scheme word.

    Returns:
        {realm, nonce, qop, opaque, stale, algorithm} — all Optional[str].
        Returns empty dict (all-None values) if not a Digest challenge.
    """
    out = {"realm": None, "nonce": None, "qop": None, "opaque": None,
           "stale": None, "algorithm": None}
    if not www_auth:
        return out

    # Strip leading "Digest " if present
    stripped = www_auth.strip()
    if stripped.lower().startswith("digest"):
        stripped = stripped[6:].lstrip()
    elif "Digest" in stripped:
        # Could be a comma-delimited list like "Basic realm=..., Digest realm=..."
        # Pull out just the Digest portion. Simple heuristic: split on "Digest"
        # and take everything after.
        stripped = stripped.split("Digest", 1)[1].lstrip()
    else:
        return out  # Not Digest

    for m in _DIGEST_PARAM_RE.finditer(stripped):
        key = m.group(1).lower()
        value = m.group(2) if m.group(2) is not None else m.group(3)
        if key in out:
            out[key] = value
    return out


def build_digest_auth(method: str, uri: str, realm: str, nonce: str,
                      user: str, passwd: str,
                      qop: str | None = None, nc: str | None = None,
                      cnonce: str | None = None,
                      algorithm: str = "MD5") -> str:
    """Build a Digest Authorization header VALUE.

    Supports both RFC 2069 simple digest (no qop) and RFC 2617 qop="auth"
    with nc + cnonce counter. For most RTSP use the simple digest (qop=None)
    is sufficient; session-based servers (e.g. Hikvision) support qop+nc for
    nonce reuse.

    Args:
        method: RTSP/HTTP method being authenticated ("DESCRIBE", "SETUP", ...).
        uri: The request URI to bind into HA2.
        realm, nonce: From the WWW-Authenticate challenge.
        user, passwd: Credentials.
        qop: If server offered qop, pass "auth" (or the chosen value).
        nc: Nonce-count, 8-hex-char zero-padded ("00000001"). Required if qop set.
        cnonce: Client nonce. Required if qop set. Any unpredictable string.
        algorithm: "MD5" (default) or "MD5-sess". Currently only MD5 supported.

    Returns:
        Header value, e.g. 'Digest username="admin", realm="...", nonce="...", ...'

    Note: algorithm="MD5-sess" is parsed but computed identically to MD5 here.
    For most servers this is sufficient; add full MD5-sess HA1 rebinding if you
    encounter it in the wild.
    """
    if algorithm.upper() not in ("MD5", "MD5-SESS"):
        raise ValueError(f"Unsupported digest algorithm: {algorithm!r}")

    ha1 = hashlib.md5(f"{user}:{realm}:{passwd}".encode()).hexdigest()
    ha2 = hashlib.md5(f"{method}:{uri}".encode()).hexdigest()

    if qop:
        if not nc or not cnonce:
            raise ValueError("qop requires both nc and cnonce")
        response = hashlib.md5(
            f"{ha1}:{nonce}:{nc}:{cnonce}:{qop}:{ha2}".encode()
        ).hexdigest()
        return (f'Digest username="{user}", realm="{realm}", '
                f'nonce="{nonce}", uri="{uri}", response="{response}", '
                f'qop={qop}, nc={nc}, cnonce="{cnonce}", algorithm={algorithm}')
    response = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()
    return (f'Digest username="{user}", realm="{realm}", '
            f'nonce="{nonce}", uri="{uri}", response="{response}"')
