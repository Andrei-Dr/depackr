# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""The WHEP HTTP exchange — offer in, answer out, resource deleted.

WHEP (RFC 9725) is a deliberately small protocol: POST an SDP offer with
``Content-Type: application/sdp``, receive ``201 Created`` carrying a
``Location`` and the SDP answer in the body, ``DELETE`` that location when
finished. Everything hard about WebRTC is in the ICE/DTLS/SRTP that follows;
this part is one request and one teardown.

Keeping it in its own module, taking a *string* offer and returning a *string*
answer, is what lets the whole handshake be developed and tested before a peer
connection exists — no aiortc, no event loop, no optional extra. The same split
`_rtsp_wire.py` has from `rtsp.py`: wire mechanics here, session policy there.

Stdlib ``urllib`` on purpose. The ``[whep]`` extra should mean "aiortc", not
"aiortc and an HTTP client"; nothing here needs more than urllib provides.

The one genuinely error-prone detail is ``Location`` resolution, and it is the
classic WHEP client bug. Servers answer with a bare path far more often than a
full URL, and a client that treats it as absolute sends its DELETE somewhere
that does not exist, leaking a session on the server for every capture.

Redirects are refused rather than followed, which also settles what the
resolution base is. urllib will not follow 307/308 for a POST, and for
301/302/303 it follows them **as a GET** — sending no offer, receiving
something that is not an SDP answer, and failing later with a status that
explains nothing. Inheriting either behavior silently is worse than saying
"this endpoint redirected, and here is where", so all 3xx come back as errors
naming the target. Since nothing is followed, the base for a relative
``Location`` is always the URL posted to.
"""
from __future__ import annotations

import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urljoin

from ..constants import DEFAULT_CONNECT_TIMEOUT

SDP_CONTENT_TYPE = "application/sdp"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Turn every redirect into an HTTPError instead of following it.

    See the module docstring: urllib's default is to refuse 307/308 on a POST
    and to downgrade 301/302/303 to a GET. The second is the dangerous one —
    the offer is silently not sent. Refusing all of them uniformly means one
    predictable outcome the caller can report.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


@dataclass
class WhepPost:
    """Outcome of posting an offer.

    ``error`` is ``None`` only when there is both an answer to feed the peer
    connection and a resource to delete afterwards.
    """

    status: int = 0
    answer_sdp: str = ""
    #: Absolute URL of the session resource, resolved from ``Location``.
    resource_url: str | None = None
    server: str | None = None
    #: Where a refused redirect pointed, so the error is actionable.
    redirect_to: str | None = None
    error: str | None = None


def _request(url: str, method: str, *, body: bytes | None = None,
             token: str | None = None,
             content_type: str | None = None) -> urllib.request.Request:
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    if token:
        # RFC 9725 §4. Note the deliberate absence of a basic-auth path:
        # `parse_whep_url` refuses userinfo rather than quietly downgrading
        # credentials to a scheme the server did not ask for.
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, data=body, headers=headers,
                                  method=method)


def post_offer(endpoint: str, offer_sdp: str, *, token: str | None = None,
               timeout: float = DEFAULT_CONNECT_TIMEOUT) -> WhepPost:
    """POST an SDP offer to a WHEP endpoint and read the answer.

    Args:
        endpoint: HTTP(S) URL from :func:`~depackr.net.url.parse_whep_url`.
        offer_sdp: The local description to publish.
        token: Bearer token, if the service wants one.
        timeout: Seconds for the exchange.

    Returns:
        :class:`WhepPost`. HTTP-level refusals (any non-201) are reported in
        ``status`` / ``error`` rather than raised — they are answers, not
        failures of the transport.

    Raises:
        OSError: The request never completed — connection refused, DNS
            failure, timeout. Socket-shaped problems stay socket-shaped and
            are the calling transport's to handle, exactly as in RTSP.
    """
    request = _request(endpoint, "POST", body=offer_sdp.encode(),
                       token=token, content_type=SDP_CONTENT_TYPE)

    try:
        with _OPENER.open(request, timeout=timeout) as response:
            status = response.status
            body = response.read().decode("utf-8", "replace")
            location = response.headers.get("Location")
            server = response.headers.get("Server")
    except urllib.error.HTTPError as e:
        # urllib raises on 3xx (via _NoRedirect) as well as 4xx/5xx. A refusal
        # is information, not an outage.
        if 300 <= e.code < 400:
            return WhepPost(status=e.code, server=e.headers.get("Server"),
                            redirect_to=e.headers.get("Location"),
                            error=f"whep_redirect_{e.code}")
        return WhepPost(status=e.code, server=e.headers.get("Server"),
                        error=f"whep_post_{e.code}")
    except urllib.error.URLError as e:
        # Wraps the socket error; unwrap so callers catch OSError as they do
        # for every other transport rather than learning a urllib type.
        raise e.reason if isinstance(e.reason, OSError) else OSError(str(e.reason)) from e

    out = WhepPost(status=status, server=server)
    if status != 201:
        # RFC 9725 §4 is specific: the resource is created, so it is 201. A
        # 200 here means something answered that is not a WHEP endpoint.
        out.error = f"whep_post_{status}"
        return out

    out.answer_sdp = body
    if not body.strip():
        out.error = "whep_empty_answer"
        return out

    if not location:
        # Nothing to DELETE later. Failing now beats leaving the server
        # holding a session for the lifetime of the process.
        out.error = "whep_no_location"
        return out

    out.resource_url = urljoin(endpoint, location)
    return out


def delete_resource(resource_url: str, *, token: str | None = None,
                    timeout: float = DEFAULT_CONNECT_TIMEOUT) -> int:
    """DELETE a WHEP session resource. Best effort.

    Returns the HTTP status, or ``0`` if the request could not be made at all.

    Teardown runs on the way out, frequently after something else has already
    gone wrong, so it never raises: a server that refuses the DELETE must not
    turn a captured clip into a failure. The RTSP transport takes the same
    position, tearing down without waiting for a reply.
    """
    request = _request(resource_url, "DELETE", token=token)
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, OSError):
        return 0
