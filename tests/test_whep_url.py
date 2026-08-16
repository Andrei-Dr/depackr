"""`whep://` and `whep+http://` parsing.

WHEP is HTTP underneath, so the scheme is an alias that says *which* HTTP and
keeps the dispatch table honest — see `docs/transports.md` §8. `whep://` is
TLS; `whep+http://` is plaintext, which exists because the integration harness
runs MediaMTX on loopback and hijacking bare `https://` would be hostile.

The awkward parts, all of which real endpoints exercise: the path is
meaningful (unlike `rtp://`, where it is noise), query strings carry stream
selection and sometimes credentials, and the default port depends on the
alias rather than the scheme name.
"""
from __future__ import annotations

import pytest

from depackr.net.url import parse_whep_url


def test_whep_is_https():
    got = parse_whep_url("whep://media.example/live/whep")
    assert got["endpoint"] == "https://media.example/live/whep"
    assert got["secure"] is True
    assert got["host"] == "media.example"
    assert got["port"] == 443


def test_whep_http_is_plaintext():
    got = parse_whep_url("whep+http://198.51.100.23:8889/cam/whep")
    assert got["endpoint"] == "http://198.51.100.23:8889/cam/whep"
    assert got["secure"] is False
    assert got["port"] == 8889


def test_default_port_is_not_written_into_the_endpoint():
    """A redundant `:443` changes nothing but shows up in logs and Host
    headers, and some servers compare the Location against it."""
    assert parse_whep_url("whep://media.example/x")["endpoint"] == \
        "https://media.example/x"
    assert parse_whep_url("whep+http://media.example/x")["endpoint"] == \
        "http://media.example/x"


def test_explicit_port_is_preserved():
    got = parse_whep_url("whep://media.example:8443/live/whep")
    assert got["endpoint"] == "https://media.example:8443/live/whep"
    assert got["port"] == 8443


def test_query_string_survives():
    """Stream selection and tokens live in the query on real services;
    dropping it turns a valid endpoint into a 404."""
    got = parse_whep_url("whep://media.example/whep?src=cam1&token=abc")
    assert got["endpoint"] == "https://media.example/whep?src=cam1&token=abc"


def test_missing_path_becomes_root():
    got = parse_whep_url("whep://media.example")
    assert got["endpoint"] == "https://media.example/"


def test_ipv6_literal_keeps_its_brackets():
    got = parse_whep_url("whep+http://[2001:db8::1]:8889/whep")
    assert got["host"] == "2001:db8::1"
    assert got["port"] == 8889
    assert got["endpoint"] == "http://[2001:db8::1]:8889/whep"


def test_scheme_is_case_insensitive():
    assert parse_whep_url("WHEP://Media.Example/x")["secure"] is True
    assert parse_whep_url("WHEP+HTTP://media.example/x")["secure"] is False


@pytest.mark.parametrize("url", [
    "https://media.example/whep",   # the bare scheme we deliberately do not own
    "rtsp://media.example/live",
    "whep:/media.example",
    "",
])
def test_rejects_what_it_does_not_own(url):
    with pytest.raises(ValueError):
        parse_whep_url(url)


def test_both_aliases_are_reachable_through_the_dispatch_sugar():
    """`parse_url` routes on the scheme, so both aliases need their own entry.

    Pinned because the entries are one line each and a helper nothing can
    reach through the public sugar is the shape of a half-wired feature.
    """
    import depackr

    assert depackr.parse_url("whep://media.example/x")["secure"] is True
    assert depackr.parse_url("whep+http://media.example/x")["secure"] is False


def test_validate_now_claims_whep():
    """The asymmetry closed when the transport landed.

    Parsing was registered first and validation refused, deliberately, so that
    "unsupported scheme" never became an ImportError at connect time. Both
    aliases dispatch now.
    """
    import depackr

    assert depackr._VALIDATE_DISPATCH["whep"] is depackr.validate_whep_stream
    assert depackr._VALIDATE_DISPATCH["whep+http"] is depackr.validate_whep_stream
    assert depackr._CLIP_DISPATCH["whep"] is depackr.clip_whep_stream


def test_userinfo_is_refused_and_says_what_to_use_instead():
    """WHEP authenticates with a Bearer token (RFC 9725 §4).

    Silently dropping credentials someone put in a URL is the worst option;
    silently *sending* them as basic auth to a service expecting Bearer is the
    second worst. Refuse, and name the parameter that works.
    """
    with pytest.raises(ValueError, match="token"):
        parse_whep_url("whep://user:pass@media.example/whep")
