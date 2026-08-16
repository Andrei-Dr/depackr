"""rtp:// URL parsing — the URL names a *local bind*, not a peer.

This is the one place the RTP transport's URL semantics differ from every other
scheme in the library and from most people's intuition. `rtsp://host/path`
addresses something to connect *out* to; `rtp://addr:port` addresses a socket to
bind and listen on, because plain RTP has no handshake — the sender is already
pushing and depackr is the receiver. ffmpeg uses the same convention for
`-i rtp://…`, so it is at least a familiar surprise.
"""
from __future__ import annotations

import pytest

from depackr.net.url import parse_rtp_url


def test_parses_bind_address_and_port():
    assert parse_rtp_url("rtp://0.0.0.0:5004") == {
        "host": "0.0.0.0", "port": 5004, "multicast": False, "family": "ipv4",
    }


def test_a_specific_local_address_is_a_bind_not_a_peer():
    parsed = parse_rtp_url("rtp://198.51.100.23:5004")
    assert parsed["host"] == "198.51.100.23"
    assert parsed["port"] == 5004


def test_detects_an_ipv4_multicast_group():
    """224.0.0.0/4. Binding one of these means joining the group, which is a
    different syscall path, so the parser has to flag it rather than leaving
    the receiver to sniff the first octet itself."""
    for group in ("224.0.0.1", "239.255.0.1", "232.1.2.3"):
        assert parse_rtp_url(f"rtp://{group}:5004")["multicast"] is True


def test_unicast_addresses_are_not_flagged_multicast():
    for addr in ("0.0.0.0", "127.0.0.1", "198.51.100.23", "223.255.255.255",
                 "240.0.0.1"):
        assert parse_rtp_url(f"rtp://{addr}:5004")["multicast"] is False, addr


def test_parses_ipv6_literals_in_brackets():
    parsed = parse_rtp_url("rtp://[::]:5004")
    assert parsed == {"host": "::", "port": 5004, "multicast": False,
                      "family": "ipv6"}


def test_detects_an_ipv6_multicast_group():
    assert parse_rtp_url("rtp://[ff02::1]:5004")["multicast"] is True
    assert parse_rtp_url("rtp://[::1]:5004")["multicast"] is False


def test_port_is_required():
    """A receiver with no port has nothing to bind. Defaulting would silently
    listen somewhere the sender isn't."""
    with pytest.raises(ValueError, match="port"):
        parse_rtp_url("rtp://0.0.0.0")


def test_rejects_a_non_rtp_scheme():
    with pytest.raises(ValueError, match="Not an rtp URL"):
        parse_rtp_url("rtsp://198.51.100.23:554/live")


def test_rejects_a_bad_port():
    with pytest.raises(ValueError, match="port"):
        parse_rtp_url("rtp://0.0.0.0:notaport")
    with pytest.raises(ValueError, match="port"):
        parse_rtp_url("rtp://0.0.0.0:70000")


def test_rejects_userinfo():
    """Plain RTP has no authentication, so credentials in the URL are a sign
    the caller thinks this is RTSP. Failing loudly beats binding a socket and
    waiting for packets that will never come."""
    with pytest.raises(ValueError, match="userinfo|credential"):
        parse_rtp_url("rtp://admin:secret@0.0.0.0:5004")


def test_empty_host_means_all_interfaces():
    assert parse_rtp_url("rtp://:5004")["host"] == "0.0.0.0"


def test_scheme_is_case_insensitive():
    assert parse_rtp_url("RTP://0.0.0.0:5004")["port"] == 5004


def test_dispatches_through_the_public_parse_url():
    import depackr
    assert depackr.parse_url("rtp://0.0.0.0:5004")["port"] == 5004
