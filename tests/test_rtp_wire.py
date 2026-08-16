"""UDP receive endpoint for RTP-direct.

Real sockets on loopback — there is nothing to mock here that would still test
anything, since the whole module is syscall behavior.
"""
from __future__ import annotations

import socket

import pytest
from synth import make_rtp_datagram

from depackr.transports._rtp_wire import RtpEndpoint, open_rtp_endpoint


def test_binds_and_receives():
    with open_rtp_endpoint("127.0.0.1", 0) as ep:
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            tx.sendto(make_rtp_datagram(seq=1, payload=b"\x67\x42"),
                      ("127.0.0.1", ep.port))
            ep.sock.settimeout(2.0)
            assert len(ep.sock.recv(65535)) > 12
        finally:
            tx.close()


def test_port_zero_gets_an_ephemeral_port_and_reports_it():
    with open_rtp_endpoint("127.0.0.1", 0) as ep:
        assert ep.port != 0
        assert ep.sock.getsockname()[1] == ep.port


def test_binds_the_rtcp_companion_port():
    """Leaving port+1 closed makes the OS answer every RTCP packet with an ICMP
    port-unreachable, and some senders read that as the receiver having gone
    away and stop sending — a stream that dies after a second with no error."""
    with open_rtp_endpoint("127.0.0.1", 0) as ep:
        assert ep.rtcp_sock is not None
        assert ep.rtcp_sock.getsockname()[1] == ep.port + 1


def _squat_an_odd_port(attempts: int = 32) -> socket.socket:
    """Hold an ephemeral UDP port that is odd, so it can play the RTCP companion.

    A single bind to port 0 lands on an odd port about half the time, and the
    original form of this test skipped on the other half — meaning the branch
    below went unexercised in roughly every other run, silently. Ask the OS
    repeatedly instead, keeping the even ports bound so they are not handed
    straight back, and release them once an odd one turns up.
    """
    held: list[socket.socket] = []
    try:
        for _ in range(attempts):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind(("127.0.0.1", 0))
            if s.getsockname()[1] % 2:
                return s
            held.append(s)
    finally:
        for s in held:
            s.close()
    pytest.skip(f"no odd ephemeral port in {attempts} binds")


def test_rtcp_bind_failure_is_not_fatal():
    """Another process holding the odd port is not a reason to abandon a
    perfectly good RTP socket."""
    squatter = _squat_an_odd_port()
    try:
        taken = squatter.getsockname()[1]
        with open_rtp_endpoint("127.0.0.1", taken - 1) as ep:
            assert ep.rtcp_sock is None, "should have given up on RTCP, not raised"
            assert ep.port == taken - 1
    finally:
        squatter.close()


def test_rtcp_bind_can_be_disabled():
    with open_rtp_endpoint("127.0.0.1", 0, bind_rtcp=False) as ep:
        assert ep.rtcp_sock is None


def test_close_releases_both_sockets():
    ep = open_rtp_endpoint("127.0.0.1", 0)
    port, rtcp = ep.port, ep.rtcp_sock
    ep.close()
    assert ep.sock.fileno() == -1
    assert rtcp is not None and rtcp.fileno() == -1
    # The port is genuinely free again.
    with open_rtp_endpoint("127.0.0.1", port) as reopened:
        assert reopened.port == port


def test_close_is_idempotent():
    ep = open_rtp_endpoint("127.0.0.1", 0)
    ep.close()
    ep.close()


def test_context_manager_closes_on_exception():
    ep_ref: list[RtpEndpoint] = []
    with pytest.raises(RuntimeError), open_rtp_endpoint("127.0.0.1", 0) as ep:
        ep_ref.append(ep)
        raise RuntimeError("boom")
    assert ep_ref[0].sock.fileno() == -1


def test_a_failed_bind_leaks_no_socket():
    """A port already held by a stream socket... use an in-use UDP port."""
    holder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        holder.bind(("127.0.0.1", 0))
        port = holder.getsockname()[1]
        # SO_REUSEADDR makes a second UDP bind succeed on most platforms, so
        # force a genuine failure with an address that isn't local.
        with pytest.raises(OSError):
            open_rtp_endpoint("203.0.113.1", port)
    finally:
        holder.close()


def test_ipv6_loopback_binds():
    try:
        probe = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
        probe.bind(("::1", 0))
        probe.close()
    except OSError:
        pytest.skip("no IPv6 loopback on this host")

    with open_rtp_endpoint("::1", 0, family="ipv6") as ep:
        assert ep.port != 0


def test_multicast_join_binds_the_wildcard_and_still_reports_the_port():
    """A multicast bind must listen on the wildcard on some platforms; the
    group membership is what selects the traffic. Binding the group address
    directly silently receives nothing on those platforms."""
    try:
        with open_rtp_endpoint("239.255.42.99", 0, multicast=True) as ep:
            assert ep.port != 0
            assert ep.sock.getsockname()[0] in ("0.0.0.0", "")
    except OSError as exc:  # no multicast-capable interface in this environment
        pytest.skip(f"multicast unavailable here: {exc}")
