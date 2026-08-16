# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""UDP receive side for RTP-direct.

Plain RTP has no handshake, so there is no session to negotiate — the whole
"wire" layer for this transport is opening a socket correctly and closing it
reliably. The subtleties are all in the corners: multicast needs a group join
rather than a plain bind, and the RTCP port has to be occupied even though this
library never speaks RTCP.
"""
from __future__ import annotations

import contextlib
import socket
import struct
from dataclasses import dataclass
from typing import Self

# Comfortably above a jumbo datagram, so a large packet is never silently
# truncated into a corrupt tail.
RECV_BUFFER_BYTES = 1 << 21


@dataclass
class RtpEndpoint:
    """A bound RTP receive endpoint.

    Attributes:
        sock: The bound UDP socket carrying RTP.
        port: The port actually bound. Differs from the requested one only when
            0 was requested, which is how tests get an ephemeral port.
        rtcp_sock: The companion socket holding RTCP (``port + 1``), or None if
            it could not be bound. Never read from — see :func:`open_rtp_endpoint`.
    """

    sock: socket.socket
    port: int
    rtcp_sock: socket.socket | None = None

    def close(self) -> None:
        for s in (self.sock, self.rtcp_sock):
            if s is not None:
                with contextlib.suppress(OSError):
                    s.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def _join_multicast(sock: socket.socket, group: str, family: int) -> None:
    """Join a multicast group so the NIC actually delivers its traffic.

    Binding a multicast address is not enough: without an explicit membership
    the kernel filters the group out and the socket sits silent forever, which
    is indistinguishable from a sender that never started.
    """
    if family == socket.AF_INET6:
        mreq = socket.inet_pton(socket.AF_INET6, group) + struct.pack("@I", 0)
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_JOIN_GROUP, mreq)
    else:
        mreq = struct.pack("4sl", socket.inet_aton(group), socket.INADDR_ANY)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)


def open_rtp_endpoint(host: str, port: int, *, multicast: bool = False,
                      family: str = "ipv4",
                      bind_rtcp: bool = True) -> RtpEndpoint:
    """Bind a UDP socket to receive RTP, joining a multicast group if needed.

    Args:
        host: Bind address. ``0.0.0.0`` / ``::`` for every interface, or a
            multicast group to join.
        port: Port to bind. ``0`` asks the OS for an ephemeral one.
        multicast: Whether ``host`` is a group that must be joined.
        family: ``"ipv4"`` or ``"ipv6"``.
        bind_rtcp: Also occupy ``port + 1``. This is not speculative
            defensiveness — RTP senders conventionally emit RTCP to the odd
            companion port (RFC 3550 §11), and leaving it closed makes the OS
            answer every RTCP packet with an ICMP port-unreachable. Some senders
            treat that as the receiver having gone away and stop sending
            entirely, which presents as "the stream died after a second" with no
            error anywhere. ffmpeg's receiver binds both for the same reason.
            The socket is never read; it exists to swallow.

    Returns:
        A bound :class:`RtpEndpoint`. Close it, or use it as a context manager.

    Raises:
        OSError: if the bind fails (port in use, address not local, and so on).
    """
    af = socket.AF_INET6 if family == "ipv6" else socket.AF_INET
    sock = socket.socket(af, socket.SOCK_DGRAM)
    try:
        # Multicast groups are explicitly shareable between receivers, and a
        # unicast rebind after a recent close would otherwise hit TIME_WAIT.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        with contextlib.suppress(OSError, AttributeError):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, RECV_BUFFER_BYTES)

        # A multicast bind must listen on the wildcard address on some
        # platforms; the group membership is what selects the traffic.
        bind_host = "" if multicast else host
        sock.bind((bind_host, port))
        bound_port = sock.getsockname()[1]

        if multicast:
            _join_multicast(sock, host, af)

        rtcp_sock = None
        if bind_rtcp:
            rtcp_sock = _bind_rtcp(af, bind_host, bound_port, multicast, host)

        return RtpEndpoint(sock=sock, port=bound_port, rtcp_sock=rtcp_sock)
    except BaseException:
        sock.close()
        raise


def _bind_rtcp(af: int, bind_host: str, rtp_port: int,
               multicast: bool, group: str) -> socket.socket | None:
    """Occupy the RTCP companion port. Best effort — never fatal.

    Failing to grab it is not a reason to abandon a working RTP socket: another
    process may legitimately hold it, and plenty of senders never emit RTCP at
    all. The cost of missing it is the ICMP behavior described above, not a
    broken receive path.
    """
    rtcp = socket.socket(af, socket.SOCK_DGRAM)
    try:
        rtcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        rtcp.bind((bind_host, rtp_port + 1))
        if multicast:
            _join_multicast(rtcp, group, af)
    except OSError:
        rtcp.close()
        return None
    return rtcp
