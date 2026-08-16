# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""The one place that touches a private aiortc name.

aiortc handles ICE, DTLS and SRTP for WHEP. It does **not** get to handle
depacketization: its public receive API yields decoded frames, which would put
`RtpDetail` on a different footing for WHEP than every other transport, take
`lost_before` out of `FragmentReassembler`'s hands, and make `clip` impossible
since decoded frames can only be written back by re-encoding.

So we tap decrypted RTP before aiortc parses it, at

    RTCDtlsTransport._handle_rtp_data(data: bytes, arrival_time_ms: int)

which is called with the output of ``self._rx_srtp.unprotect(data)``. Raw bytes,
one caller, sole RTP path — the full reasoning is in ``docs/transports.md``
§11a. Isolating it here means an aiortc upgrade breaks one small module rather
than the transport.

**Override, do not delegate.** Letting aiortc's own receive path continue starts
a decoder thread and fills two unbounded queues (`RemoteStreamTrack._queue` and
the receiver's decoder queue) that a depackr caller never drains. That is a
leak, not a slow drift. What the override forfeits — NACK, PLI and receiver
reports — is stated in §11b; it is a real trade, not an oversight.

**The failure mode is silence.** If a future aiortc renames or reroutes the
seam, an override simply never runs: no exception, no traceback, a WHEP capture
that returns zero packets and looks exactly like a dead camera. Hence
:func:`require_whep`, which is called before a session is built and fails with
the version and the seam name in the message.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Self

#: The private method we override. Named once so the guard, the tap and the
#: tests cannot drift apart, and so a grep for the seam finds every user.
SEAM_ATTR = "_handle_rtp_data"

_INSTALL_HINT = "pip install 'depackr[whep]'"


def _dtls_transport_class():
    from aiortc.rtcdtlstransport import RTCDtlsTransport
    return RTCDtlsTransport


def seam_is_intact() -> bool:
    """Whether the tap point still exists on the installed aiortc."""
    try:
        return hasattr(_dtls_transport_class(), SEAM_ATTR)
    except ImportError:
        return False


def require_whep() -> None:
    """Assert the ``[whep]`` extra is installed and the tap point is present.

    Raises:
        RuntimeError: aiortc is missing, or its internals moved. Deliberately
            not ``ImportError`` — this is a hard stop that should reach the
            user intact, the same reasoning as :mod:`depackr.codec._deps`.
    """
    try:
        transport_cls = _dtls_transport_class()
    except ImportError as e:
        raise RuntimeError(
            f"depackr WHEP requires the [whep] extra: {_INSTALL_HINT}"
        ) from e

    if not hasattr(transport_cls, SEAM_ATTR):
        import aiortc
        version = getattr(aiortc, "__version__", "unknown")
        raise RuntimeError(
            f"depackr taps RTCDtlsTransport.{SEAM_ATTR} for decrypted RTP, and "
            f"aiortc {version} does not have it. The tap has moved; see "
            f"docs/transports.md §11a. Refusing to continue, because an "
            f"override that is never called returns an empty stream rather "
            f"than an error."
        )


class WhepTap:
    """Divert decrypted RTP from one transport instance into ``sink``.

    Args:
        transport: The ``RTCDtlsTransport`` to tap, reached through the public
            ``RTCRtpReceiver.transport`` property.
        sink: Called with each decrypted RTP datagram, on the event loop
            thread. It must be cheap and must not block — appending to a list
            is the intended shape. See §11c on the threading contract.

    Patching is **per instance**, not on the class: two concurrent captures
    must not feed each other's sink, and nothing else in the process should
    inherit the override.
    """

    __slots__ = ("_installed", "_original", "_sink", "_transport")

    def __init__(self, transport, sink: Callable[[bytes], None]):
        self._transport = transport
        self._sink = sink
        self._original = None
        self._installed = False

    def install(self) -> Self:
        """Replace the seam on this instance. Returns self for chaining."""
        if self._installed:
            return self
        original = getattr(self._transport, SEAM_ATTR, None)
        if original is None:
            raise RuntimeError(
                f"transport has no {SEAM_ATTR} to tap — expected an aiortc "
                f"RTCDtlsTransport; see docs/transports.md §11a"
            )
        self._original = original

        sink = self._sink

        async def _tap(data: bytes, arrival_time_ms: int = 0) -> None:
            # Deliberately terminal: nothing is forwarded to aiortc's receive
            # path. `arrival_time_ms` is accepted and dropped — timing comes
            # from RTP timestamps, which is what makes a clip's PTS meaningful
            # (§9), not from when a datagram happened to land.
            sink(data)

        # Instance attribute shadows the bound class method for `self.x(...)`.
        setattr(self._transport, SEAM_ATTR, _tap)
        self._installed = True
        return self

    def remove(self) -> None:
        """Restore the original method. Safe to call more than once."""
        if not self._installed:
            return
        try:
            delattr(self._transport, SEAM_ATTR)
        except AttributeError:
            setattr(self._transport, SEAM_ATTR, self._original)
        self._installed = False

    def __enter__(self) -> Self:
        return self.install()

    def __exit__(self, *exc) -> None:
        self.remove()


#: The RTCP seam, alongside :data:`SEAM_ATTR`. Read out of the installed aiortc
#: rather than assumed symmetric with the RTP one — it takes a single argument
#: where the RTP seam takes two, and it must be treated differently (below).
RTCP_SEAM_ATTR = "_handle_rtcp_data"


class WhepRtcpTap:
    """Observe decrypted RTCP on one transport **without taking it away**.

    The opposite call from :class:`WhepTap`, and the asymmetry is deliberate.
    The RTP override has to be terminal because aiortc's receive path starts a
    decoder thread and fills two unbounded queues nobody drains (§11b). Its
    RTCP path does no such thing — ``RTCRtpReceiver._handle_rtcp_packet`` records
    a stats object and returns — so there is nothing to gain by swallowing it,
    and letting it run keeps the connection's own bookkeeping consistent.

    So this chains: the sink sees the bytes, then aiortc handles them as usual.

    Args:
        transport: The ``RTCDtlsTransport`` to observe.
        sink: Called with each decrypted RTCP datagram on the event loop
            thread. Must be cheap and must not raise — an exception here would
            surface on the loop and take the session down over a sync hint.
    """

    __slots__ = ("_installed", "_original", "_sink", "_transport")

    def __init__(self, transport, sink: Callable[[bytes], None]):
        self._transport = transport
        self._sink = sink
        self._original = None
        self._installed = False

    def install(self) -> Self:
        if self._installed:
            return self
        original = getattr(self._transport, RTCP_SEAM_ATTR, None)
        if original is None:
            # Not fatal, unlike the RTP seam. Losing RTCP costs exact A/V sync,
            # which falls back to arrival-order anchoring; losing RTP costs the
            # capture. Different stakes, different response.
            return self
        self._original = original
        sink = self._sink

        async def _tap(data: bytes) -> None:
            try:
                sink(data)
            except Exception:
                # A malformed report must not reach the event loop as an
                # exception. Sync degrades; the session does not.
                pass
            await original(data)

        setattr(self._transport, RTCP_SEAM_ATTR, _tap)
        self._installed = True
        return self

    def remove(self) -> None:
        if not self._installed:
            return
        try:
            delattr(self._transport, RTCP_SEAM_ATTR)
        except AttributeError:
            setattr(self._transport, RTCP_SEAM_ATTR, self._original)
        self._installed = False
