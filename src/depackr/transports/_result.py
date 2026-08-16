# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Transport-neutral validation result.

:class:`StreamValidation` carries only what every transport has. Anything
specific to one hangs off a detail slot, so ``validate_whep_stream`` can land as
a sibling without either widening the core with fields that mean nothing to it
or inheriting RTSP's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..codec.capture import CaptureResult

if TYPE_CHECKING:
    from ..depacketize.stats import DepackStats


@dataclass
class WhepDetail:
    """WHEP session outcome — the HTTP and WebRTC half of the gate.

    Everything here is observable at the transport layer. Media counters are
    not: ``RtpDetail`` still carries those, populated from depackr's own
    ``DepackStats``, which is the entire reason the tap sits where it does.
    """

    #: Status of the POST that carried the offer. 201 is the success case.
    http_status: int | None = None
    #: Session resource from the ``Location`` header, resolved absolute.
    resource: str | None = None
    #: Where a refused redirect pointed, when one did.
    redirect_to: str | None = None
    #: Negotiated codec as the answer named it, e.g. ``"H265"``. Read from
    #: ``a=rtpmap`` rather than assumed — the server chooses.
    codec: str | None = None
    #: Payload type the answer assigned. Server-chosen and not necessarily
    #: the one we offered, which is why it is read back rather than reused.
    payload_type: int | None = None
    ice_state: str | None = None
    dtls_state: str | None = None
    #: Datagram count per payload type seen on the connection, every
    #: track not just ours. "Sent nothing" and "sent a track we did not
    #: select" are different faults and look identical without it.
    tracks_seen: dict | None = None


@dataclass
class RtspDetail:
    """RTSP handshake outcome — the DESCRIBE/SETUP half of the liveness gate."""

    describe_code: int | None = None
    describe_auth: str | None = None   # "none" / "basic" / "digest" / None
    setup_code: int | None = None
    setup_auth: str | None = None
    session_id: str | None = None


@dataclass
class RtpDetail:
    """RTP-layer packet accounting.

    Orthogonal to transport rather than specific to one: anything carrying RTP
    fills this in — RTSP interleaved over TCP today, RTP-direct and WHEP later.

    **The counters are not additive.** Two of them describe the *same events*
    from opposite sides:

    ``packets_missing`` counts gaps in the depacketized output — sequence
    numbers the stream moved past without ever emitting. Those bytes are absent
    from the result for good.

    ``packets_dropped_late`` counts packets that did physically arrive, but only
    after the reorder window had advanced past their slot. They are discarded
    rather than emitted out of order, because handing the reassembler a fragment
    from the wrong position in the bitstream corrupts the frame silently.

    So a stream reporting ``packets_missing=1, packets_dropped_late=1`` lost
    **one** packet's worth of data, not two. The packet turned up too late to
    use; the hole it left had already been counted. Reading those as two
    separate problems overstates the damage — and concluding from the late
    arrival that nothing was really lost understates it.

    ``packets_recovered`` is the happy counterpart: arrived out of order and the
    window *did* put it back in place. Recovered packets never contribute to
    ``packets_missing``. A jittery but healthy link shows ``recovered`` climbing
    with ``missing`` at zero; ``dropped_late`` climbing instead means the reorder
    window is too small for the path.
    """

    packets_missing: int = 0
    packets_recovered: int = 0
    packets_dropped_late: int = 0
    packets_duplicated: int = 0
    packets_from_other_sources: int = 0
    source_restarts: int = 0
    fragments_dropped: int = 0
    access_units: int = 0

    @classmethod
    def from_stats(cls, stats: DepackStats) -> RtpDetail:
        """Project the depacketizer's counters onto the public names.

        The internal names are diagnostic shorthand — ``packets_lost`` means
        "holes observed", which is not what a reader assumes. These are the
        names a caller sees without the source open, so the translation happens
        once, here, rather than leaking the shorthand.
        """
        return cls(
            packets_missing=stats.packets_lost,
            packets_recovered=stats.packets_reordered,
            packets_dropped_late=stats.packets_late,
            packets_duplicated=stats.packets_duplicated,
            packets_from_other_sources=stats.packets_wrong_ssrc,
            source_restarts=stats.source_resyncs,
            fragments_dropped=(stats.fragments_dropped_on_loss
                               + stats.fragments_truncated),
            access_units=stats.access_units,
        )

    @property
    def clean(self) -> bool:
        """True when nothing went missing, arrived too late, or was abandoned."""
        return not (self.packets_missing or self.packets_dropped_late
                    or self.fragments_dropped)


@dataclass
class StreamValidation:
    """Result of a ``validate_<transport>_stream()`` call.

    Only transport-neutral fields live here. RTSP handshake codes are on
    :attr:`rtsp`, RTP-layer counters on :attr:`rtp`.
    """

    url: str
    ok: bool                       # True iff the stream actually delivered data
    transport: str = ""            # "rtsp" | "rtp" | "whep"
    host: str = ""
    port: int = 0
    server: str | None = None      # peer identification, where the protocol offers it
    sdp: dict[str, Any] = field(default_factory=dict)   # parse_sdp output
    sdp_bytes: int = 0
    elapsed_ms: int = 0
    error: str | None = None       # populated on connection / protocol errors
    capture: CaptureResult | None = None  # inline frame capture (when requested)

    # Per-layer detail. Present only when that layer was actually exercised.
    rtsp: RtspDetail | None = None
    rtp: RtpDetail | None = None
    whep: WhepDetail | None = None
