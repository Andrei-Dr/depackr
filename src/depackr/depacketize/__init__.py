# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Transport-agnostic RTP depacketization core (pure stdlib).

Any source of RTP packets feeds these primitives — RTSP interleaved TCP today,
UDP or decrypted SRTP later — so nothing here imports from
``depackr.transports``.

The canonical path is::

    stats = DepackStats()
    for unit in iter_access_units(interleaved_source(raw, stats=stats),
                                  "h264", stats=stats):
        ...

:func:`depacketize` remains as a convenience over that for callers who want one
flat elementary stream, but the access-unit path is what carries timestamps,
keyframe flags and loss information.
"""
from __future__ import annotations

from .access import AccessUnit
from .bitstream import (
    detect_codec_from_rtp,
    diagnose_rtp,
    iter_rtp_payloads,
    split_nalus,
)
from .codecs import (
    PYAV_CODEC_NAMES,
    SDP_TO_PYAV,
    depacketize,
    depacketize_packets,
    iter_access_units,
)
from .packet import RtpPacket, parse_rtp_packet
from .reassembly import MAX_FU_BYTES, FragmentReassembler
from .source import DEFAULT_REORDER_WINDOW, datagram_source, interleaved_source
from .stats import DepackStats, get_last_stats

__all__ = [
    # access units — the canonical output
    "AccessUnit",
    "iter_access_units",
    # packet model + sources — the canonical input
    "RtpPacket",
    "parse_rtp_packet",
    "interleaved_source",
    "datagram_source",
    "DEFAULT_REORDER_WINDOW",
    # reassembly
    "FragmentReassembler",
    "MAX_FU_BYTES",
    # flat-bytes convenience
    "depacketize",
    "depacketize_packets",
    # diagnostics + bitstream helpers
    "diagnose_rtp",
    "detect_codec_from_rtp",
    "iter_rtp_payloads",
    "split_nalus",
    "DepackStats",
    "get_last_stats",
    # codec name tables
    "PYAV_CODEC_NAMES",
    "SDP_TO_PYAV",
]
