# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Transport-specific session + validation (the only transport-coupled layer).

Each transport exposes a ``validate_<transport>_stream`` entrypoint returning
the shared :class:`StreamValidation`. Add a new transport as a sibling module
here; everything below (depacketize/codec/net) is reused, not forked.
"""
from __future__ import annotations

from ._result import RtpDetail, RtspDetail, StreamValidation, WhepDetail
from ._rtsp_wire import RTSPSession
from .rtp import clip_rtp_stream, validate_rtp_stream
from .rtsp import clip_rtsp_stream, discover_rtsp_paths, validate_rtsp_stream
from .whep import clip_whep_stream, validate_whep_stream

__all__ = [
    "RTSPSession",
    "RtpDetail",
    "RtspDetail",
    "WhepDetail",
    "StreamValidation",
    "clip_rtp_stream",
    "clip_rtsp_stream",
    "clip_whep_stream",
    "discover_rtsp_paths",
    "validate_rtp_stream",
    "validate_rtsp_stream",
    "validate_whep_stream",
]
