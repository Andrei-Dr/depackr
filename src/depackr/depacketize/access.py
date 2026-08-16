# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Access units — decodable frames with timestamps, not one flat blob.

An :class:`AccessUnit` is what a muxer or a decoder actually wants: the bytes of
one frame, the RTP timestamp to derive its PTS from, whether it can be decoded
standalone, and whether packet loss touched it.

**Boundary detection is per codec.** There is deliberately no shared "split the
stream into AUs" function here, because there is no single correct rule and a
shared one is something MPEG-4 could be quietly routed through:

- H.264 / H.265 / MJPEG use :class:`NalAccessUnitAssembler` below — marker bit,
  or a timestamp change.
- MPEG-4 Part 2 must scan for VOP start codes (RFC 3016). Cameras set the
  marker inconsistently and one VOP can legally span several packets sharing a
  timestamp, so the marker/ts rule both under- and over-splits it.

Each depacketizer owns its own boundary logic and yields ``AccessUnit``
directly, which makes the wrong rule structurally unreachable rather than
merely discouraged.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AccessUnit:
    """One decodable unit of video.

    Attributes:
        timestamp: RTP timestamp of the unit, on the media clock. The clock
            rate is not on the wire — it comes from SDP ``a=rtpmap`` (90000 for
            video by convention). ``pts = unwrap(timestamp) - first_timestamp``.
        data: Annex-B elementary stream for the NAL codecs and MPEG-4; a
            complete JFIF file for MJPEG.
        keyframe: Decodable without reference to any earlier unit — H.264 IDR,
            H.265 IDR/CRA, MPEG-4 I-VOP, or any MJPEG frame.
        complete: ``False`` if packet loss touched this unit. Conservative by
            design: a hole at a unit boundary marks *both* neighbors, because
            which side the missing packets belonged to is unknowable. A caller
            muxing a clip should drop incomplete units rather than write
            garbage; a caller grabbing a snapshot should prefer a complete
            keyframe.
    """

    timestamp: int
    data: bytes
    keyframe: bool
    complete: bool


class NalAccessUnitAssembler:
    """Groups NAL units into access units for the NAL-based codecs.

    Boundary is the RTP marker bit **or** a timestamp change. Both are needed,
    not one as a fallback for the other: the marker is the spec signal
    (RFC 6184 §5.1, RFC 7798 §4.1), but plenty of cameras never set it — the
    ``probe`` subcommand reports exactly that as ``marker bit set: 0/N`` — and
    conversely some encoders reuse a timestamp across consecutive frames.

    Args:
        keyframe_types: NAL type values that make a unit a keyframe.
        type_of: Extracts the NAL type from a NAL unit's first bytes.
    """

    __slots__ = ("_buf", "_complete", "_keyframe", "_keyframe_types", "_ts", "_type_of")

    def __init__(self, keyframe_types: frozenset[int],
                 type_of: Callable[[bytes], int]):
        self._keyframe_types = keyframe_types
        self._type_of = type_of
        self._buf = bytearray()
        self._ts: int | None = None
        self._keyframe = False
        self._complete = True

    @property
    def pending(self) -> bool:
        return bool(self._buf)

    def add(self, nalus: list[bytes], annex_b: bytes, timestamp: int,
            damaged: bool) -> AccessUnit | None:
        """Append NALs to the current unit.

        Returns a finished :class:`AccessUnit` when ``timestamp`` shows the
        previous one ended.

        Args:
            nalus: The NAL units being appended, for keyframe classification.
            annex_b: Those same NALs already framed with start codes.
            timestamp: RTP timestamp of the packet that carried them.
            damaged: Whether loss touched the packet that carried them.
        """
        finished = None
        if self._ts is not None and timestamp != self._ts:
            if damaged:
                # The hole straddles the boundary; which side lost packets is
                # unknowable, so neither neighbor may claim to be complete.
                self._complete = False
            finished = self.flush()
        self._ts = timestamp
        if damaged:
            self._complete = False
        self._buf.extend(annex_b)
        for nalu in nalus:
            if self._type_of(nalu) in self._keyframe_types:
                self._keyframe = True
        return finished

    def mark_damaged(self) -> None:
        """Record that a unit belonging to this AU was dropped.

        Called when reassembly abandons a fragment: there is no NAL to append,
        so the AU would otherwise never learn it is missing one.
        """
        self._complete = False

    def flush(self) -> AccessUnit | None:
        """Close the current unit and return it, or ``None`` if empty."""
        if not self._buf:
            self._ts = None
            self._keyframe = False
            self._complete = True
            return None
        unit = AccessUnit(
            timestamp=self._ts or 0,
            data=bytes(self._buf),
            keyframe=self._keyframe,
            complete=self._complete,
        )
        self._buf = bytearray()
        self._ts = None
        self._keyframe = False
        self._complete = True
        return unit
