# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""SDP parsing + control-URL resolution.

Shared across transports — WebRTC negotiates via SDP offer/answer, so this is
genuinely cross-transport, not RTSP-only.
"""
from __future__ import annotations

from typing import Any

from ..constants import STATIC_AUDIO_PT_CODEC, STATIC_VIDEO_PT_CODEC


def parse_sdp(body: str) -> dict[str, Any]:
    """Parse an SDP body into a structured dict.

    Enhancements over a naive parser:
      1. Static RFC 3551 payload types (e.g. PT=33 MP2T) get codec.name
         populated automatically when no a=rtpmap: is present.
      2. Accurate m-line preservation (port/protocol/payload_type).
      3. Tolerant of \\r-only or \\n-only line endings.

    Returns:
        {
          "server_info": {"origin": {server, session_id, session_version, ip}} or {},
          "video": {port, protocol, payload_type, format_params, flags,
                    codec: {name, clock_rate}, resolution, control (optional)} or absent,
          "audio": similar or absent,
          "_sort_key": int  # video width, or -1 if no video/resolution
        }

    Returns {} if body is empty or malformed.
    """
    if not body or "=" not in body:
        return {}

    result: dict[str, Any] = {"server_info": {}}
    current_media: str | None = None

    for raw_line in body.splitlines():
        line = raw_line.strip().rstrip("\r")
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")

        if key == "o":  # origin: o=StreamingServer 123 456 IN IP4 198.51.100.23
            parts = value.split()
            if len(parts) >= 6:
                result["server_info"]["origin"] = {
                    "server": parts[0],
                    "session_id": parts[1],
                    "session_version": parts[2],
                    "ip": parts[5],
                }
        elif key == "m":  # m=video 0 RTP/AVP 96
            parts = value.split()
            if len(parts) >= 4:
                media_type = parts[0]
                current_media = media_type
                result[media_type] = {
                    "port": parts[1],
                    "protocol": parts[2],
                    "payload_type": parts[3],
                    "format_params": {},
                    "rtpmaps": {},
                    "flags": [],
                }
            else:
                current_media = None
        elif key == "a" and current_media and current_media in result:
            result[current_media]["flags"].append(value)
            if ":" in value:
                attr_key, attr_value = value.split(":", 1)
                if attr_key == "fmtp":
                    # a=fmtp:<pt> key=value;key=value
                    parts = attr_value.split(" ", 1)
                    if len(parts) == 2:
                        for param in parts[1].split(";"):
                            param = param.strip()
                            if "=" in param:
                                k, v = param.split("=", 1)
                                result[current_media]["format_params"][k.strip()] = v.strip()
                elif attr_key == "rtpmap":
                    # a=rtpmap:<pt> <codec>/<clock>[/<channels>]
                    #
                    # Only the rtpmap for *this* media's payload type counts.
                    # Taking whichever line came last reported the first PT
                    # beside the last codec whenever a section listed more
                    # than one — so a WebRTC answer carrying a retransmission
                    # entry described itself as "rtx", and one keeping both
                    # offered codecs handed H.264 packets to the HEVC
                    # depacketizer. RTSP sections carry a single rtpmap and
                    # are unaffected either way.
                    parts = attr_value.split(" ", 1)
                    if len(parts) == 2:
                        codec_parts = parts[1].split("/")
                        if len(codec_parts) >= 2:
                            codec = {
                                "name": codec_parts[0],
                                "clock_rate": int(codec_parts[1]) if codec_parts[1].isdigit() else 0,
                            }
                            if current_media == "audio" and len(codec_parts) > 2 and codec_parts[2].isdigit():
                                codec["channels"] = int(codec_parts[2])
                            # Every payload type, not just the m-line's first.
                            # A WebRTC answer lists one entry per H.264
                            # profile and transmits on whichever matches its
                            # publisher, so a caller that can only see the
                            # first binds to a payload type carrying nothing.
                            if parts[0].isdigit():
                                result[current_media]["rtpmaps"][int(parts[0])] = dict(codec)
                            if parts[0] == result[current_media].get("payload_type"):
                                result[current_media]["codec"] = codec
                elif attr_key == "framesize":
                    # a=framesize:<pt> <w>-<h>
                    parts = attr_value.split(" ", 1)
                    if len(parts) == 2:
                        dims = parts[1].split("-")
                        if len(dims) == 2 and dims[0].isdigit() and dims[1].isdigit():
                            result[current_media]["resolution"] = {
                                "width": int(dims[0]),
                                "height": int(dims[1]),
                            }
                elif attr_key == "control":
                    # a=control:<uri-or-relative>
                    result[current_media]["control"] = attr_value.strip()
                elif attr_key == "ptime":
                    try:
                        result[current_media]["ptime"] = int(attr_value.strip())
                    except ValueError:
                        pass

    # Static-PT codec resolution (RFC 3551) — fill in codec.name when no
    # a=rtpmap was present but the payload type has a well-known implicit codec.
    if "video" in result and "codec" not in result["video"]:
        try:
            pt = int(result["video"].get("payload_type", "-1"))
        except ValueError:
            pt = -1
        if pt in STATIC_VIDEO_PT_CODEC:
            # No clock_rate known for static PTs (varies), use 90000 as RTP video default
            result["video"]["codec"] = {"name": STATIC_VIDEO_PT_CODEC[pt], "clock_rate": 90000, "static_pt": True}

    # Same for audio, where it matters more — PT 0 and 8 are bound by RFC 3551
    # to PCMU and PCMA at a known rate, and camera SDP routinely omits the
    # rtpmap for them. Unlike video, the rate is not a guess.
    if "audio" in result and "codec" not in result["audio"]:
        try:
            pt = int(result["audio"].get("payload_type", "-1"))
        except ValueError:
            pt = -1
        if pt in STATIC_AUDIO_PT_CODEC:
            name, rate, channels = STATIC_AUDIO_PT_CODEC[pt]
            codec = {"name": name, "clock_rate": rate, "channels": channels,
                     "static_pt": True}
            result["audio"]["codec"] = codec
            result["audio"].setdefault("rtpmaps", {})[pt] = dict(codec)

    # Cleanup: drop empty format_params
    for media_type in ("video", "audio"):
        if media_type in result and not result[media_type].get("format_params"):
            result[media_type].pop("format_params", None)

    # Sort key: video width descending
    if "video" in result and "resolution" in result["video"]:
        result["_sort_key"] = result["video"]["resolution"]["width"]
    else:
        result["_sort_key"] = -1

    return result


def resolve_control_url(sdp: dict[str, Any], base_url: str,
                        media: str = "video") -> str | None:
    """Resolve a track's a=control URL against the DESCRIBE base URL.

    control can be:
      - "*" or missing → use base_url as-is (aggregate control)
      - absolute "rtsp://..." → return verbatim
      - relative "trackID=0" or "track1" → append to base_url (slash-aware)

    Args:
        sdp: Result of parse_sdp().
        base_url: The URL used in the DESCRIBE (scheme://host:port/path).
        media: Which m-section to resolve. ``"video"`` keeps the historical
            behavior, including falling back to the aggregate URL.

    Returns:
        Resolved SETUP target URL, or ``None`` when a non-video track was asked
        for and the SDP has no such section. Absence is reported rather than
        defaulted, because falling back to the aggregate URL for audio would
        SETUP the video track a second time and look like it worked.
    """
    section = sdp.get(media)
    if media != "video" and not section:
        return None
    control = (section or {}).get("control")
    if not control or control == "*":
        if media != "video":
            # An audio section with no control URL cannot be SETUP separately;
            # the aggregate URL means the presentation, which is the video.
            return None
        return base_url
    if control.startswith("rtsp://"):
        return control
    # Relative — append, normalizing the slash boundary
    if base_url.endswith("/"):
        return base_url + control.lstrip("/")
    return base_url + "/" + control.lstrip("/")
