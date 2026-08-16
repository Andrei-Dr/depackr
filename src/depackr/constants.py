# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Shared protocol constants."""
from __future__ import annotations

# User-Agent that mirrors ffmpeg/libavformat. Many camera firmwares behave
# differently (or reject) unfamiliar clients; presenting the ffmpeg UA is the
# most broadly-compatible default. Override per call if you need to.
DEFAULT_USER_AGENT = "Lavf60.16.100"
DEFAULT_TRANSPORT = "RTP/AVP/TCP;unicast;interleaved=0-1"
DEFAULT_CONNECT_TIMEOUT = 3.0
DEFAULT_READ_TIMEOUT = 4.0
CRLF = "\r\n"

# Status codes returned on DESCRIBE that count as "route exists"
# (200 confirms; 401/403 means route probably exists but needs auth — caller
# decides how to treat). SETUP is stricter — only 200 counts as "playable".
ROUTE_EXISTS_CODES = {200, 401, 403}
SETUP_SUCCESS_CODES = {200}

# RFC 3551 static payload type → codec name (video only). Used when SDP omits
# a=rtpmap for a well-known static PT.
STATIC_VIDEO_PT_CODEC = {
    26: "JPEG",     # Motion JPEG
    32: "MPV",      # MPEG1/2 Video
    33: "MP2T",     # MPEG-2 Transport Stream
    34: "H263",     # H.263
}

# RFC 3551 static payload type → (codec name, clock rate, channels) for audio.
# Cameras lean on these far more than on the video ones: an audio section of
# `m=audio 0 RTP/AVP 0` with no a=rtpmap at all is common, and a parser that
# reads only rtpmap loses the track entirely on those sources.
STATIC_AUDIO_PT_CODEC = {
    0: ("PCMU", 8000, 1),
    8: ("PCMA", 8000, 1),
}
