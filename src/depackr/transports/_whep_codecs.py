# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Which codecs WHEP negotiates, and teaching aiortc the ones it lacks.

aiortc ships **VP8 and H.264** for video and nothing else. depackr's WHEP scope
is every codec it already depacketizes and can receive — see
``docs/transports.md`` §15a. The two lists overlap without either containing
the other, so this module does two jobs:

**Add the missing codecs — H.265, VP9 and AV1.** Not because reception needs it:
the tap sits below routing, so every decrypted packet reaches us whatever the
payload type, registered or not. The registry entry buys exactly one thing —
the codec appearing in the SDP offer, so the server agrees to send it. aiortc
having no *decoder* for either is irrelevant because we never let it decode;
``get_decoder`` is called lazily inside the decoder worker on a queue the
override never feeds.

They differ only in confidence. H.265 over WHEP has no upstream precedent
(§15a); VP9 and AV1 are codecs every browser speaks, absent from aiortc's
table for no reason but scope, so registering them carries none of H.265's
risk.

**Keep VP8, and keep the list closed.** VP8 is the one video codec in scope
aiortc already ships, so it needs no registry patch — only a place in
:data:`WHEP_CODECS`. The general rule is what matters: the offer carries what
depackr can depacketize and nothing else. A codec aiortc advertises and we
cannot read would give us a stream we receive perfectly and cannot use — a
capture-time failure after every protocol step succeeded. Constraining the
offer makes that unrepresentable rather than merely detectable. ``audio/G722``
is the live example today (see :data:`WHEP_AUDIO_CODECS`).

A caution about :func:`register_h265`: ``aiortc.codecs.CODECS`` is a
process-global, so this mutates state shared with anything else in the
interpreter using aiortc. It is idempotent and additive, and it never removes
or reorders what is already there — but it is a real side effect and callers
should know they are causing it.
"""
from __future__ import annotations

from typing import Any

#: SDP mime types aiortc has no constant for, because it has no support.
H265_MIME = "video/H265"
VP9_MIME = "video/VP9"
AV1_MIME = "video/AV1"

#: Codecs that must be appended to aiortc's registry before they can be
#: offered. Checked against the live table rather than trusted: see
#: `test_the_registration_set_matches_what_aiortc_actually_lacks`.
_NEEDS_REGISTRATION = frozenset({H265_MIME, VP9_MIME, AV1_MIME})

#: What a WHEP session may negotiate, in decreasing order of preference. The
#: set is "what depackr can depacketize off this wire", not "what aiortc can
#: carry" — the two differ in both directions.
#:
#: H.264 leads on interop: it is the codec every WHEP server speaks and the one
#: with an upstream precedent. VP8 follows — equally native to aiortc, but a
#: server offering both is likelier to be tuned for H.264. VP9 then AV1:
#: spoken by every browser but absent from aiortc's table, so each costs a
#: registry append. H.265 is last because depackr is first to attempt it
#: (§15a).
WHEP_CODECS = ("video/H264", "video/VP8", VP9_MIME, AV1_MIME, H265_MIME)

#: The audio equivalent, and it is a shorter list than aiortc's for the same
#: reason WHEP_CODECS is: aiortc also advertises ``audio/G722``, which depackr
#: has no depacketizer for. Leaving it in the offer would let a server pick a
#: codec we receive perfectly and cannot read.
#:
#: Opus leads because it is what a WHEP server actually speaks — it is aiortc's
#: native audio codec the way H.264 is its native video one — and because it is
#: on the copy rung of the output ladder, so an Opus track reaches the container
#: without being re-encoded.
WHEP_AUDIO_CODECS = ("audio/opus", "audio/PCMU", "audio/PCMA")

#: RTP dynamic payload types (RFC 3551 §6). Above this there is nowhere to put
#: a codec, and emitting one anyway produces an offer no server can parse.
_DYNAMIC_PT_MAX = 127

_VIDEO_CLOCK_RATE = 90000


def _codecs_registry() -> dict[str, list[Any]]:
    from aiortc.codecs import CODECS
    return CODECS


def _next_payload_type(registry: dict[str, list[Any]], mime: str) -> int:
    """One above every payload type currently registered, for any media kind.

    Scanning audio as well is not defensive padding: WebRTC negotiates BUNDLE,
    which shares one payload-type space across the whole session, and aiortc
    already places ``audio/opus`` at 96 — inside the dynamic range video uses.

    Derived rather than hardcoded because the answer is only stable until
    aiortc adds a codec. A hardcoded value would then produce a duplicate
    payload type in our offer, which is an interop failure no test of ours
    would notice.
    """
    used = [c.payloadType for entries in registry.values() for c in entries]
    nxt = max(used, default=95) + 1
    if nxt > _DYNAMIC_PT_MAX:
        raise RuntimeError(
            f"no free RTP payload type for {mime}: the dynamic range ends at "
            f"{_DYNAMIC_PT_MAX} and {sorted(used)} is already allocated"
        )
    return nxt


def register_video_codec(mime: str) -> int:
    """Add a video codec to aiortc's table under a free payload type. Idempotent.

    Args:
        mime: SDP mime type, e.g. ``video/H265`` or ``video/VP9``.

    Returns:
        The payload type the codec is registered under.

    Raises:
        RuntimeError: The dynamic payload-type range is exhausted.

    Registers a ``video/rtx`` partner alongside it, because every entry
    ``init_codecs()`` creates is a pair — codec at ``pt``, retransmission at
    ``pt + 1`` carrying ``apt``. A lone codec is a table shape aiortc has never
    contained, and is not worth being the first to try.

    Generic rather than one function per codec: H.265 and VP9 need byte-for-byte
    the same treatment, and two near-identical registrars is how the second one
    silently stops matching the first.
    """
    from aiortc.rtcrtpparameters import (
        RTCRtcpFeedback,
        RTCRtpCodecParameters,
    )

    registry = _codecs_registry()
    for codec in registry["video"]:
        if codec.mimeType == mime:
            return codec.payloadType     # already registered; adding again
                                          # would burn two more payload types

    payload_type = _next_payload_type(registry, mime)
    registry["video"].extend([
        RTCRtpCodecParameters(
            mimeType=mime,
            clockRate=_VIDEO_CLOCK_RATE,
            payloadType=payload_type,
            # Mirrors what aiortc attaches to its own video codecs. We never
            # send NACK or PLI ourselves (§11b), but advertising the same
            # feedback set keeps the offer shaped like every other one a
            # server sees, which is not the place to be unusual.
            rtcpFeedback=[
                RTCRtcpFeedback(type="nack"),
                RTCRtcpFeedback(type="nack", parameter="pli"),
                RTCRtcpFeedback(type="goog-remb"),
            ],
            parameters={},
        ),
        RTCRtpCodecParameters(
            mimeType="video/rtx",
            clockRate=_VIDEO_CLOCK_RATE,
            payloadType=payload_type + 1,
            parameters={"apt": payload_type},
        ),
    ])
    return payload_type


def register_h265() -> int:
    """Add H.265 to aiortc's video codec table. Idempotent."""
    return register_video_codec(H265_MIME)


def register_vp9() -> int:
    """Add VP9 to aiortc's video codec table. Idempotent.

    Needed for the same reason H.265 is and for no other: aiortc ships VP8 and
    H.264 only, so without this VP9 never enters the offer and a VP9-only
    server has nothing to answer with. Unlike H.265 there is no
    implementation risk on the far side — every browser speaks VP9 — the
    gap is purely aiortc's table.
    """
    return register_video_codec(VP9_MIME)


def register_offer_codecs() -> None:
    """Register every codec :data:`WHEP_CODECS` names that aiortc lacks.

    One call site for the whole set, so adding a codec to ``WHEP_CODECS`` and
    forgetting to register it cannot happen: the offer path calls this, and it
    is driven by the same tuple the offer is filtered against.
    """
    for mime in WHEP_CODECS:
        if mime in _NEEDS_REGISTRATION:
            register_video_codec(mime)


def audio_codec_preferences() -> list[Any]:
    """The capabilities a WHEP *audio* transceiver should be constrained to.

    Same rule and same reason as :func:`codec_preferences`: offer only what
    depackr can depacketize, so an unreadable answer is unrepresentable rather
    than merely detectable. G.722 is the one dropped here.
    """
    from aiortc.rtcrtpreceiver import RTCRtpReceiver

    available = RTCRtpReceiver.getCapabilities("audio").codecs
    return [codec for mime in WHEP_AUDIO_CODECS
            for codec in available if codec.mimeType == mime]


def codec_preferences() -> list[Any]:
    """The capabilities a WHEP transceiver should be constrained to.

    Filters aiortc's advertised video capabilities down to
    :data:`WHEP_CODECS`, in that order. Anything depackr cannot depacketize is
    left out of the offer entirely rather than detected in the answer.

    Call :func:`register_h265` first if H.265 is wanted; this reports what is
    available, it does not register.

    Every matching capability is kept, not one per mime type. aiortc
    advertises H.264 **twice** — ``profile-level-id`` ``42001f`` and
    ``42e01f`` — and collapsing them to one silently narrows interop with a
    server that speaks only the profile that got dropped. Order within a codec
    is aiortc's; order between codecs is :data:`WHEP_CODECS`.

    ``video/rtx`` is deliberately absent. :func:`register_h265` keeps the
    registry's codec/rtx pairing intact, but retransmission is not something
    depackr requests — the tap forfeits NACK (§11b) — and advertising a
    capability we never exercise invites a server to rely on it.
    """
    from aiortc.rtcrtpreceiver import RTCRtpReceiver

    available = RTCRtpReceiver.getCapabilities("video").codecs
    return [codec for mime in WHEP_CODECS
            for codec in available if codec.mimeType == mime]
