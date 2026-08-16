# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Which containers can carry which video codec, and what to do when none can.

`clip` is a stream copy (`clip.py`), so the container either accepts the codec
as-is or the clip cannot be written. There is no third option that keeps the
promise: the only remaining escape would be re-encoding, and not re-encoding is
the property `clip` exists to have.

**Pure stdlib, deliberately.** The decision needs a codec name and a file
extension and nothing else, which means it can run *before* `require_capture()`
and before a single packet is read. Both are known up front, so spending a
capture window to discover the file cannot be written is avoidable — and the
refusal arrives in milliseconds instead of seconds.

The table is measured, not reasoned (`docs/transports.md` §26a): each pair was
remuxed for real and judged by reading the result back. The tempting
generalization is wrong in exactly one place — **libav copies VP9 into `.mp4`
and refuses VP8** — so "the VPx codecs need Matroska" would be a plausible
tidy-up that breaks VP9 for no reason.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

#: Container extensions each video codec can be stream-copied into, in
#: decreasing order of preference. First entry is what ``--auto`` picks.
#:
#: `.mkv` leads wherever it appears: it is the general-purpose container and it
#: carries audio codecs `.webm` will not, so an automatic choice made for a
#: video codec does not quietly constrain the audio track alongside it.
CONTAINERS_BY_CODEC: dict[str, tuple[str, ...]] = {
    "h264": (".mp4", ".mkv"),
    "hevc": (".mp4", ".mkv"),
    "mpeg4": (".mp4", ".mkv"),
    "mjpeg": (".mkv", ".mp4"),
    # No `.mp4`: libav refuses libvpx in the MP4 muxer outright. The first
    # video codec depackr carries with no MP4 path at all.
    "vp8": (".mkv", ".webm"),
    # `.mp4` *is* accepted for VP9 — measured, not assumed. Listed after
    # `.mkv` only because `--auto` prefers Matroska; a direct `.mp4` request
    # passes through untouched.
    "vp9": (".mkv", ".webm", ".mp4"),
    # AV1 was shipped refused for one phase on the belief that `av1C` could
    # not be attached. It can: the encoder-backed stream synthesizes a
    # correct one **from the declared codec-context dimensions**, which
    # `_video_stream` already sets from `_dimensions()`. See §26c — and the
    # correctness condition that route depends on, which
    # `test_muxer_extradata.py` pins.
    "av1": (".mp4", ".mkv", ".webm"),
}

#: Why a codec with no container is refused, when the reason is not simply
#: "nothing can carry it". Empty today: every codec depackr depacketizes has
#: a route. Kept because the distinction is real — a caller told "no
#: container can stream-copy X" when in fact every container would take it
#: goes looking for a container fix that does not exist — and because the
#: refusal machinery around it is exercised by the unknown-codec path.
#:
#: Any entry must fit the 120-character budget the transports truncate to.
_NO_ROUTE: dict[str, str] = {}


@dataclass(frozen=True)
class ContainerPlan:
    """What `clip` should write, or why it will not write anything.

    ``path`` is ``None`` whenever ``ok`` is false, so a caller that reads it
    without checking ``ok`` gets nothing rather than a plausible-looking name.
    """

    ok: bool
    path: str | None = None
    substituted: bool = False
    requested_ext: str = ""
    chosen_ext: str = ""
    error: str = ""


def _refuse(message: str) -> ContainerPlan:
    return ContainerPlan(ok=False, path=None, error=message)


def plan_container(codec_format: str, out_path: str, *,
                   auto: bool = False) -> ContainerPlan:
    """Decide the output container for ``codec_format`` writing to ``out_path``.

    Args:
        codec_format: PyAV codec name, as `clip` resolved it.
        out_path: The requested output file. Its extension picks the container.
        auto: Substitute a working container rather than refusing. Never
            re-encodes — a codec with no compatible container anywhere is
            still refused, which is the boundary that keeps ``--auto`` honest.

    Returns:
        A :class:`ContainerPlan`. ``ok`` false means nothing should be
        captured; ``error`` is written to fit the 120-character truncation the
        transports apply to error strings.
    """
    allowed = CONTAINERS_BY_CODEC.get(codec_format)
    if not allowed:
        # Unknown, or known-with-no-route. Both are refusals and `--auto`
        # escapes neither: there is nothing to substitute *to*, and the only
        # remaining move would be the re-encode this path does not do.
        return _refuse(_NO_ROUTE.get(
            codec_format, f"no container can stream-copy {codec_format}"))

    requested = os.path.splitext(out_path)[1].lower()

    if requested in allowed:
        return ContainerPlan(ok=True, path=out_path, substituted=False,
                             requested_ext=requested, chosen_ext=requested)

    if not auto:
        options = " ".join(e.lstrip(".") for e in allowed)
        if not requested:
            return _refuse(
                f"{codec_format}: no file extension — use {options}, or --auto")
        return _refuse(
            f"{codec_format} cannot be written to {requested.lstrip('.')} — "
            f"use {options}, or --auto")

    # Substitute. `splitext` handles both cases without a branch: it returns
    # ("/tmp/out", "") for an extension-less path, so this appends there and
    # replaces everywhere else — and a stem containing dots ("my.clip.mp4")
    # keeps all but the last.
    chosen = allowed[0]
    stem = os.path.splitext(out_path)[0]
    return ContainerPlan(ok=True, path=stem + chosen, substituted=True,
                         requested_ext=requested, chosen_ext=chosen)
