# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""The codec x container compatibility policy (`docs/transports.md` §26b).

Pure-stdlib tests: the policy decides from a codec name and a file extension,
so none of this needs PyAV or a wire. That is the point of the split — the
refusal has to be reachable *before* `require_capture()` and before a capture
window is spent.
"""
from __future__ import annotations

import pytest

from depackr.codec._container import (
    _NO_ROUTE,
    CONTAINERS_BY_CODEC,
    ContainerPlan,
    plan_container,
)

# ── the refusal ──────────────────────────────────────────────────────────────

def test_vp8_into_mp4_is_refused():
    plan = plan_container("vp8", "/tmp/out.mp4", auto=False)

    assert plan.ok is False
    assert plan.path is None


def test_the_refusal_names_the_containers_that_work_and_the_flag():
    """A refusal that does not say what to do instead is a dead end.

    Asserted on content rather than an exact string so wording can change,
    but the three load-bearing facts cannot go missing.
    """
    plan = plan_container("vp8", "/tmp/out.mp4", auto=False)

    assert "mkv" in plan.error
    assert "webm" in plan.error
    assert "--auto" in plan.error


def test_the_refusal_message_fits_the_transport_truncation():
    """Transports render errors through `str(e)[:120]`.

    A message longer than that is silently cut mid-sentence — this bit once
    already, on the `[capture]` dependency hint, and the fix was asserting the
    fit rather than remembering it.
    """
    plan = plan_container("vp8", "/tmp/out.mp4", auto=False)

    assert len(plan.error) <= 120, f"{len(plan.error)} chars: {plan.error}"


# ── what is allowed straight through ─────────────────────────────────────────

@pytest.mark.parametrize("codec,ext", [
    ("vp8", ".mkv"), ("vp8", ".webm"),
    ("vp9", ".mp4"), ("vp9", ".mkv"), ("vp9", ".webm"),
    ("h264", ".mp4"), ("h264", ".mkv"),
    ("hevc", ".mp4"), ("mjpeg", ".mkv"),
])
def test_compatible_pairs_pass_through_unchanged(codec, ext):
    plan = plan_container(codec, f"/tmp/out{ext}", auto=False)

    assert plan.ok is True
    assert plan.path == f"/tmp/out{ext}"
    assert plan.substituted is False


def test_vp9_into_mp4_is_allowed_because_it_was_measured_not_assumed():
    """VP8 and VP9 are not interchangeable here.

    The obvious generalization — "the VPx codecs need Matroska" — is wrong:
    libav copies VP9 into `.mp4` and refuses VP8. Measured in §26a, and worth
    its own test because a tidy-up that unified the two rows would be a
    regression no other test would catch.
    """
    assert plan_container("vp9", "/tmp/o.mp4", auto=False).ok is True
    assert plan_container("vp8", "/tmp/o.mp4", auto=False).ok is False


# ── --auto ───────────────────────────────────────────────────────────────────

def test_auto_substitutes_the_container_and_says_so():
    plan = plan_container("vp8", "/tmp/out.mp4", auto=True)

    assert plan.ok is True
    assert plan.path == "/tmp/out.mkv"
    assert plan.substituted is True
    assert plan.requested_ext == ".mp4"
    assert plan.chosen_ext == ".mkv"


def test_auto_writes_the_corrected_extension_never_a_lying_one():
    """`.mp4` holding Matroska bytes is the outcome this forbids.

    The file name changes with the format. A player picking a demuxer by
    extension gets the right one, and a file that says `.mp4` is an MP4.
    """
    plan = plan_container("vp8", "/tmp/clip.mp4", auto=True)

    assert plan.path.endswith(".mkv")
    assert not plan.path.endswith(".mp4")


def test_auto_leaves_a_compatible_target_alone():
    """`--auto` is an escape hatch, not a preference. It must not rewrite a
    request that already works — a user asking for `.mkv` gets `.mkv`."""
    plan = plan_container("vp8", "/tmp/out.mkv", auto=True)

    assert plan.ok is True
    assert plan.path == "/tmp/out.mkv"
    assert plan.substituted is False


def test_auto_prefers_mkv_over_webm():
    """Both carry VP8. `.mkv` is the general-purpose one and can hold the
    audio codecs `.webm` cannot, so an automatic choice picks it."""
    plan = plan_container("vp8", "/tmp/out.mp4", auto=True)

    assert plan.chosen_ext == ".mkv"


def test_auto_preserves_the_directory_and_stem():
    plan = plan_container("vp8", "/var/tmp/deep/my.clip.mp4", auto=True)

    assert plan.path == "/var/tmp/deep/my.clip.mkv"


# ── the boundary --auto does not cross ───────────────────────────────────────

def test_auto_never_rescues_a_codec_with_no_container_at_all():
    """The one rule bounding `--auto`: it never re-encodes video (§26b).

    A codec with no compatible container has only transcoding left, and
    stream-copy-not-re-encode is the property `clip` exists to have. So this
    is still a refusal *under* `--auto`, which is the case that proves the
    flag means "never get stuck", not "always produce a file".
    """
    plan = plan_container("nonesuch", "/tmp/out.mp4", auto=True)

    assert plan.ok is False
    assert plan.path is None


def test_an_unknown_codec_is_refused_rather_than_assumed_compatible():
    """Defaulting to "probably fine" would turn a missing table row into a
    mux failure at the end of a capture window instead of an answer up front."""
    plan = plan_container("theora", "/tmp/out.mkv", auto=False)

    assert plan.ok is False


# ── the table ────────────────────────────────────────────────────────────────

def test_every_muxable_video_codec_has_a_container_row():
    """A codec depackr can depacketize but has no container row for cannot be
    clipped at all — the same class of unreachability as a missing
    `SDP_TO_PYAV` row, one layer further out.
    """
    from depackr.depacketize.codecs import PYAV_CODEC_NAMES, codec_kind

    video = {c for c in PYAV_CODEC_NAMES.values() if codec_kind(c) == "video"}
    missing = sorted(video - set(CONTAINERS_BY_CODEC))

    assert not missing, (
        f"video codecs with no container row: {missing} — add one to "
        f"CONTAINERS_BY_CODEC, or `clip` refuses them for the wrong reason"
    )


def test_every_empty_row_states_why():
    """An empty row means "refused everywhere", which `--auto` cannot escape.

    That is now genuinely true for one codec, so the rule changed from "no
    empty rows" to "no *unexplained* empty rows": the refusal has to say
    something a reader can act on. AV1's blocker is a PyAV binding gap rather
    than a container limitation, and "no container can stream-copy av1" would
    send someone looking for a container that would in fact accept it.
    """
    unexplained = sorted(c for c, exts in CONTAINERS_BY_CODEC.items()
                         if not exts and c not in _NO_ROUTE)

    assert not unexplained, (
        f"codecs refused with no stated reason: {unexplained} — add a line to "
        f"_NO_ROUTE, or the caller is told the wrong thing about why"
    )


def test_av1_passes_through_like_any_other_codec_now():
    """AV1 shipped refused for one phase on a wrong premise.

    The belief was that `av1C` could not be attached without an encoder
    overwriting it. Re-tested on the box: the encoder-backed stream
    synthesizes a correct `av1C` from the declared codec-context dimensions,
    which the mux path already sets from `_dimensions()`. So there is nothing
    to attach and nothing to refuse. See §26c and the read-back guard in
    `test_muxer_extradata.py`, which pins the condition that makes it correct.
    """
    for ext in (".mp4", ".mkv", ".webm"):
        plan = plan_container("av1", f"/tmp/out{ext}", auto=False)
        assert plan.ok is True, f"{ext}: {plan.error}"
        assert plan.substituted is False


def test_no_route_is_empty_and_that_is_the_expected_state():
    """Non-vacuity for `test_every_empty_row_states_why`.

    With AV1 un-refused there is no codec depackr depacketizes that lacks a
    container route, so `_NO_ROUTE` is empty and the guard above passes
    trivially. Asserting that on purpose keeps the two honest: if a future
    codec gains an empty row, the guard starts doing work again and this test
    is where someone reads why the mechanism exists.
    """
    assert _NO_ROUTE == {}


def test_the_plan_is_inert_when_it_refuses():
    """A refusing plan must not carry a usable path — a caller that checks
    `plan.path` before `plan.ok` should get nothing, not a plausible name."""
    plan = plan_container("vp8", "/tmp/out.mp4", auto=False)

    assert plan.path is None
    assert isinstance(plan, ContainerPlan)


def test_extension_matching_is_case_insensitive():
    """`OUT.MP4` is an mp4. Refusing it for the wrong reason, or accepting a
    VP8 into it, are both wrong for the same missing `.lower()`."""
    assert plan_container("vp8", "/tmp/OUT.MP4", auto=False).ok is False
    assert plan_container("vp8", "/tmp/OUT.MKV", auto=False).ok is True


def test_a_path_with_no_extension_is_refused_rather_than_guessed():
    """The extension is how the container is chosen, so an absent one is not
    a default — it is missing information, and guessing `.mp4` would refuse
    VP8 for a container the user never asked for."""
    plan = plan_container("vp8", "/tmp/out", auto=False)

    assert plan.ok is False
    assert "extension" in plan.error


def test_auto_supplies_a_missing_extension_rather_than_refusing():
    """`--auto` means never get stuck, and a missing extension is missing
    information rather than an incompatibility — the one thing `--auto` is
    for. It appends rather than substituting, so nothing is overwritten.
    """
    plan = plan_container("vp8", "/tmp/out", auto=True)

    assert plan.ok is True
    assert plan.path == "/tmp/out.mkv"
    assert plan.substituted is True
    assert plan.requested_ext == ""
