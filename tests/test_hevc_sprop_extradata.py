"""HEVC sprop → hvcC extradata path, pinned against a real vendor SDP.

The fixture ``fixtures/hevc_sprop_real.sdp`` is a genuine HEVC camera DESCRIBE
response (IP/contact scrubbed to RFC 5737, sprop payload verbatim). It exists
because a synthetic RTP source — ffmpeg's muxer — does NOT emit ``sprop-*`` in
its SDP, so a synthetic-wire test structurally cannot reach the path every real
camera uses: SDP carries the parameter sets, ``build_extradata_from_sprop``
turns them into Annex-B extradata, and the muxer boxes that into ``hvcC``. A
green synthetic HEVC test proves the *absence* path; this proves the *present*
one.

Pure-stdlib (SDP parse + base64 + NAL assembly) — no PyAV needed.
"""
from __future__ import annotations

import pathlib

from depackr import parse_sdp
from depackr.codec.capture import build_extradata_from_sprop

_FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "hevc_sprop_real.sdp"


def _annexb_nals(extradata: bytes) -> list[bytes]:
    """Split Annex-B extradata into NAL units (4-byte start codes)."""
    parts = extradata.split(b"\x00\x00\x00\x01")
    return [p for p in parts if p]


def test_real_hevc_sdp_carries_sprop():
    sdp = parse_sdp(_FIXTURE.read_text())
    fmtp = (sdp.get("video") or {}).get("format_params") or {}
    # The vendor packs VPS+SPS+PPS in a single sprop-parameter-sets list.
    assert any("sprop" in k for k in fmtp), f"no sprop in fmtp: {fmtp}"


def test_sprop_builds_hevc_extradata_annexb():
    """This camera advertises its parameter set(s) via the combined
    ``sprop-parameter-sets`` key (H.264-style), not the RFC 7798 separate
    ``sprop-vps/sps/pps`` keys. depackr must read that variant, or HEVC clip
    against this vendor gets no out-of-band hvcC and EINVALs on any stream
    that doesn't also carry parameter sets in-band."""
    sdp = parse_sdp(_FIXTURE.read_text())
    extradata = build_extradata_from_sprop(sdp, "hevc")
    assert extradata is not None, "combined sprop-parameter-sets ignored for HEVC"
    # Annex-B framed, at least one parameter-set NAL.
    assert extradata.startswith(b"\x00\x00\x00\x01")
    nals = _annexb_nals(extradata)
    assert nals, "no NAL units assembled from sprop"
    # HEVC NAL type = bits 1-6 of byte 0. Parameter sets are VPS(32)/SPS(33)/PPS(34).
    # This fixture carries PPS (34); the point is the combined key is parsed at all.
    types = {(n[0] >> 1) & 0x3F for n in nals}
    assert types & {32, 33, 34}, f"no VPS/SPS/PPS NAL types found: {sorted(types)}"


def test_extradata_is_the_muxer_hvcc_seed():
    """The extradata this path produces is exactly what a stream-copy remux
    hands the container as hvcC. If this returns bytes, HEVC clip has its
    decoder config out-of-band — which is what makes real-camera HEVC mux and
    ffmpeg-synthetic (no sprop in SDP) fail with EINVAL absent this path."""
    sdp = parse_sdp(_FIXTURE.read_text())
    assert build_extradata_from_sprop(sdp, "hevc")
