"""depacketize() fidelity — the shim must still produce the original bytes.

The risk this phase carries isn't a subtle bug, it's silent divergence: the
depacketizer was rebuilt on RtpPacket, sources, FragmentReassembler and access
units, and the whole suite would stay green while `depacketize()` quietly
returned different bytes, because every test now exercises the new path.

So the expectations here are not written by hand. They were captured by running
the **original, pre-refactor implementation** (`main`, before the packet model
landed) over a set of wire buffers and recording the exact elementary stream it
produced. `tests/fixtures/original_es_vectors.json` holds
``{raw_wire_hex -> elementary_stream_hex}`` for each. Any byte that moves fails
here.

To regenerate after an *intended* behavior change, extract the reference tree
and re-run the capture — see the git history of this file for the script. Do
not regenerate to make a red test go green without first establishing that the
change was deliberate.

Both the elementary stream **and** the depacketizer counters are compared. An
earlier version checked only the bytes, which let two real counter divergences
sit unnoticed — the fixture is only as good as the fields it compares.

Intentional divergences are listed in ``_INTENTIONAL`` and asserted explicitly
rather than quietly baked into the vectors. A vector records what the original
*did*; a test records what we deliberately changed. Blurring the two turns the
oracle into a record of our own bugs.
"""
from __future__ import annotations

import json
import pathlib

import pytest
from synth import make_rtp_pkt

from depackr.depacketize import depacketize, get_last_stats

_VECTORS = json.loads(
    (pathlib.Path(__file__).parent / "fixtures" / "original_es_vectors.json")
    .read_text(encoding="utf-8")
)


# Vectors where current behavior deliberately differs from the original, with
# the reason. Anything not listed here must match byte for byte and counter for
# counter.
_INTENTIONAL: dict[str, str] = {
    "mpeg4_config_without_any_vop":
        "Config headers with no VOP start code contain no frame. The original "
        "returned the raw bytes as though they were one; access-unit framing "
        "correctly yields nothing.",
}


def test_the_fixture_actually_has_vectors():
    """Guard against an empty or truncated fixture silently passing everything."""
    assert len(_VECTORS) >= 10
    assert {v["codec"] for v in _VECTORS.values()} >= {"h264", "hevc", "mpeg4", "mjpeg"}
    assert all("stats" in v for v in _VECTORS.values()), \
        "fixture predates stats capture — regenerate it"


@pytest.mark.parametrize("name", sorted(_VECTORS))
def test_depacketize_is_byte_identical_to_the_original(name):
    if name in _INTENTIONAL:
        pytest.skip(f"intentional divergence: {_INTENTIONAL[name]}")
    vector = _VECTORS[name]
    raw = bytes.fromhex(vector["raw"])

    es = depacketize(raw, vector["codec"])

    if vector["es"] is None:
        assert es is None, f"{name}: unsupported codec used to return None"
        return
    assert es is not None, f"{name}: produced nothing where the original produced bytes"
    assert es.hex() == vector["es"], (
        f"{name}: elementary stream diverged from the original implementation "
        f"({len(es)} bytes now vs {len(vector['es']) // 2} before)"
    )


@pytest.mark.parametrize("name", sorted(_VECTORS))
def test_depack_stats_match_the_original(name):
    """The counters are part of the contract too. Checking only the bytes let
    `nalus` silently change meaning per codec without a single test noticing."""
    if name in _INTENTIONAL:
        pytest.skip(f"intentional divergence: {_INTENTIONAL[name]}")
    vector = _VECTORS[name]

    depacketize(bytes.fromhex(vector["raw"]), vector["codec"])
    now = get_last_stats().to_dict()

    # access_units is new — the original had no such counter, so its absence
    # from the recorded stats is expected rather than a divergence.
    now.pop("access_units", None)
    expected = {k: (dict(v) if isinstance(v, dict) else v)
                for k, v in vector["stats"].items()}
    if "unsupported_nal_types" in expected:   # JSON stringifies the int keys
        expected["unsupported_nal_types"] = {
            int(k): v for k, v in expected["unsupported_nal_types"].items()}

    assert now == expected, f"{name}: depacketizer counters diverged"


def test_mpeg4_config_without_a_vop_yields_nothing():
    """The one intentional divergence, pinned so it stays intentional.

    The original concatenated whatever arrived, so a stream of nothing but
    VOS/VOL configuration came back as if it were a frame. It is not a frame —
    it has no VOP start code — and handing it to a decoder as one is how you
    get a "capture succeeded" with an undecodable payload.
    """
    vector = _VECTORS["mpeg4_config_without_any_vop"]
    assert vector["es"] is not None, "the original did return bytes here"

    assert depacketize(bytes.fromhex(vector["raw"]), "mpeg4") == b""


# ── the two intentional divergences, pinned so they stay intentional ─────────

def test_duplicate_sequence_numbers_are_dropped_unlike_the_original():
    """The original was sequence-blind and depacketized repeats twice. Real
    senders never repeat a sequence number, so the new behavior is correct —
    but it is a divergence, and it belongs on the record rather than buried in
    a regenerated vector."""
    pkt = make_rtp_pkt(payload=b"\x67\x42\x00\x1f\x96\x54", seq=7)

    es = depacketize(pkt + pkt + pkt, "h264")

    assert es.count(b"\x67\x42\x00\x1f\x96\x54") == 1


def test_mjpeg_no_longer_stops_at_the_first_marker_bit():
    """The original hard-broke out of its loop on the first marker, so it could
    structurally only ever return one frame."""
    from synth import make_rtp_pkt as _pkt

    def jpeg_payload(scan: bytes) -> bytes:
        return (bytes([0, 0, 0, 0, 0, 255, 80, 60])
                + bytes([0, 0, 0, 64]) + b"\x10" * 64 + scan)

    raw = b"".join(
        _pkt(payload=jpeg_payload(bytes([0xA0 + i]) * 40), seq=i + 1,
             timestamp=900 + i * 3600, marker=1)
        for i in range(3)
    )

    es = depacketize(raw, "mjpeg")

    assert es.count(b"\xff\xd8") == 3, "MJPEG still capped at a single frame"
    assert es.count(b"\xff\xd9") == 3
