"""Exact semantics of the `corrupt_emulation_bytes` diagnostic.

`_emit_nalu` counts unescaped `00 00 02` sequences — bytes an encoder should
have escaped per H.264 §7.4.1.1 / H.265 §7.4.2.1, so their presence points at
upstream corruption rather than at us.

The counter had only `>= 1` / `== 0` coverage, which leaves the interesting
part — *how* occurrences are counted — free to change unnoticed. The scan
counts non-overlapping matches left to right, and overlap is not hypothetical:
`00 00 00 02` contains the pattern at offset 1, and a run of zeros can present
several candidate positions that must not be double-counted.

These tests exist so the scan can be reimplemented without silently
renumbering a diagnostic that downstream tooling reads.
"""
from __future__ import annotations

import random

import pytest

from depackr.depacketize.bitstream import _emit_nalu
from depackr.depacketize.stats import DepackStats


def _count(payload: bytes) -> int:
    stats = DepackStats()
    _emit_nalu(bytearray(), payload, stats)
    return stats.corrupt_emulation_bytes


def _reference(part: bytes) -> int:
    """The scan written the obvious way, kept as the oracle.

    Deliberately the slow byte-at-a-time form: it is easy to read and check
    against the spec, which is what an oracle needs to be.
    """
    i, n, found = 0, len(part), 0
    while i < n - 2:
        if part[i] == 0 and part[i + 1] == 0 and part[i + 2] == 0x02:
            found += 1
            i += 3
        else:
            i += 1
    return found


@pytest.mark.parametrize(("payload", "expected"), [
    (b"\x65abcdef", 0),                              # ordinary slice
    (b"\x65\x00\x00\x02", 1),                        # one occurrence
    (b"\x65\x00\x00\x03\x02", 0),                    # correctly escaped
    (b"\x65\x00\x00\x02\x00\x00\x02", 2),            # two, disjoint
    (b"\x65\x00\x00\x00\x02", 1),                    # overlap: match at +1 only
    (b"\x65\x00\x00\x00\x00\x02", 1),                # longer zero run, still one
    (b"\x65\x00\x00\x02\x00\x02", 1),                # tail is not a second
    (b"\x65\x00\x00", 0),                            # truncated at the end
    # The whole NAL is scanned, first byte included — there is no header the
    # scan is expected to skip past.
    (b"\x00\x00\x02", 1),
])
def test_exact_counts(payload, expected):
    assert _count(payload) == expected


@pytest.mark.parametrize(("payload", "expected"), [
    (b"\x65\x00\x00\x02", 1),
    (b"\x65\x00\x00\x00\x02", 1),
    (b"\x65\x00\x00\x02\x00\x02", 1),
])
def test_oracle_agrees_on_the_table(payload, expected):
    """The oracle is only useful if it is itself right."""
    assert _reference(payload[1:]) == expected


def test_matches_the_oracle_on_zero_heavy_random_input():
    """Random bytes almost never contain the pattern, so bias hard toward it.

    An alphabet of mostly zeros and twos manufactures overlapping candidates
    at a rate no real bitstream produces, which is the point: it is the
    overlap handling that a reimplementation is most likely to get wrong.

    What this does *not* prove, despite the alphabet containing ``01``: that a
    match straddling a start-code split is handled correctly. The oracle scans
    the body as one buffer while `_emit_nalu` splits first and scans each part,
    so a straddle would be a divergence — but it cannot occur. ``00 00 01``
    and ``00 00 02`` differ in their third byte and cannot overlap at any
    offset, and the scan never runs across a seam the split has removed. The
    two therefore agree on split inputs by construction, and the guarantee
    here is count equivalence including overlap. The straddling claim belongs
    to `test_counting_is_not_confused_by_embedded_start_codes`, which asserts
    it directly.
    """
    rng = random.Random(20260811)
    alphabet = b"\x00\x00\x00\x02\x02\x03\x01\xff"
    for _ in range(400):
        body = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        payload = b"\x65" + body
        assert _count(payload) == _reference(body), body.hex()


def test_counting_is_not_confused_by_embedded_start_codes():
    """`_emit_nalu` splits on start codes first, then scans each part.

    A pattern straddling a split boundary belongs to neither part and must not
    be counted — pinning that here because the split and the scan are about to
    stop sharing a loop.
    """
    # `00 00 01` splits; the `00 00 02` after it lives wholly in part two.
    payload = b"\x65aa\x00\x00\x01\x68\x00\x00\x02"
    assert _count(payload) == 1

    stats = DepackStats()
    _emit_nalu(bytearray(), payload, stats)
    assert stats.embedded_start_codes == 1
