"""split_nalus — equivalence with the original algorithm, and linear scaling.

The rewrite is a performance fix, so the bar is *identical output*, not merely
plausible output. The original implementation is reproduced here verbatim as a
reference oracle and both are run over a battery of hand-picked edge cases plus
randomized buffers, so equivalence is demonstrated rather than argued.
"""
from __future__ import annotations

import random
import time

import pytest

from depackr.depacketize.bitstream import split_nalus

_SC = b"\x00\x00\x01"


def _reference_split(buf: bytes) -> list[bytes]:
    """The pre-fix implementation, kept as an oracle. Quadratic on purpose."""
    nalus: list[bytes] = []
    b = memoryview(buf)
    while len(b) > 0:
        idx = bytes(b).find(_SC)
        if idx == -1:
            nalus.append(bytes(b))
            break
        sc_len = 3
        if idx > 0 and b[idx - 1] == 0x00:
            idx -= 1
            sc_len = 4
        if idx == 0:
            b = b[sc_len:]
            continue
        nalus.append(bytes(b[:idx]))
        b = b[idx + sc_len:]
    return nalus


EDGE_CASES = [
    b"",
    b"\xaa",
    b"\x67\x42\x00\x1f",                       # no start code at all
    b"\x00\x00\x01\xaa",                       # leading 3-byte code
    b"\x00\x00\x00\x01\xaa",                   # leading 4-byte code
    b"\xaa\x00\x00\x01\xbb",                   # embedded 3-byte
    b"\xaa\x00\x00\x00\x01\xbb",               # embedded 4-byte
    b"\x00\x00\x01\xaa\x00\x00\x01\xbb",       # two 3-byte codes
    b"\x00\x00\x00\x01\xaa\x00\x00\x00\x01\xbb",   # two 4-byte codes
    b"\x00\x00\x01\x00\x00\x01\xaa",           # back-to-back codes, empty NAL
    b"\xaa\x00\x00\x00\x01\x00\x00\x01\xbb",   # 4-byte then 3-byte
    b"\xaa\x00\x00\x01",                       # trailing code, nothing after
    b"\x00\x00\x01",                           # nothing but a start code
    b"\x00\x00\x00\x01",
    b"\x01\x00\x00\x01\xaa",                   # 0x01 before a code, not 0x00
    b"\x00\x00",                               # truncated
    b"\x00\x00\x00\x00\x01\xaa",               # three zeros then 01
    b"\xaa\x00\x00\x02\xbb",                   # emulation-prevention-ish, not a code
]


@pytest.mark.parametrize("buf", EDGE_CASES, ids=lambda b: b.hex() or "empty")
def test_matches_the_reference_on_edge_cases(buf):
    assert split_nalus(buf) == _reference_split(buf)


def test_matches_the_reference_on_randomized_buffers():
    """Randomized over a small alphabet so start codes occur densely — random
    bytes over the full 0-255 range would almost never produce one."""
    rng = random.Random(20260810)
    alphabet = [0x00, 0x00, 0x00, 0x01, 0x01, 0x65, 0x67, 0xaa, 0xff]
    for _ in range(600):
        buf = bytes(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
        assert split_nalus(buf) == _reference_split(buf), f"diverged on {buf.hex()}"


def test_reassembles_losslessly():
    """Whatever the split, re-joining with start codes must reproduce the NALs
    — a split that drops or duplicates payload bytes is silently corrupting."""
    rng = random.Random(1234)
    for _ in range(200):
        nals = [bytes(rng.randrange(1, 256) for _ in range(rng.randint(1, 12)))
                for _ in range(rng.randint(1, 6))]
        # Build a stream whose NALs contain no start codes of their own.
        nals = [n.replace(b"\x00", b"\x7f") for n in nals]
        stream = b"".join(b"\x00\x00\x00\x01" + n for n in nals)
        assert split_nalus(stream) == nals


def test_multi_start_code_buffer_splits_every_unit():
    """The case the quadratic form made expensive: many units in one buffer."""
    nals = [bytes([0x65, i & 0xFF]) + b"\x11" * 30 for i in range(500)]
    stream = b"".join(b"\x00\x00\x00\x01" + n for n in nals)

    parts = split_nalus(stream)

    assert len(parts) == 500
    assert parts == nals
    assert parts == _reference_split(stream)


def test_scales_linearly_not_quadratically():
    """Doubling the input must not quadruple the time.

    Deliberately loose — this is a complexity-class assertion, not a benchmark.
    The quadratic form copies the remaining buffer once per start code, so at
    these sizes it runs orders of magnitude over the bound, while the linear
    form is far under it.
    """
    def build(units: int) -> bytes:
        return b"\x00\x00\x00\x01" + (b"\x11" * 200 + b"\x00\x00\x00\x01") * units

    def elapsed(buf: bytes) -> float:
        t0 = time.perf_counter()
        split_nalus(buf)
        return time.perf_counter() - t0

    small = build(2_000)
    large = build(8_000)
    elapsed(small)  # warm up

    ratio = (elapsed(large) + 1e-9) / (elapsed(small) + 1e-9)

    # 4x the input. Linear predicts ~4x, quadratic predicts ~16x.
    assert ratio < 9, f"scaling looks quadratic: 4x input took {ratio:.1f}x time"
