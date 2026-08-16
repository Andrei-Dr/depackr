# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""AV1 over RTP — the AOMedia RTP Payload Specification.

Structurally unlike the VPx pair. There is no descriptor to skip past: a
one-byte aggregation header is followed by a list of OBU elements, and the
depacketizer has to understand OBU framing rather than treat the payload as
opaque bytes.

What that changes, and what each test below is about:

* **Fragmentation is `Z`/`Y` on a list, not a bit on a header.** One packet can
  finish an OBU, carry two whole ones, and start a third. VP8's "S bit" model
  has no equivalent.
* **LEB128 lengths are variable and unvalidated by the format.** Truncated or
  over-long encodings are malformed, and reading one anyway resumes the parser
  inside another OBU's payload.
* **The wire OBUs are not the OBUs a decoder wants.** RTP clears
  `has_size_field` because the element length already delimits the OBU, and it
  strips temporal delimiters entirely. Both have to be put back, or the result
  is a byte-perfect OBU sequence that nothing can parse.

Keyframes are structural — a temporal unit carrying a sequence-header OBU
begins a coded video sequence — which is checked against libsvtav1 rather than
asserted.
"""
from __future__ import annotations

import pytest
from synth import make_rtp_datagram

from depackr.depacketize import DepackStats, datagram_source
from depackr.depacketize.av1 import (
    _encode_leb128,
    _read_leb128,
    _restore_size_field,
    _split_elements,
)
from depackr.depacketize.codecs import iter_access_units

#: A temporal delimiter, size field present, empty body — what the
#: depacketizer must synthesize at the head of every temporal unit.
TEMPORAL_DELIMITER = bytes([0x12, 0x00])

#: OBU headers as they appear *on the wire*: has_size_field clear, because the
#: element length carries it instead.
SEQUENCE_HEADER = 0x08          # type 1
FRAME = 0x30                    # type 6
FRAME_HEADER = 0x18             # type 3


def aggregation(*, z: bool = False, y: bool = False, w: int = 0,
                n: bool = False) -> int:
    return ((0x80 if z else 0) | (0x40 if y else 0)
            | ((w & 0x03) << 4) | (0x08 if n else 0))


def packet(elements: list[bytes], *, z: bool = False, y: bool = False,
           n: bool = False, count: int | None = None) -> bytes:
    """Build one AV1 RTP payload.

    ``count`` defaults to the number of elements, which is the common form; a
    count of 0 means every element is length-prefixed, including the last.
    """
    w = len(elements) if count is None else count
    out = bytearray([aggregation(z=z, y=y, w=w, n=n)])
    for i, element in enumerate(elements):
        last = i == len(elements) - 1
        if w and last:
            out += element          # length implied by the packet's end
        else:
            out += _encode_leb128(len(element)) + element
    return bytes(out)


def _units(payloads, *, timestamps=None, marker_on_last: bool = True):
    stats = DepackStats()
    stamps = timestamps or [9000] * len(payloads)
    datagrams = [
        make_rtp_datagram(payload=p, seq=500 + i, timestamp=stamps[i], pt=98,
                          marker=1 if (i == len(payloads) - 1
                                       and marker_on_last) else 0)
        for i, p in enumerate(payloads)
    ]
    units = list(iter_access_units(
        datagram_source(datagrams, stats=stats), "av1", stats))
    return units, stats


# ── LEB128 ───────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", [0, 1, 127, 128, 300, 16383, 16384, 1 << 20])
def test_leb128_round_trips(value):
    encoded = _encode_leb128(value)

    assert _read_leb128(encoded, 0) == (value, len(encoded))


def test_a_truncated_leb128_is_refused():
    """Every byte chains to the next, so a run that ends with the high bit
    still set has no terminator and no value."""
    assert _read_leb128(b"\x80\x80", 0) is None


def test_an_overlong_leb128_is_refused():
    """Eight bytes is the specification's limit. A longer run is malformed
    rather than a very large number, and walking it lands the parser in the
    middle of whatever follows."""
    assert _read_leb128(b"\x80" * 9 + b"\x01", 0) is None


# ── element splitting ────────────────────────────────────────────────────────

def test_one_element_runs_to_the_end_of_the_packet():
    """With W set, the last element omits its length — that is the whole point
    of W, and reading a length there consumes a byte of OBU payload."""
    payload = packet([bytes([FRAME]) + b"body"])

    assert _split_elements(payload) == [bytes([FRAME]) + b"body"]


def test_several_elements_are_length_prefixed_except_the_last():
    a, b, c = b"\x08aaa", b"\x30bb", b"\x30cccc"
    payload = packet([a, b, c])

    assert _split_elements(payload) == [a, b, c]


def test_w_three_prefixes_the_first_two_and_implies_the_third():
    """The largest count the two-bit field can hold, and one the wire never
    sends here — ffmpeg emits only W of 1 and 2 (§26f), so this branch is
    hermetic-only and would otherwise go unexercised entirely."""
    elements = [b"\x08aa", b"\x30bbb", b"\x30cccc"]

    assert _split_elements(packet(elements)) == elements


def test_w_zero_means_every_element_carries_its_length():
    """Including the last. The two forms are not interchangeable: reading the
    final element as unprefixed would swallow its length byte as payload."""
    elements = [b"\x08aaa", b"\x30bb"]
    payload = bytearray([aggregation(w=0)])
    for element in elements:
        payload += _encode_leb128(len(element)) + element

    assert _split_elements(bytes(payload)) == elements


def test_a_length_that_overruns_the_packet_is_refused():
    """The aggregation header and the payload disagree, so where the next
    element begins is unknowable."""
    payload = bytes([aggregation(w=0)]) + _encode_leb128(99) + b"short"

    assert _split_elements(payload) is None


def test_fewer_elements_than_w_promised_is_refused():
    """W says three; the packet holds two. Trusting W would read past the end,
    and trusting the payload would silently accept a truncated packet."""
    payload = bytes([aggregation(w=3)]) + _encode_leb128(3) + b"aaa"

    assert _split_elements(payload) is None


def test_an_empty_payload_is_refused():
    assert _split_elements(b"") is None


# ── restoring what the wire strips ───────────────────────────────────────────

def test_the_size_field_is_put_back():
    """RTP clears `has_size_field` because the element length delimits the
    OBU. A low-overhead bitstream has no outer framing, so without this the
    decoder cannot find where one OBU ends — and the failure is a stream that
    parses as nothing rather than an error."""
    wire = bytes([FRAME]) + b"abcd"

    restored = _restore_size_field(wire)

    assert restored[0] & 0x02, "has_size_field was not set"
    assert restored == bytes([FRAME | 0x02]) + _encode_leb128(4) + b"abcd"


def test_an_obu_that_already_has_a_size_field_is_left_alone():
    already = bytes([FRAME | 0x02]) + _encode_leb128(3) + b"xyz"

    assert _restore_size_field(already) == already


def test_the_extension_byte_survives_the_rewrite():
    """With the extension bit set the header is two bytes, and the size field
    goes after both. Writing it after the first would corrupt the temporal and
    spatial IDs into a length."""
    wire = bytes([FRAME | 0x04, 0x55]) + b"ab"

    restored = _restore_size_field(wire)

    assert restored == bytes([FRAME | 0x04 | 0x02, 0x55]) + _encode_leb128(2) + b"ab"


def test_every_temporal_unit_begins_with_a_synthesized_delimiter():
    """The sender is required *not* to transmit temporal delimiters, and a
    low-overhead stream is required to have them. Without this the OBUs are
    byte-perfect and neither libav nor PyAV can parse the result at all."""
    units, _ = _units([packet([bytes([FRAME]) + b"body"])])

    assert len(units) == 1
    assert units[0].data.startswith(TEMPORAL_DELIMITER)


# ── framing and fragmentation ────────────────────────────────────────────────

def test_an_obu_split_across_three_packets_reassembles():
    """`Y` on the sender's side and `Z` on the receiver's are the only signals;
    there is no fragment header carrying an offset or a count."""
    units, _ = _units([
        packet([bytes([FRAME]) + b"aaa"], y=True),
        packet([b"bbb"], z=True, y=True),
        packet([b"ccc"], z=True),
    ])

    assert len(units) == 1
    body = units[0].data[len(TEMPORAL_DELIMITER):]
    assert body == bytes([FRAME | 0x02]) + _encode_leb128(9) + b"aaabbbccc"


def test_the_size_field_reflects_the_whole_reassembled_obu():
    """It can only be written once the last fragment arrives — the length is
    not knowable from any single packet."""
    units, _ = _units([
        packet([bytes([FRAME]) + b"x" * 100], y=True),
        packet([b"y" * 200], z=True),
    ])

    body = units[0].data[len(TEMPORAL_DELIMITER):]
    length, pos = _read_leb128(body, 1)
    assert length == 300
    assert len(body) - pos == 300


def test_one_packet_can_close_one_obu_and_open_another():
    """The case with no VPx analogue: `Z` and `Y` both set with two elements
    means the first finishes a previous OBU and the last starts a new one."""
    units, _ = _units([
        packet([bytes([FRAME]) + b"head"], y=True),
        packet([b"tail", bytes([FRAME]) + b"second"], z=True, y=True),
        packet([b"-more"], z=True),
    ])

    assert len(units) == 1
    body = units[0].data[len(TEMPORAL_DELIMITER):]
    first_len, pos = _read_leb128(body, 1)
    assert body[pos:pos + first_len] == b"headtail"
    rest = body[pos + first_len:]
    second_len, pos2 = _read_leb128(rest, 1)
    assert rest[pos2:pos2 + second_len] == b"second-more"


def test_a_timestamp_change_closes_the_temporal_unit():
    """Temporal units are delimited by the RTP timestamp — that is why the
    sender is allowed to strip the delimiter OBU in the first place."""
    units, _ = _units([
        packet([bytes([FRAME]) + b"one"]),
        packet([bytes([FRAME]) + b"two"]),
    ], timestamps=[9000, 12600], marker_on_last=False)

    assert len(units) == 2


# ── keyframes ────────────────────────────────────────────────────────────────

def test_a_sequence_header_makes_the_unit_a_keyframe():
    units, _ = _units([
        packet([bytes([SEQUENCE_HEADER]) + b"seq", bytes([FRAME]) + b"pic"]),
    ])

    assert len(units) == 1
    assert units[0].keyframe is True


def test_a_unit_without_a_sequence_header_is_not_a_keyframe():
    units, _ = _units([packet([bytes([FRAME]) + b"pic"])])

    assert units[0].keyframe is False


def test_the_n_bit_is_not_what_decides():
    """`N` describes the *packet*, so a unit whose first packet was lost would
    lose the signal with it. The sequence header travels with the data that
    needs it, which is why it is the answer and N is not."""
    units, _ = _units([packet([bytes([FRAME]) + b"pic"], n=True)])

    assert units[0].keyframe is False, "the N bit was used as the keyframe flag"


# ── the oracle: a real libsvtav1 stream ──────────────────────────────────────

def _libsvtav1_temporal_units(count: int = 20):
    """Real AV1 temporal units from libsvtav1, with the encoder's own keyframe
    verdict — an external reading of the format, not this parser's."""
    av = pytest.importorskip("av")
    import io

    buf = io.BytesIO()
    with av.open(buf, "w", format="mp4") as out:
        stream = out.add_stream("libsvtav1", rate=25)
        stream.width, stream.height = 320, 240
        stream.pix_fmt = "yuv420p"
        stream.codec_context.options = {"preset": "10", "g": "5"}
        for i in range(count):
            frame = av.VideoFrame(320, 240, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes([(i * 31) % 251]) * plane.buffer_size)
            frame.pts = i
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))

    buf.seek(0)
    units = []
    with av.open(buf, "r", format="mp4") as demux:
        for pkt in demux.demux(demux.streams.video[0]):
            data = bytes(pkt)
            if data:
                units.append((data, pkt.is_keyframe))
    return units


def _strip_to_wire_obus(temporal_unit: bytes):
    """Split a temporal unit into OBUs and put them in wire form.

    The inverse of what the depacketizer does: clear `has_size_field`, since
    the element length carries it on the wire, and drop any temporal delimiter.
    The delimiter filter is belt-and-braces — the mp4 sample format does not
    include them — but a fixture built from a different container would, and
    silently packetizing one would test the wrong input.
    """
    obus = []
    pos = 0
    while pos < len(temporal_unit):
        header = temporal_unit[pos]
        obu_type = (header >> 3) & 0x0F
        header_len = 2 if header & 0x04 else 1
        cursor = pos + header_len
        read = _read_leb128(temporal_unit, cursor)
        assert read is not None, "fixture OBU has no size field"
        size, cursor = read
        body = temporal_unit[cursor:cursor + size]
        if obu_type != 2:               # temporal delimiter: stripped on the wire
            wire_header = bytes([header & ~0x02]) + \
                temporal_unit[pos + 1:pos + header_len]
            obus.append(wire_header + body)
        pos = cursor + size
    return obus


def _packetize(obus, *, mtu: int = 900):
    """Fragment a temporal unit's OBUs into packets, one element per packet.

    Deliberately fragments rather than aggregating, so the oracle exercises
    the `Z`/`Y` continuation path — the part with no VPx equivalent, and the
    part a naive packetizer would never reach.
    """
    payloads = []
    for index, obu in enumerate(obus):
        chunks = [obu[i:i + mtu] for i in range(0, len(obu), mtu)] or [b""]
        for j, chunk in enumerate(chunks):
            payloads.append(packet(
                [chunk],
                z=j > 0,
                y=j < len(chunks) - 1,
                n=index == 0))
    return payloads


def test_real_libsvtav1_units_survive_a_round_trip():
    """Byte-identical recovery of temporal units this code never encoded,
    through the fragmenting path.

    The comparison is against the reference OBUs **plus a temporal
    delimiter**, not against the mp4 packet as demuxed: the mp4 sample format
    omits delimiters, and a low-overhead bitstream requires them. So the
    depacketizer is right to emit two bytes the reference does not have, and a
    naive `unit.data == packet_bytes` assertion would fail on correct output.
    Measured, not assumed — the mp4 fixture starts at `0a0b`, the sequence
    header, with no `1200` in front of it.
    """
    reference = _libsvtav1_temporal_units()
    assert len(reference) >= 10, "fixture produced too few units"

    payloads, stamps = [], []
    for n, (unit, _) in enumerate(reference):
        for payload in _packetize(_strip_to_wire_obus(unit)):
            payloads.append(payload)
            stamps.append(9000 + n * 3600)

    units, _ = _units(payloads, timestamps=stamps, marker_on_last=False)

    assert len(units) == len(reference), (
        f"recovered {len(units)} temporal units from {len(reference)}"
    )
    for i, (unit, (original, _)) in enumerate(zip(units, reference,
                                                  strict=True)):
        assert unit.data == TEMPORAL_DELIMITER + original, (
            f"temporal unit {i} did not round-trip"
        )


def test_the_keyframe_flags_agree_with_libsvtav1():
    """depackr's structural reading — "carries a sequence header" — against
    the encoder's own verdict. A self-consistent fixture could not catch a
    misreading of what starts a coded video sequence."""
    reference = _libsvtav1_temporal_units()

    payloads, stamps = [], []
    for n, (unit, _) in enumerate(reference):
        for payload in _packetize(_strip_to_wire_obus(unit)):
            payloads.append(payload)
            stamps.append(9000 + n * 3600)

    units, _ = _units(payloads, timestamps=stamps, marker_on_last=False)

    expected = [kf for _, kf in reference]
    assert [u.keyframe for u in units] == expected
    assert any(expected), "fixture has no keyframe — the check is vacuous"
    assert not all(expected), "fixture is all keyframes — the check is vacuous"


def test_the_recovered_stream_decodes():
    """Byte-identical is necessary and not sufficient. This proves the result
    is a decodable bitstream, which is the assertion the temporal-delimiter
    bug passed every other check while failing."""
    av = pytest.importorskip("av")

    from depackr.depacketize.codecs import decoder_name

    reference = _libsvtav1_temporal_units()
    payloads, stamps = [], []
    for n, (unit, _) in enumerate(reference):
        for payload in _packetize(_strip_to_wire_obus(unit)):
            payloads.append(payload)
            stamps.append(9000 + n * 3600)

    units, _ = _units(payloads, timestamps=stamps, marker_on_last=False)

    ctx = av.CodecContext.create(decoder_name("av1"), "r")
    decoded = 0
    for unit in units:
        for pkt in ctx.parse(unit.data):
            decoded += len(ctx.decode(pkt))

    assert decoded > 0, "no recovered temporal unit decoded"


# ── loss ─────────────────────────────────────────────────────────────────────

def test_an_obu_interrupted_by_loss_is_abandoned_not_spliced():
    """AV1 reassembles, so it takes the splice-prevention contract. A joined
    OBU would carry a size field describing bytes that were never sent."""
    stats = DepackStats()
    datagrams = [
        make_rtp_datagram(payload=packet([bytes([FRAME]) + b"aaa"], y=True),
                          seq=40, timestamp=9000, pt=98),
        # seq 41 lost
        make_rtp_datagram(payload=packet([b"ccc"], z=True),
                          seq=42, timestamp=9000, pt=98, marker=1),
    ]
    units = list(iter_access_units(
        datagram_source(datagrams, stats=stats), "av1", stats))

    assert units == []
    assert stats.packets_lost == 1
