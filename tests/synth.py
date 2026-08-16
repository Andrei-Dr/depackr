"""Shared test fixtures + wire-synthesis helpers (no network)."""
from __future__ import annotations

import struct
from unittest.mock import patch


class FakeSocket:
    """In-memory fake socket for hermetic RTSP protocol tests.

    Each sendall() advances the response queue — the next recv() chain returns
    whatever was queued at that position. Mirrors real socket behavior closely
    enough for RTSPSession's request/response cycle.

    Captures all sent bytes in .sent (list of bytes) for request assertions.
    """

    def __init__(self, responses):
        """responses: list of bytes — one per expected request."""
        self._responses = list(responses)
        self._cur = None
        self._cur_pos = 0
        self.sent = []
        self.closed = False
        self._timeout = None

    def sendall(self, data):
        self.sent.append(data)
        if self._responses:
            self._cur = self._responses.pop(0)
            self._cur_pos = 0

    def recv(self, n, flags=0):
        if self._cur is None or self._cur_pos >= len(self._cur):
            return b""
        chunk = self._cur[self._cur_pos:self._cur_pos + n]
        # MSG_PEEK (flags=2): don't advance the cursor.
        if not flags & 2:
            self._cur_pos += len(chunk)
        return chunk

    def close(self):
        self.closed = True

    def settimeout(self, t):
        self._timeout = t


def patch_socket(responses):
    """Patch RTSPSession's socket.create_connection to return FakeSockets.

    Returns (patcher_contextmanager, sockets_list). Each create_connection()
    consumes one pre-built FakeSocket — supports multi-socket flows.
    """
    sockets = [FakeSocket(r) for r in responses]
    sockets_iter = iter(sockets)

    def _create(addr, timeout=None):
        try:
            return next(sockets_iter)
        except StopIteration:
            raise AssertionError("Unexpected extra socket.create_connection call")

    return patch("depackr.transports._rtsp_wire.socket.create_connection",
                 side_effect=_create), sockets


def make_rtp_datagram(x_bit: int = 0, p_bit: int = 0, cc: int = 0,
                      ext_words: int = 0, payload: bytes = b'\x67\x42\x00\x1f',
                      seq: int = 1, timestamp: int = 0, ssrc: int = 1,
                      pt: int = 96, marker: int = 0, pad_len: int = 0,
                      version: int = 2) -> bytes:
    """Build a bare RTP packet (no interleaved framing) for testing.

    This is the datagram form — what a UDP / decrypted-SRTP source receives.
    Wrap it with make_rtp_pkt() for the RTSP-over-TCP interleaved form, so both
    wire shapes are synthesized from one builder.
    """
    b0 = (version << 6) | (p_bit << 5) | (x_bit << 4) | (cc & 0xF)
    b1 = ((marker & 1) << 7) | (pt & 0x7F)
    rtp_hdr = bytes([b0, b1]) + struct.pack('>HII', seq & 0xFFFF,
                                            timestamp & 0xFFFFFFFF,
                                            ssrc & 0xFFFFFFFF)
    csrc = b'\x00' * (cc * 4)
    ext = b''
    if x_bit:
        ext = b'\x00\x00' + struct.pack('>H', ext_words) + b'\x00' * (ext_words * 4)
    padding = b''
    if p_bit and pad_len:
        padding = b'\x00' * (pad_len - 1) + bytes([pad_len])
    return rtp_hdr + csrc + ext + payload + padding


def make_rtp_pkt(channel: int = 0, **kwargs) -> bytes:
    """Build a $-framed interleaved RTP packet for testing.

    Accepts every keyword make_rtp_datagram() does.
    """
    rtp_pkt = make_rtp_datagram(**kwargs)
    return b'\x24' + bytes([channel]) + struct.pack('>H', len(rtp_pkt)) + rtp_pkt


def interleave(payloads, *, channel: int = 0, start_seq: int = 1,
               timestamp: int = 0, marker_on_last: bool = False) -> bytes:
    """Frame RTP payloads into one interleaved byte stream.

    Assigns *consecutive* sequence numbers, which is what a real sender does
    (RFC 3550 §5.1). Building several packets with the same seq synthesizes a
    stream that cannot occur on the wire, and any receiver that tracks sequence
    will correctly treat the repeats as duplicates.
    """
    payloads = list(payloads)
    last = len(payloads) - 1
    return b''.join(
        make_rtp_pkt(channel=channel, payload=p, seq=start_seq + i,
                     timestamp=timestamp,
                     marker=1 if (marker_on_last and i == last) else 0)
        for i, p in enumerate(payloads)
    )


def build_xbit_extension_raw(n: int = 5) -> bytes:
    """Synthesize the X-bit extension wire shape: X=1, 32B extension, h.264 SPS payload.

    This is the canonical X-bit extension case (X=1, ext_words=8). Asserted against
    a hardcoded vector in test_depacketize.py so the wire shape stays stable across
    refactors.
    """
    return b''.join(
        make_rtp_pkt(x_bit=1, ext_words=8, payload=b'\x67\x4d\x00\x1f', seq=i + 1)
        for i in range(n)
    )


def make_fu_a_payload(start: bool, end: bool, nal_type: int = 5,
                      payload_data: bytes = b'\xab' * 100) -> bytes:
    """Build the RTP payload of an H.264 FU-A packet.

    FU indicator byte: forbidden=0, NRI=3 (high), type=28 (FU-A)
    FU header byte: S(1) | E(1) | R(1) | Type(5)
    """
    fu_indicator = 0x7C  # NRI=3, type=28
    fu_header = ((1 if start else 0) << 7) | ((1 if end else 0) << 6) | (nal_type & 0x1F)
    return bytes([fu_indicator, fu_header]) + payload_data


def make_fu_a_pkt(start: bool, end: bool, nal_type: int = 5,
                  payload_data: bytes = b'\xab' * 100,
                  seq: int = 1, marker: int = 0, timestamp: int = 0) -> bytes:
    """Build an interleaved H.264 FU-A packet."""
    return make_rtp_pkt(payload=make_fu_a_payload(start, end, nal_type, payload_data),
                        seq=seq, marker=marker, timestamp=timestamp)
