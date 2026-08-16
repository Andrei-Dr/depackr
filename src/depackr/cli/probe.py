# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Wire-level RTP probe: connect, PLAY, and dump the RTP wire shape.

``depackr probe <url>`` connects, runs DESCRIBE/SETUP/PLAY, reads interleaved
RTP, and prints the wire-level distributions (channels, X/P bits, CSRC,
extension words, first-byte modes, FU-A balance, marker bit) plus a few sample
packets. Useful for troubleshooting a stream that won't validate or capture.
Passwords are redacted in all output.

**The handshake is not reimplemented here.** ``probe`` used to run its own
DESCRIBE/SETUP/PLAY, which is how it drifted: it aimed PLAY at the per-track
control URL, and a server that scopes PLAY to the presentation (RFC 2326 §10.5)
answers 400 — so the tool for diagnosing a difficult stream failed before it
read a single packet, on servers the other commands handle fine. It now calls
the same ``_establish_play`` that ``validate`` and ``clip`` use, which is also
what gets it the audio track for free.
"""
from __future__ import annotations

import select
import struct
import sys
import time
from collections import Counter

from ..constants import DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT, DEFAULT_TRANSPORT
from ..net.url import parse_rtsp_url
from ..transports._rtsp_wire import RTSPSession
from ..transports.rtsp import _establish_play


def _parse_probe_target(target: str) -> tuple[str, int, str, str | None, str | None]:
    """Accept ``rtsp://[user[:pass]@]host:port/path`` or shorter forms.

    Returns (host, port, path, user, passwd). Uses the tolerant parser so
    unencoded passwords with special characters (e.g. ``?*``) don't get mis-split.
    """
    if "://" not in target:
        target = "rtsp://" + target
    parsed = parse_rtsp_url(target)  # raises ValueError on bad input
    return (parsed["host"], parsed["port"] or 554, parsed["path"] or "/",
            parsed["user"], parsed["passwd"])


def _report_handshake(play) -> dict[int, str]:
    """Print what the handshake did; return a label for each RTP channel.

    Audio is reported whatever happened to it. A camera that describes an audio
    track and then refuses to SETUP it is ordinary, not an error — but it is
    exactly the sort of thing someone runs `probe` to find out, so the refusal
    is printed rather than swallowed.
    """
    print(f"DESCRIBE  {play.describe_code} ({play.describe_auth or 'no-auth'})")
    if play.describe_code != 200:
        return {}

    video = (play.sdp.get("video") or {}).get("codec", {}).get("name") or "?"
    print(f"  SDP video codec={video}  control={play.setup_uri}")

    roles = {0: "video RTP", 1: "video RTCP"}
    audio = (play.sdp.get("audio") or {}).get("codec", {}).get("name")
    if audio:
        if play.audio_channel is None:
            why = (f"server refused SETUP ({play.audio_setup_code})"
                   if play.audio_setup_code else "not set up")
            print(f"  SDP audio codec={audio}  [{why}]")
        else:
            ch = play.audio_channel
            print(f"  SDP audio codec={audio}  interleaved on ch{ch}-{ch + 1}")
            roles[ch] = "audio RTP"
            roles[ch + 1] = "audio RTCP"
    else:
        print("  SDP audio: none advertised")

    print(f"SETUP     {play.setup_code}  session={play.session_id}")
    if play.setup_code == 200:
        # Which URI won matters to whoever reads this: a server that took the
        # track URL is the lax kind, and that distinction is the whole reason
        # the fallback exists.
        print(f"PLAY      {200 if play.playing else play.error}  "
              f"uri={play.play_uri}")
    return roles


def _read_wire(sock, prebuf: bytes, read_secs: float) -> bytes:
    """Collect interleaved bytes for `read_secs`, starting from the prebuf.

    The prebuf is not an optimization. Servers routinely put the first RTP bytes
    in the same TCP segment as the PLAY response, and dropping them starts the
    dump mid-packet.
    """
    chunks, total = [prebuf], len(prebuf)
    deadline = time.monotonic() + read_secs
    while time.monotonic() < deadline:
        ready, _, _ = select.select([sock], [], [], 0.5)
        if not ready:
            continue
        chunk = sock.recv(65536)
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    print(f"\nraw bytes collected: {total}")
    return b"".join(chunks)


def run_probe(target: str, read_secs: float = 8.0,
              timeout: float = DEFAULT_CONNECT_TIMEOUT,
              read_timeout: float = DEFAULT_READ_TIMEOUT) -> int:
    """Wire-level RTP dump for troubleshooting. Returns a POSIX exit code.

    Args:
        read_secs: How long to sit and collect RTP once PLAY succeeds. Distinct
            from ``read_timeout``, which bounds a single recv.
        timeout: TCP connect timeout.
        read_timeout: Per-recv timeout during the handshake.
    """
    try:
        host, port, path, user, passwd = _parse_probe_target(target)
    except ValueError as e:
        print(f"!! parse error: {e}", file=sys.stderr)
        print("   probe speaks RTSP with interleaved TCP only — there is no "
              "wire to dump for rtp:// (no handshake) or whep:// (SRTP).",
              file=sys.stderr)
        return 2

    redacted = f"{user}:***@" if user else ""
    print(f"\n=== probe rtsp://{redacted}{host}:{port}{path} ===")
    describe_uri = f"rtsp://{host}:{port}{path}"

    try:
        with RTSPSession(host, port, user=user, passwd=passwd,
                         timeout=timeout, read_timeout=read_timeout) as s:
            play = _establish_play(s, describe_uri, DEFAULT_TRANSPORT,
                                   user, passwd, want_audio=True)
            roles = _report_handshake(play)
            if not play.playing:
                print(f"!! handshake stopped at: {play.error}", file=sys.stderr)
                return 1
            raw = _read_wire(s.sock, play.prebuf, read_secs)
    except TimeoutError as e:
        print(f"!! timeout: {e}", file=sys.stderr)
        return 2
    except OSError as e:
        print(f"!! socket: {type(e).__name__}: {e}", file=sys.stderr)
        return 2

    return _dump_wire_shape(raw, roles=roles)


def _dump_wire_shape(raw: bytes, roles: dict[int, str] | None = None) -> int:
    """Print RTP wire-level distributions + a few sample packets.

    Args:
        roles: Optional ``{channel: label}`` from the handshake, so a dump of a
            session with sound says which channel is which.

    Payload statistics are kept **per channel**. With an audio track present a
    combined first-byte histogram mixes G.711 sample bytes into the H.264 NAL
    header distribution, which is the single number most likely to be read as
    "what shape is this video" — and it would be quietly wrong.
    """
    roles = roles or {}
    ch_counter: Counter = Counter()
    pt_per_ch: dict = {}
    x_count = p_count = 0
    cc_max = 0
    ext_words_dist: Counter = Counter()
    first_byte_per_ch: dict = {}
    fu_a_per_ch: dict = {}
    samples: list = []
    marker_set = 0

    pos = 0
    end = len(raw)
    pkt_count = 0
    while pos < end - 4:
        if raw[pos] != 0x24:
            pos += 1
            continue
        ch = raw[pos + 1]
        length = struct.unpack('>H', raw[pos + 2:pos + 4])[0]
        pkt_end = pos + 4 + length
        if pkt_end > end:
            break
        if length < 13:
            pos = pkt_end
            continue

        b0 = raw[pos + 4]
        cc = b0 & 0x0F
        x_bit = (b0 >> 4) & 1
        p_bit = (b0 >> 5) & 1
        pt = raw[pos + 5] & 0x7F
        m = (raw[pos + 5] >> 7) & 1
        seq = struct.unpack('>H', raw[pos + 6:pos + 8])[0]
        ts = struct.unpack('>I', raw[pos + 8:pos + 12])[0]
        ssrc = struct.unpack('>I', raw[pos + 12:pos + 16])[0]

        pkt_count += 1
        ch_counter[ch] += 1
        pt_per_ch.setdefault(ch, Counter())[pt] += 1
        x_count += x_bit
        p_count += p_bit
        cc_max = max(cc_max, cc)

        payload_start = pos + 16 + cc * 4
        ext_words = 0
        if x_bit and payload_start + 4 <= pkt_end:
            ext_words = struct.unpack('>H', raw[payload_start + 2:payload_start + 4])[0]
            ext_words_dist[ext_words] += 1
            payload_start += 4 + ext_words * 4

        payload = raw[payload_start:pkt_end]
        if p_bit and payload:
            pad_len = payload[-1]
            if 0 < pad_len <= len(payload):
                payload = payload[:-pad_len]

        if payload:
            first_byte_per_ch.setdefault(ch, Counter())[payload[0]] += 1
            if (payload[0] & 0x1F) == 28 and len(payload) >= 2:
                fu = fu_a_per_ch.setdefault(ch, {"start": 0, "middle": 0, "end": 0})
                fu_hdr = payload[1]
                if (fu_hdr >> 7) & 1:
                    fu["start"] += 1
                elif (fu_hdr >> 6) & 1:
                    fu["end"] += 1
                else:
                    fu["middle"] += 1
        if m:
            marker_set += 1

        if len(samples) < 5:
            samples.append({
                "v": b0 >> 6, "p": p_bit, "x": x_bit, "cc": cc, "m": m, "pt": pt,
                "seq": seq, "ts": ts, "ssrc": hex(ssrc), "ext_words": ext_words,
                "rtp_hdr": raw[pos + 4:pos + 16].hex(),
                "payload_first16": payload[:16].hex() if payload else "(empty)",
                "payload_len": len(payload),
            })
        pos = pkt_end

    if pkt_count == 0:
        print("\n!! no parseable interleaved RTP packets found — server may have framing quirks")
        print(f"   raw[:64] = {raw[:64].hex()}")
        return 1

    print(f"\ninterleaved RTP packets: {pkt_count}")
    print(f"channels: {dict(ch_counter)}")
    for ch in sorted(pt_per_ch):
        label = f"  [{roles[ch]}]" if ch in roles else ""
        print(f"  ch{ch}: PT_distribution={dict(pt_per_ch[ch])}{label}")
        modes = first_byte_per_ch.get(ch)
        if modes:
            print(f"        first-byte modes: "
                  f"{[(hex(b), c) for b, c in modes.most_common(8)]}")
        fu = fu_a_per_ch.get(ch)
        if fu:
            print(f"        H.264 FU-A frags: start={fu['start']} "
                  f"middle={fu['middle']} end={fu['end']}  (complete IDRs require "
                  f"start >= end; missing end = depack drops the slice)")
    print(f"X-bit set:        {x_count}/{pkt_count} ({100 * x_count // max(1, pkt_count)}%)")
    print(f"P-bit set:        {p_count}/{pkt_count} ({100 * p_count // max(1, pkt_count)}%)")
    print(f"max CSRC count:   {cc_max}")
    if ext_words_dist:
        print(f"ext words mode:   {ext_words_dist.most_common(3)}")
    print(f"marker bit set:   {marker_set}/{pkt_count}  (RTP marker = end-of-frame; 0 = cam never marks boundary)")

    print(f"\n--- {len(samples)} sample packets ---")
    for i, p in enumerate(samples):
        print(f"  pkt[{i}] V={p['v']} P={p['p']} X={p['x']} CC={p['cc']} M={p['m']} "
              f"PT={p['pt']} seq={p['seq']} ts={p['ts']} ssrc={p['ssrc']} ext_words={p['ext_words']}")
        print(f"        rtp_hdr={p['rtp_hdr']}")
        print(f"        payload[{p['payload_len']}B] hex={p['payload_first16']}")

    print("\nIf a stream won't validate or capture, paste this output into an "
          "issue at https://github.com/Andrei-Dr/depackr/issues")
    return 0
