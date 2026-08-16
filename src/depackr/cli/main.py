# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""depackr command-line interface.

Subcommands:
  validate <url>            liveness gate; exit 0 iff frames flow
  snap     <url> <out.jpg>  one keyframe JPEG        ([capture] extra)
  clip     <url> <out>      short clip               ([capture] extra)
  probe    <url>            dump the RTP wire shape for a bug report
"""
from __future__ import annotations

import argparse
import base64
import sys

from .._version import __version__
from ..constants import DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--connect-timeout", type=float, default=DEFAULT_CONNECT_TIMEOUT)
    p.add_argument("--read-timeout", type=float, default=DEFAULT_READ_TIMEOUT)
    p.add_argument("--token", default=None, metavar="BEARER",
                   help="bearer token for WHEP endpoints that want one "
                        "(RFC 9725 §4); hosted services and Broadcast Box "
                        "use the stream key here. Ignored by rtsp:// and "
                        "rtp://, which have no equivalent.")


def _transport_kwargs(args) -> dict:
    """Only pass --token to transports that accept one.

    rtsp:// and rtp:// have no bearer concept, and handing them an unexpected
    keyword would turn a scheme mismatch into a TypeError from inside the
    dispatch rather than a clear message.
    """
    return {"token": args.token} if args.token else {}


def _media_lines(sdp: dict) -> list[str]:
    """Describe the tracks an SDP advertises, and what depackr makes of them.

    Split out to be testable without a server, and shared so `validate` answers
    the question `clip --audio` raises: *is there sound here, and can this
    library use it?* Resolution goes through the same
    ``audio_format_from_sdp`` the clip path uses, so the two cannot disagree
    about whether a track is usable.
    """
    from ..depacketize.codecs import audio_format_from_sdp, codec_supported

    lines = []
    video = (sdp or {}).get("video") or {}
    name = (video.get("codec") or {}).get("name")
    if name:
        res = video.get("resolution") or {}
        size = f"  {res['width']}x{res['height']}" if res.get("width") else ""
        ok = "" if codec_supported(name.lower(), kind="video") else "  [unsupported]"
        lines.append(f"video:    {name}{size}{ok}")

    audio = (sdp or {}).get("audio") or {}
    if not audio:
        lines.append("audio:    none advertised")
        return lines

    fmt = audio_format_from_sdp(sdp)
    aname = (audio.get("codec") or {}).get("name") or "?"
    if fmt is None:
        # Advertised but unresolvable: the track is real and `clip --audio`
        # will report it dropped, so saying "none" here would be a lie that
        # sends someone looking in the wrong place.
        lines.append(f"audio:    {aname}  [unsupported — clip will drop it]")
    else:
        # Deliberately does not predict copy-versus-transcode. That decision is
        # `plan_audio`'s and depends on the output container, which `validate`
        # does not have — an earlier draft said "normalized to aac" and was
        # wrong for Opus, which is copied. `clip` reports what it actually did.
        lines.append(f"audio:    {aname}/{fmt.clock_rate}/{fmt.channels}  "
                     f"-> {fmt.codec}  [clip --audio can carry it]")
    return lines


def _cmd_validate(args) -> int:
    from .. import validate
    result = validate(args.url, timeout=args.connect_timeout,
                      read_timeout=args.read_timeout,
                      **_transport_kwargs(args))
    print(f"url:      {result.url}")
    if result.rtsp:
        print(f"describe: {result.rtsp.describe_code} ({result.rtsp.describe_auth})")
        print(f"setup:    {result.rtsp.setup_code} ({result.rtsp.setup_auth})")
    for line in _media_lines(result.sdp):
        print(line)
    if result.whep:
        # Codec and payload type first: the server picks both, neither is
        # necessarily what was offered, and they are the two fields that
        # explain a session which connects cleanly and then yields nothing.
        print(f"post:     {result.whep.http_status}")
        print(f"codec:    {result.whep.codec} (pt {result.whep.payload_type})")
        if result.whep.ice_state or result.whep.dtls_state:
            print(f"ice/dtls: {result.whep.ice_state} / {result.whep.dtls_state}")
    print(f"server:   {result.server}")
    print(f"ok:       {result.ok}")
    if result.rtp and not result.rtp.clean:
        r = result.rtp
        print(f"rtp:      {r.packets_missing} missing, "
              f"{r.packets_recovered} recovered, "
              f"{r.packets_dropped_late} too late, "
              f"{r.fragments_dropped} fragments dropped")
    if result.error:
        print(f"error:    {result.error}")
    print(f"elapsed:  {result.elapsed_ms}ms")
    return 0 if result.ok else 1


def _cmd_snap(args) -> int:
    from .. import validate
    result = validate(args.url, timeout=args.connect_timeout,
                      read_timeout=args.read_timeout, do_capture=True,
                      **_transport_kwargs(args))
    cap = result.capture
    if not cap or not cap.success or not cap.data:
        err = (cap.error if cap else None) or result.error or "no frame captured"
        print(f"snap failed: {err}", file=sys.stderr)
        return 1
    with open(args.out, "wb") as f:
        f.write(base64.b64decode(cap.data))
    print(f"wrote {args.out}  {cap.width}x{cap.height} {cap.codec}")
    return 0


def _cmd_clip(args) -> int:
    from .. import capture_clip_from_url
    result = capture_clip_from_url(args.url, args.out, seconds=args.seconds,
                                   **_transport_kwargs(args),
                                   timeout=args.connect_timeout,
                                   read_timeout=args.read_timeout,
                                   audio=args.audio, auto=args.auto)
    if not result.success:
        print(f"clip failed: {result.error}", file=sys.stderr)
        return 1
    print(f"wrote {result.path}  {result.frames} frames  "
          f"{result.duration_s:.2f}s  {result.bytes_written} bytes  "
          f"{result.codec}")
    # Loud, not buried: the file is not at the path that was asked for, and a
    # caller scripting around this needs to know before it goes looking.
    if result.substituted_from:
        print(f"  container substituted: {result.codec} cannot be written as "
              f"{result.substituted_from} — wrote {result.path} instead")
    if result.dropped_incomplete:
        print(f"  dropped {result.dropped_incomplete} frames damaged by packet loss")
    if result.skipped_pre_keyframe:
        print(f"  skipped {result.skipped_pre_keyframe} frames before the "
              f"first keyframe (clip starts on a decodable frame)")
    if result.audio is not None:
        a = result.audio
        if a.action == "dropped":
            print(f"  audio dropped: {a.detail}")
        else:
            if a.action == "transcode":
                print(f"  audio {a.codec} -> {a.output_codec}  "
                      f"{a.duration_s:.2f}s ({a.detail})")
            else:
                print(f"  audio {a.codec} copied  {a.duration_s:.2f}s")
            # Which alignment path ran decides how much the A/V offset can be
            # trusted, and the two answers are orders of magnitude apart. A
            # file whose sound is a few hundred ms out is not obviously wrong
            # to look at, so the only way to know is to be told.
            if a.sync_source == "rtcp":
                print(f"  a/v synced from RTCP sender reports "
                      f"(offset {a.sync_offset_ms:+.1f}ms vs arrival order)")
            else:
                print("  a/v aligned by arrival order — no sender report "
                      "arrived; offset is approximate")
    return 0


def _cmd_probe(args) -> int:
    from .probe import run_probe
    return run_probe(args.url, read_secs=args.seconds,
                     timeout=args.connect_timeout,
                     read_timeout=args.read_timeout)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="depackr",
                                     description="Verify, snapshot, and depacketize RTP/RTSP streams.")
    parser.add_argument("--version", action="version", version=f"depackr {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="liveness gate (exit 0 iff frames flow)")
    p_val.add_argument("url")
    _add_common(p_val)
    p_val.set_defaults(func=_cmd_validate)

    p_snap = sub.add_parser("snap", help="capture one keyframe JPEG ([capture] extra)")
    p_snap.add_argument("url")
    p_snap.add_argument("out")
    _add_common(p_snap)
    p_snap.set_defaults(func=_cmd_snap)

    p_clip = sub.add_parser("clip", help="capture a short clip ([capture] extra)")
    p_clip.add_argument("url")
    p_clip.add_argument("out")
    p_clip.add_argument("--audio", action="store_true",
                        help="also carry the audio track, normalized to AAC "
                             "(rtsp/whep only; never fails the clip)")
    p_clip.add_argument("--auto", action="store_true",
                        help="write a container the codec fits when the "
                             "requested one cannot carry it (never re-encodes)")
    p_clip.add_argument("--seconds", type=float, default=5.0,
                        help="media seconds to capture (from RTP timestamps)")
    _add_common(p_clip)
    p_clip.set_defaults(func=_cmd_clip)

    p_probe = sub.add_parser("probe",
                             help="dump RTP wire shape for troubleshooting "
                                  "(rtsp:// only)")
    p_probe.add_argument("url")
    p_probe.add_argument("--seconds", type=float, default=8.0,
                         help="wall-clock seconds to collect RTP after PLAY "
                              "(note: clip's --seconds is media time)")
    _add_common(p_probe)
    p_probe.set_defaults(func=_cmd_probe)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
