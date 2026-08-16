# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""CLI arg-parsing + probe wire-dump tests (no network)."""
from __future__ import annotations

import pytest
from synth import build_xbit_extension_raw

import depackr.cli.probe
from depackr.cli.main import _media_lines, build_parser
from depackr.cli.probe import _dump_wire_shape, _parse_probe_target
from depackr.net.sdp import parse_sdp


def test_parser_validate():
    args = build_parser().parse_args(["validate", "rtsp://h/s"])
    assert args.command == "validate"
    assert args.url == "rtsp://h/s"


def test_parser_probe():
    args = build_parser().parse_args(["probe", "rtsp://h/s", "--seconds", "3"])
    assert args.command == "probe"
    assert args.seconds == 3


@pytest.mark.parametrize("command", ["validate", "snap", "clip", "probe"])
def test_every_subcommand_takes_the_common_flags(command):
    """`probe` was the one without them, so `--read-timeout` — the flag most
    likely to be reached for on a stream that is slow rather than broken —
    was an error on the command whose entire job is slow, broken streams."""
    argv = [command, "rtsp://h/s"]
    if command in ("snap", "clip"):
        argv.append("/tmp/out")
    argv += ["--connect-timeout", "3", "--read-timeout", "7"]

    args = build_parser().parse_args(argv)

    assert args.connect_timeout == 3
    assert args.read_timeout == 7


def test_probe_honours_the_timeouts_it_accepts():
    """Accepting a flag and ignoring it is worse than rejecting it. Pinned by
    signature rather than by a slow server: the failure is a value not being
    threaded through, which no reachable timing test distinguishes from a fast
    network."""
    import inspect

    from depackr.cli.probe import run_probe

    params = inspect.signature(run_probe).parameters
    assert {"timeout", "read_timeout"} <= set(params), (
        f"run_probe cannot receive the timeouts the parser accepts: "
        f"{sorted(params)}"
    )


def test_parse_probe_target_adds_scheme_and_splits_userinfo():
    host, port, path, user, passwd = _parse_probe_target("admin:?*@198.51.100.23:8554/live")
    assert host == "198.51.100.23"
    assert port == 8554
    assert path == "/live"
    assert user == "admin"
    assert passwd == "?*"


def test_dump_wire_shape_prints_distributions(capsys):
    rc = _dump_wire_shape(build_xbit_extension_raw(5))
    assert rc == 0
    out = capsys.readouterr().out
    assert "interleaved RTP packets: 5" in out
    assert "X-bit set:" in out


def test_dump_wire_shape_no_packets_returns_1(capsys):
    rc = _dump_wire_shape(b"\x00" * 32)
    assert rc == 1
    assert "no parseable interleaved RTP" in capsys.readouterr().out


def _sdp(*media: str) -> dict:
    lines = ["v=0", "o=- 0 0 IN IP4 198.51.100.23", "s=-", *media]
    return parse_sdp("\r\n".join(lines) + "\r\n")


VIDEO = ["m=video 0 RTP/AVP 96", "a=rtpmap:96 H264/90000"]


def test_validate_reports_the_video_codec():
    """It reported one for WHEP and not for RTSP, so `validate rtsp://…` said
    nothing at all about what the stream is."""
    lines = _media_lines(_sdp(*VIDEO))

    assert any(line.startswith("video:") and "H264" in line for line in lines)


def test_validate_says_when_there_is_no_audio_rather_than_staying_silent():
    """Absence is an answer. Printing nothing is indistinguishable from the
    command not knowing how to look."""
    lines = _media_lines(_sdp(*VIDEO))

    assert "audio:    none advertised" in lines


def test_validate_resolves_an_audio_track_the_way_clip_would():
    """`clip --audio` is the question this line exists to pre-answer, so it goes
    through the same resolver — a divergence here would tell someone their
    stream has usable sound when the clip path disagrees."""
    lines = _media_lines(_sdp(*VIDEO, "m=audio 0 RTP/AVP 8",
                              "a=rtpmap:8 PCMA/8000"))

    audio = next(line for line in lines if line.startswith("audio:"))
    assert "PCMA" in audio
    assert "pcm_alaw" in audio, audio
    assert "8000/1" in audio, "rate and channel count decide the decode"


@pytest.mark.parametrize("rtpmap,expected", [
    ("PCMA/8000", "pcm_alaw"),
    ("opus/48000/2", "opus"),
])
def test_validate_does_not_predict_what_the_muxer_will_do(rtpmap, expected):
    """It said "normalized to aac" for every usable track, which is false for
    Opus — that one is copied. The copy-versus-transcode decision belongs to
    `plan_audio` and depends on the output container, which `validate` has no
    knowledge of. Duplicating the policy here means two places to keep in step
    and one of them with less information."""
    lines = _media_lines(_sdp(*VIDEO, "m=audio 0 RTP/AVP 96",
                              f"a=rtpmap:96 {rtpmap}"))

    audio = next(line for line in lines if line.startswith("audio:"))
    assert expected in audio
    assert "aac" not in audio, (
        f"claims an output codec it cannot know: {audio!r}"
    )


def test_an_advertised_but_unusable_audio_track_is_not_reported_as_absent():
    """The dangerous middle case: a real track depackr cannot depacketize.
    Saying "none advertised" would send someone looking at their camera."""
    lines = _media_lines(_sdp(*VIDEO, "m=audio 0 RTP/AVP 9",
                              "a=rtpmap:9 G722/8000"))

    audio = next(line for line in lines if line.startswith("audio:"))
    assert "none advertised" not in audio
    assert "G722" in audio and "unsupported" in audio


def test_media_lines_survive_an_empty_sdp():
    """rtp:// validation has no SDP at all unless one was supplied."""
    assert _media_lines({}) == ["audio:    none advertised"]


def test_validate_actually_prints_the_media_lines(monkeypatch, capsys):
    """The tests above exercise the formatter, and would all stay green if
    `_cmd_validate` stopped calling it. This is the wire between them."""
    import argparse

    import depackr
    from depackr.cli.main import _cmd_validate
    from depackr.transports._result import StreamValidation

    stub = StreamValidation(url="rtsp://198.51.100.23/live", ok=True,
                            transport="rtsp",
                            sdp=_sdp(*VIDEO, "m=audio 0 RTP/AVP 8",
                                     "a=rtpmap:8 PCMA/8000"))
    monkeypatch.setattr(depackr, "validate", lambda *a, **kw: stub)

    rc = _cmd_validate(argparse.Namespace(url=stub.url, connect_timeout=1.0,
                                          read_timeout=1.0, token=None))

    out = capsys.readouterr().out
    assert rc == 0
    assert "video:" in out and "H264" in out
    assert "audio:" in out and "PCMA" in out


def _clip_result(**audio_kw):
    from depackr.codec.audio_out import AudioTrack
    from depackr.codec.clip import ClipResult

    return ClipResult(success=True, path="/tmp/c.mp4", codec="h264", frames=30,
                      duration_s=2.0, bytes_written=1234,
                      audio=AudioTrack(**audio_kw))


def _run_clip(monkeypatch, capsys, result):
    import depackr
    from depackr.cli.main import _cmd_clip

    monkeypatch.setattr(depackr, "capture_clip_from_url",
                        lambda *a, **kw: result)
    # Built by the real parser rather than by hand: a hand-rolled Namespace
    # duplicates the CLI's surface and then silently diverges from it, so a
    # new flag breaks these tests instead of being covered by them.
    from depackr.cli.main import build_parser
    args = build_parser().parse_args(
        ["clip", "rtsp://198.51.100.23/live", "/tmp/c.mp4",
         "--seconds", "2.0", "--audio"])
    rc = _cmd_clip(args)
    return rc, capsys.readouterr().out


def test_clip_says_the_audio_was_synced_from_sender_reports(monkeypatch, capsys):
    """A/V accuracy is a split, not a figure: the RTCP path is sub-frame and
    arrival anchoring is approximate to hundreds of milliseconds. A file that
    is 300 ms out does not look wrong, so which path ran has to be stated."""
    rc, out = _run_clip(monkeypatch, capsys, _clip_result(
        codec="PCMA", output_codec="aac", action="transcode", detail="x",
        duration_s=2.0, sync_source="rtcp", sync_offset_ms=-48.0))

    assert rc == 0
    assert "RTCP sender reports" in out
    assert "-48.0ms" in out


def test_clip_says_when_the_alignment_was_only_arrival_order(monkeypatch, capsys):
    """The common path — most cameras never send SR — and the one where the
    number cannot be trusted. Silence here reads as "synced"."""
    rc, out = _run_clip(monkeypatch, capsys, _clip_result(
        codec="PCMA", output_codec="aac", action="transcode", detail="x",
        duration_s=2.0, sync_source="arrival", sync_offset_ms=0.0))

    assert rc == 0
    assert "arrival order" in out
    assert "approximate" in out


def test_a_dropped_audio_track_claims_no_sync_at_all(monkeypatch, capsys):
    """There is no alignment to report when nothing was written, and printing
    one would suggest the file has sound in it."""
    rc, out = _run_clip(monkeypatch, capsys, _clip_result(
        action="dropped", detail="rtp has no signaling for a second stream"))

    assert rc == 0
    assert "audio dropped" in out
    assert "arrival" not in out and "RTCP" not in out


# ── the container policy at the CLI surface (§26b) ───────────────────────────

def _run_clip_argv(monkeypatch, capsys, result, argv):
    """Drive `clip` through the real parser with an arbitrary argv."""
    import depackr
    from depackr.cli.main import _cmd_clip, build_parser

    seen = {}

    def _capture(url, out_path, **kw):
        seen.update(kw)
        seen["out"] = out_path
        return result

    monkeypatch.setattr(depackr, "capture_clip_from_url", _capture)
    rc = _cmd_clip(build_parser().parse_args(argv))
    return rc, capsys.readouterr(), seen


def test_the_auto_flag_reaches_the_capture_call():
    """The flag is inert unless it is threaded all the way down, and every
    layer between argparse and `capture_clip` is a place to drop it."""
    from depackr.cli.main import build_parser

    assert build_parser().parse_args(
        ["clip", "rtsp://198.51.100.7/s", "/tmp/o.mkv"]).auto is False
    assert build_parser().parse_args(
        ["clip", "rtsp://198.51.100.7/s", "/tmp/o.mkv", "--auto"]).auto is True


def test_clip_forwards_auto_to_the_transport(monkeypatch, capsys):
    from depackr.codec.clip import ClipResult

    _, _, seen = _run_clip_argv(
        monkeypatch, capsys,
        ClipResult(success=True, path="/tmp/o.mkv", codec="vp8", frames=10),
        ["clip", "whep://198.51.100.7/w", "/tmp/o.mp4", "--auto"])

    assert seen.get("auto") is True


def test_a_substituted_container_is_reported_loudly(monkeypatch, capsys):
    """The file is not where it was asked for. A caller scripting around this
    goes looking at the requested path and finds nothing, so silence here is
    the failure mode — §26b calls for reporting it rather than burying it."""
    from depackr.codec.clip import ClipResult

    rc, out, _ = _run_clip_argv(
        monkeypatch, capsys,
        ClipResult(success=True, path="/tmp/o.mkv", codec="vp8", frames=10,
                   duration_s=2.0, bytes_written=99,
                   substituted_from="/tmp/o.mp4"),
        ["clip", "whep://198.51.100.7/w", "/tmp/o.mp4", "--auto"])

    assert rc == 0
    assert "/tmp/o.mkv" in out.out
    assert "/tmp/o.mp4" in out.out
    assert "substituted" in out.out


def test_an_unsubstituted_clip_says_nothing_about_containers(monkeypatch, capsys):
    """The report must not fire on the ordinary path, where it would be noise
    claiming something happened that did not."""
    from depackr.codec.clip import ClipResult

    rc, out, _ = _run_clip_argv(
        monkeypatch, capsys,
        ClipResult(success=True, path="/tmp/o.mkv", codec="vp8", frames=10,
                   duration_s=2.0, bytes_written=99),
        ["clip", "whep://198.51.100.7/w", "/tmp/o.mkv"])

    assert rc == 0
    assert "substituted" not in out.out


def test_a_refused_container_exits_nonzero_with_the_reason(monkeypatch, capsys):
    """The refusal has to survive as an error, not a quiet success with no
    file. Exit status is what a script reads."""
    from depackr.codec.clip import ClipResult

    rc, out, _ = _run_clip_argv(
        monkeypatch, capsys,
        ClipResult(success=False, codec="vp8",
                   error="vp8 cannot be written to mp4 — use mkv webm, or --auto"),
        ["clip", "whep://198.51.100.7/w", "/tmp/o.mp4"])

    assert rc == 1
    assert "mkv" in out.err and "--auto" in out.err


def test_probe_does_not_build_its_own_handshake():
    """`_establish_play` documents itself as the one implementation of the
    DESCRIBE/SETUP/PLAY dance. It was not: `probe` had a second one, and the
    copy missed the aggregate-versus-track PLAY URL fallback, so the
    troubleshooting command failed against a server that scopes PLAY to the
    presentation — 400 before a single packet was read.

    A behavioral test cannot see this coming back, because a *new* second copy
    would be written against whatever server the author had to hand and pass on
    it. Naming the requests is the thing to forbid.
    """
    import ast
    import pathlib

    source = pathlib.Path(
        depackr.cli.probe.__file__).read_text()  # type: ignore[union-attr]
    tree = ast.parse(source)

    issued = {node.value for node in ast.walk(tree)
              if isinstance(node, ast.Constant) and isinstance(node.value, str)
              and node.value in {"DESCRIBE", "SETUP", "PLAY", "TEARDOWN"}}

    assert not issued, (
        f"cli/probe.py names RTSP methods {sorted(issued)} — it is building its "
        f"own handshake again. Use transports.rtsp._establish_play, which owns "
        f"the auth retries and the aggregate-versus-track PLAY URL fallback; a "
        f"second copy drifts from it silently and only fails on strict servers."
    )
    assert "_establish_play" in source, (
        "probe must run the shared handshake, not a private one"
    )
