# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""`depackr probe` against a real server.

`probe` is the command a user runs when nothing else works, and it had no
real-wire coverage at all — so it was the one entrypoint free to drift away from
the handshake the other two share. It did: it PLAYed the per-track control URL
directly, which a strict server refuses (400), while `validate` and `clip` PLAY
the presentation URL and fall back to the track URL only if that is rejected.
The diagnostic tool failed on exactly the streams it exists to diagnose.

These tests are integration-only on purpose. The bug was in *which URI the
handshake targets*, and no canned socket asserts that — a fixture replies to
whatever it is sent.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


def test_probe_reaches_play_and_dumps_packets(publish, capsys):
    """The regression. Reaching PLAY is the whole precondition for a wire dump;
    without it `probe` prints a status line and exits non-zero."""
    from depackr.cli.probe import run_probe

    url = publish("h264", path="probeplay")

    rc = run_probe(url, read_secs=3.0)

    out = capsys.readouterr().out
    assert rc == 0, out
    assert "PLAY      200" in out, out
    assert "interleaved RTP packets:" in out, out


def test_probe_shows_the_audio_track_too(publish, capsys):
    """A clip can now carry sound, so a stream that misbehaves *with* audio has
    to be diagnosable. Video-only SETUP means the audio channel never appears on
    the wire and `probe` cannot see the thing being asked about."""
    from depackr.cli.probe import run_probe

    url = publish("h264", path="probeav", audio="pcma")

    rc = run_probe(url, read_secs=3.0)

    out = capsys.readouterr().out
    assert rc == 0, out
    assert "audio" in out.lower(), out
    assert "ch2:" in out, f"no audio RTP arrived on channel 2:\n{out}"


def test_probe_still_works_on_a_stream_with_no_audio(publish, capsys):
    """Asking for audio is best effort. A video-only server must dump exactly as
    before rather than failing over an absent track."""
    from depackr.cli.probe import run_probe

    url = publish("h264", path="probenoaudio")

    rc = run_probe(url, read_secs=3.0)

    out = capsys.readouterr().out
    assert rc == 0, out
    assert "ch0:" in out
    assert "ch2:" not in out
