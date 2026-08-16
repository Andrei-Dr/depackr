"""**A PyAV ``add_stream`` is an encoder, and an encoder owns its extradata.**

This has now bitten three times in one phase, in three different places, and
every time the symptom was silence rather than an error:

1. **Video mux.** Every clip depackr wrote carried libx264's default
   High-profile ``avcC`` instead of the stream's own parameter sets. Invisible
   on sources that repeat SPS/PPS in-band — which cameras commonly do — and
   fatal on one that does not.
2. **Audio copy.** Confirmed identical: assigning a deliberately wrong
   ``AudioSpecificConfig`` to an AAC stream and reading the file back returns
   the encoder's, not ours.
3. **Opus.** Survives only by coincidence — ``OpusHead`` is a pure function of
   rate and channel count, so what depackr synthesizes happens to be
   byte-identical to what libopus derives from the same values.

The assignment never fails. ``stream.codec_context.extradata = x`` returns
happily and is discarded when the container header is written, so any test that
asserts on *what was passed in* passes forever. That is precisely how this hid
for three phases.

Two guards, because neither is sufficient alone. The AST scan below makes a new
``add_stream`` call site a deliberate decision rather than an oversight; the
read-back tests in ``test_muxer_extradata.py`` prove the existing sites are
actually right. A grep-style guard cannot tell whether the extradata came out
correct, and a behavioral test cannot notice a fourth mux path nobody wrote a
test for.
"""
from __future__ import annotations

import ast
import pathlib

CODEC_DIR = pathlib.Path(__file__).resolve().parent.parent / "src" / "depackr" / "codec"

#: Every place in ``codec/`` allowed to build an encoder-backed output stream,
#: as ``(module, enclosing function)``. Each one either does not carry
#: extradata, or is proven by a read-back test in ``test_muxer_extradata.py``.
#:
#: **Adding a row here is the decision this test exists to force.** Before you
#: do, answer: does this stream need out-of-band configuration? If yes, either
#: use ``add_stream_from_template`` off a demuxer that parsed the real thing —
#: which is how the video path was fixed — or add a test that writes a file and
#: reads the extradata back out of it.
ALLOWED_ADD_STREAM = {
    # Fallback for the NAL codecs, where the template route is preferred and
    # taken. Also the *only* route for VP8, VP9 and AV1, which have no raw
    # elementary demuxer to build a template from (IVF is a container, not
    # bare frames; AV1's template route raises on the decoder name).
    #
    # Justified differently for the two groups, and the list demands one or
    # the other. VP8/VP9 carry no out-of-band configuration at all, so there
    # is nothing for the encoder to overwrite. **AV1 does not have that
    # excuse** — it has an `av1C`, the encoder builds one, and it is correct
    # only because the dimensions handed to it come from `_dimensions()`.
    # Both claims are proven by read-back in `test_muxer_extradata.py`,
    # AV1's alongside a fixture that drives the wrong-dimension failure.
    ("clip.py", "_video_stream"),
    ("audio_out.py", "add_audio_stream"),
}


def _add_stream_sites() -> set[tuple[str, str]]:
    """Every ``.add_stream(...)`` call in ``codec/``, with its function."""
    found: set[tuple[str, str]] = set()
    for path in sorted(CODEC_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Attribute)
                        and inner.func.attr == "add_stream"):
                    found.add((path.name, node.name))
    return found


def test_no_unreviewed_encoder_backed_output_stream():
    """A new ``add_stream`` call site has to be added to the allow-list above,
    which is the point: it makes someone read why the list exists."""
    unexpected = _add_stream_sites() - ALLOWED_ADD_STREAM

    assert not unexpected, (
        f"new add_stream call site(s) in codec/: {sorted(unexpected)}.\n"
        f"add_stream builds an ENCODER, and the encoder overwrites extradata "
        f"when the container header is written — silently, after accepting the "
        f"assignment. If this stream carries out-of-band configuration, either "
        f"use add_stream_from_template off a demuxer that parsed the real "
        f"thing, or add a read-back test to test_muxer_extradata.py. Then add "
        f"the site to ALLOWED_ADD_STREAM."
    )


def test_the_allow_list_has_not_gone_stale():
    """A removed call site should shrink the list, not linger in it granting
    permission to something that no longer exists."""
    missing = ALLOWED_ADD_STREAM - _add_stream_sites()

    assert not missing, (
        f"ALLOWED_ADD_STREAM names call sites that are gone: {sorted(missing)}"
    )


def test_the_video_path_prefers_the_template_route():
    """The fallback in `_video_stream` is allowed to exist; being *reached* on
    an ordinary H.264 stream is the regression."""
    source = (CODEC_DIR / "clip.py").read_text()

    assert "add_stream_from_template" in source, (
        "the template route is how the video path carries the stream's own "
        "parameter sets — losing it silently reinstates the encoder's"
    )
