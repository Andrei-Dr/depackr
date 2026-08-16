# Contributing to depackr

## Reporting a stream that fails to validate or capture

`depackr` targets the long tail of non-compliant vendor firmware, so the most
valuable bug reports include the **RTP wire shape** of the failing stream. Run:

```bash
depackr probe 'rtsp://user:pass@host:port/path'
```

and paste the output into your issue. It prints:

- the DESCRIBE/SETUP/PLAY handshake results,
- the RTP wire distributions (channels, X/P bits, CSRC, ext-words, first-byte
  modes, FU-A start/middle/end balance, marker bit), and
- a few sample packet headers.

Passwords are redacted in probe output, so it's safe to paste. That output is
usually enough to diagnose the depacketization path even when the camera is
reachable only to you.

If you're calling the library directly, `depackr.diagnose_rtp(raw_rtp_bytes)`
returns the same wire-shape dict — include that instead.

## Development

```bash
python -m venv .venv
.venv/bin/pip install -e ".[dev]"     # dev pulls [capture], [whep] and ruff
.venv/bin/ruff check src tests
.venv/bin/pytest                       # hermetic suite — the commit gate
```

**`ffprobe` is required even for the hermetic suite.** "Hermetic" here means no
network, not no binaries: a handful of tests assert on what a written file
really contains by reading it back with `ffprobe`, because a muxer that writes
a plausible-looking lie is precisely what they exist to catch. Without it on
`PATH` they fail rather than skip — deliberately, since silently not running a
read-back proof is worse than a red build. `brew install ffmpeg` (macOS) or
`apt install ffmpeg` (Debian/Ubuntu).

### Real-wire tests

Tests marked `integration` spawn a local MediaMTX and publish to it with
ffmpeg. They need both binaries and take a couple of minutes, so they are
opt-in — `pyproject.toml` carries `addopts = "-m 'not integration'"` and the
plain `pytest` above is therefore the *hermetic* suite, not everything.

```bash
brew install mediamtx ffmpeg
.venv/bin/pytest -m integration
```

**Gotcha worth knowing before it costs you ten minutes:** that default applies
even when you name a single test explicitly. This

```bash
.venv/bin/pytest tests/integration/test_rtsp_roundtrip.py::test_a_clean_wire_reports_no_loss
```

prints `1 deselected in 0.02s` and runs nothing, with no indication that a
marker filter was the reason. Pass `-m integration` whenever you name an
integration node directly.

The validation / depacketize core is **pure stdlib** — that's a hard invariant.
`import depackr` must never pull PyAV/Pillow (enforced by
`tests/test_layering.py`). Keep `import av` / `PIL` strictly lazy inside the
capture functions.

## Architecture

Layered by concern; only `transports/` is transport-specific. Before adding a
codec, transport, or shared helper, read
[`docs/transports.md`](docs/transports.md) — nothing under `depacketize/`,
`codec/`, or `net/` may import `depackr.transports`.

### Adding a codec is more than a depacketizer

A depacketizer that passes its own tests is not yet a codec anyone can use.
Selection lives in tables the codec's own tests never touch, and missing one
fails in a way that looks like a half-working codec rather than an unrouted
one — `validate` passes while `clip` reports `unknown_codec`. The full
checklist is `docs/transports.md` §26e; the short version:

1. The depacketizer module under `depacketize/`, plus a `CodecSpec` row in
   `_CODEC_SPECS` **and** an entry in `PYAV_CODEC_NAMES` (`codecs.py`). Both:
   the loss-conformance suite parametrizes over the second, so registering
   only the first passes silently and leaves the codec unverified.
2. `SDP_TO_PYAV` — how an `a=rtpmap` name becomes a codec format.
3. `CONTAINERS_BY_CODEC` (`codec/_container.py`) — without a row, `clip`
   refuses every container, including under `--auto`.
4. `WHEP_CODECS` (`transports/_whep_codecs.py`), plus `_NEEDS_REGISTRATION`
   if aiortc does not ship the codec itself.
5. `DECODER_NAMES` — only if the decoder answers to a different name than the
   codec (AV1 alone so far).

Three of those have generic guards that fail for any codec missing a row, so
the suite will tell you. It will not tell you about the WHEP offer.

## Wire-diagnostic stability

`diagnose_rtp`'s output keys are **load-bearing** — downstream tooling and tests
key off them, so changing the shape is a deliberate, documented, breaking change
rather than a casual refactor.
