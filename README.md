# depackr

[![ci](https://github.com/Andrei-Dr/depackr/actions/workflows/ci.yml/badge.svg)](https://github.com/Andrei-Dr/depackr/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](https://github.com/Andrei-Dr/depackr)
[![license](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

Verify, snapshot, clip, and depacketize RTP/RTSP streams — in pure Python,
without shelling out to `ffmpeg`.

`depackr` is a from-scratch RTP depacketizer (H.264 / H.265 / MPEG-4 / MJPEG /
VP8 / VP9 / AV1 video, plus G.711 / G.726 / Opus / AAC audio) with RTSP,
RTP-direct and WHEP clients, an in-process keyframe-capture path, and short
clips with optional audio. It's built to work
across the long tail of mismatched vendor firmware that trips up naive clients,
and to tell a genuinely-alive stream from one that answers `200 OK` and then
sends nothing.

> **Status:** first standalone release. RTSP, RTP-direct and WHEP are all
> implemented — the depacketize core is transport-agnostic by design, and each
> transport landed as an addition rather than a refactor. Seven video codecs
> and four audio families; clips can carry audio, normalized to AAC.

## Why

- **Liveness, not lies.** A `DESCRIBE`/`SETUP` `200 OK` doesn't mean a stream
  delivers frames. `depackr` runs the full `DESCRIBE → SETUP → PLAY` gate and
  only reports success when RTP data actually flows — so firmware that
  acknowledges everything and sends nothing is correctly reported as failed.
- **No ffmpeg subprocess.** Depacketize RTP and decode a keyframe in-process —
  no per-stream fork/exec, no full ffmpeg pipeline just to grab one frame.
  Validation is pure-stdlib; snapshot/clip is an optional `[capture]` extra.
- **Handles the junk.** Tolerant URL parsing (unencoded passwords), RTP
  extension headers, FU-A/FU fragmentation, DON ordering, sprop parameter-set
  reconstruction, hand-built MJPEG Huffman tables.
- **Audio that never costs you the clip.** Opt in with `--audio` and depackr
  carries the audio track too, normalizing whatever the camera sends (G.711,
  G.726, Opus, AAC) to AAC so it fits `.mp4`/`.mkv`/`.mov`. If the audio
  genuinely can't be decoded, the clip is still written video-only with a stated
  reason — never aborted. `snap` stays a single video frame by name.
- **Troubleshoot fast.** `depackr probe <url>` dumps the RTP wire shape
  (channels, X/P bits, extension words, FU-A balance, sample packets) so a
  stream that won't depacketize is easy to diagnose — paste it into an issue.
- **H.265 over WebRTC, which browsers still won't do.** WHEP ingest taps
  decrypted RTP below the WebRTC stack's own codec handling, so depackr
  depacketizes HEVC off a WHEP wire even though the underlying stack has no
  H.265 support of any kind. Verified end to end against MediaMTX passthrough.
  Nothing about WebRTC forbids HEVC; the gap is player adoption.

## Benchmark: depackr vs ffmpeg

Measured against a benchmark set of **real-world RTSP streams spanning H.264 and
H.265**, capturing the two jobs depackr exists for: a single keyframe snapshot
and a short stream-copy clip. depackr runs in-process (pure Python + PyAV);
ffmpeg runs as a subprocess. Both measured by the identical yardstick — peak RSS
and CPU-seconds of the whole process via `getrusage`, so depackr's number
*includes* the CPython + PyAV import baseline (~39 MB), the honest cost of using
it.

### Resource footprint

Compared over the **paired subset** — streams where *both* tools succeeded — so
the medians describe the same population rather than each tool's own easy cases.
Median [p25–p75].

| Job | depackr RSS | ffmpeg RSS | depackr CPU | ffmpeg CPU |
|-----|-------------|------------|-------------|------------|
| snap H.264 | **60.1 MB** [53–67] | 116.0 MB [91–121] | **0.27 s** | 0.44 s |
| snap H.265 | **61.9 MB** [52–87] | 127.2 MB [107–157] | **0.31 s** | 0.46 s |
| clip H.264 | **45.6 MB** [45–48] | 64.4 MB [64–67] | **0.21 s** | 0.35 s |
| clip H.265 | **66.3 MB** [66–67] | 79.5 MB [79–82] | **0.24 s** | 0.36 s |

depackr holds a snapshot in **about half the memory** of an ffmpeg subprocess
(49–52%) and around two-thirds the CPU. On clip it is 71–83% the RSS. The
depacketize work itself is a thin layer over the fixed interpreter baseline.

Wall-clock time is deliberately not compared: it is dominated by the packet-read
window, identical for both tools, and would measure that parameter rather than
the tools.

### Capture success

| Job | depackr | ffmpeg |
|-----|---------|--------|
| snap H.264 | **93%** | 76% |
| snap H.265 | **88%** | 85% |
| clip H.264 (video-only) | **95%** | 73% |
| clip H.265 (video-only) | **86%** | 80% |

Every depackr clip counted as a success is a genuine full-length clip: the
harness ffprobes each output and rejects anything under 1.0 s against the 2 s
request (same gate applied to both tools), so a truncated file with a valid
header cannot inflate the rate. depackr's successful clips run 1.90–2.25 s
(median 2.03 s).

The gap is not noise. On the streams ffmpeg missed but depackr captured, ffmpeg
failed at input-open with *"Invalid data found when processing input"* — its
demuxer rejecting a malformed SDP or handshake before reading a packet. depackr
captures these because its RTSP client and SDP parser are deliberately tolerant
of the quirks real cameras ship. This is the library's reason to exist: it
depacketizes streams a stricter general-purpose tool declines to open.

### The `-c copy` foot-gun

The obvious ffmpeg clip command — `ffmpeg -i URL -t 2 -c copy out.mp4` — copies
*every* track, and an MP4 container cannot hold the ADPCM/G.726 audio many
cameras carry alongside the video. ffmpeg then aborts the whole output,
**silently losing the video clip too**:

| | H.264 | H.265 |
|-|-------|-------|
| naive `-c copy` succeeds | 40% | 11% |
| `-map 0:v -c:v copy` succeeds | 73% | 80% |

In this sample, naive stream-copy lost the majority of H.265 clips and a third
of H.264 clips that video-only remuxing recovers. depackr never loses a clip
this way. By default the clip is video-only — no `-map 0:v` to remember. With
`--audio` it *keeps* the sound the strict path throws away: depackr normalizes
whatever the camera sent to AAC, which every container accepts, rather than
copying an incompatible codec into a container that refuses it and aborting.

The one case where depackr also declines is the *video* codec — VP8 into
`.mp4`, say. The difference is where and how loudly: depackr answers before it
reads a packet, names the containers that would work, and `--auto` writes one
of them. ffmpeg discovers it after the capture and drops the output. Being
tolerant where ffmpeg is strict, and explicit where it is silent, is the whole
point.

<details>
<summary>Methodology</summary>

- Streams pre-filtered to ones known to be capturable, so a failure is the
  tool's, not a dead source. Transient failures re-confirmed before counting.
- snap artifact matched: both write a JPEG (depackr decodes 1 frame + encodes;
  ffmpeg `-frames:v 1 out.jpg`). clip = stream-copy remux, neither re-encodes.
- clip success is gated on real media duration (ffprobe ≥ 1.0 s against the 2 s
  request), same for both tools — a valid-header truncated file is not a
  success. This closes a blind spot where an early-exit clip could have counted
  as a pass on file size alone.
- Each measurement is its own subprocess: `getrusage` `RUSAGE_CHILDREN` reports
  cumulative-max RSS, so sharing a launcher across tools contaminates the peak.
- Tool order alternated per stream so connection-setup cold cost distributes.

</details>

## Support matrix

### Video codecs × RTP payload modes

Depacketization is pure-stdlib. Decode-to-JPEG needs the `[capture]` extra.

| Codec | Spec | Single unit | Aggregation | Fragmentation | Extradata from SDP | Decode → JPEG |
|-------|------|:----------:|:-----------:|:-------------:|:------------------:|:-------------:|
| **H.264** | RFC 6184 | ✅ | ✅ STAP-A | ✅ FU-A | ✅ `sprop-parameter-sets` | ✅ `[capture]` |
| **H.265 / HEVC** | RFC 7798 | ✅ | ✅ AP (+DONL/DOND) | ✅ FU (+DONL) | ✅ `sprop-vps/sps/pps` | ✅ `[capture]` |
| **MPEG-4 Part 2** | RFC 3016 | ✅ | — | ✅ VOP slices | ✅ `config=` | ✅ `[capture]` |
| **MJPEG** | RFC 2435 | ✅ | — | ✅ fragment offset | ✅ standard DHT | ✅ (direct JFIF) |
| **VP8** | RFC 7741 | ✅ | — | ✅ payload descriptor | — none in the format | ✅ `[capture]` |
| **VP9** | `draft-ietf-payload-vp9` | ✅ | — | ✅ B/E flags | — none in the format | ✅ `[capture]` |
| **AV1** | AOMedia RTP payload spec | ✅ | ✅ OBU elements | ✅ Z/Y continuation | — none in the format | ✅ `[capture]` |

VP9 and AV1 have no RFC number — both payload formats are still drafts, which
is also why `ffmpeg` needs `-strict experimental` to *send* them.

RTP wire handling applies across all codecs: interleaved TCP framing, X-bit
extension headers, CSRC lists, P-bit padding, and V=2 resync on misaligned
buffers.

### Audio codecs (clips, opt-in via `--audio`)

Depacketization is pure-stdlib; muxing audio into a clip needs the `[capture]`
extra. Output is normalized to **AAC** so every container accepts it — codecs
that are already container-native are copied, the rest are transcoded. Audio is
additive and never fails a clip: if a track can't be decoded, the clip is
written video-only with the reason on `result.audio`.

| Codec | RFC | Depacketize | Into the clip |
|-------|-----|:-----------:|:-------------|
| **G.711** (A-law / µ-law) | 3551 | ✅ | transcode → AAC |
| **G.726** (ADPCM) | 3551 / 5391 | ✅ | transcode → AAC |
| **Opus** | 7587 | ✅ | copied (container-native) |
| **AAC** (`mpeg4-generic` RFC 3640, `MP4A-LATM` RFC 6416) | 3640 / 6416 | ✅ | copied |

`snap` is a single video frame by name and never carries audio. Audio rides
RTSP and WHEP clips; RTP-direct has no second-track signaling.

### Transports

| Transport | Status | Entry point |
|-----------|--------|-------------|
| **RTSP** (TCP interleaved) | ✅ implemented | `validate_rtsp_stream` / `validate("rtsp://…")` |
| **RTP-direct** (UDP, incl. multicast) | ✅ implemented | `validate_rtp_stream` / `validate("rtp://…")` |
| **WHEP** (WebRTC) | ✅ implemented | `validate_whep_stream` / `validate("whep://…")` |

The depacketize / capture core is transport-agnostic, so new transports are
additive — see [`docs/transports.md`](docs/transports.md).

**Codec availability is per transport, not universal.** RTSP and RTP-direct
carry all seven. WHEP carries **H.264, VP8, VP9, AV1 and H.265** — MJPEG and
MPEG-4 are excluded because they have no WebRTC payload mapping at all, not by
choice. Anything depackr cannot depacketize is left out of the SDP offer
rather than failing after negotiation.

### Capabilities

| Capability | Dependency | Notes |
|------------|-----------|-------|
| Liveness gate (DESCRIBE→SETUP→PLAY, RTP-data proof) | stdlib | catches "200 OK but no frames" |
| Tolerant URL parse/build (unencoded passwords) | stdlib | handles `?*`-style vendor passwords |
| Basic + Digest auth (RFC 2069 & 2617 qop) | stdlib | same-socket 401→retry, per-request re-auth |
| SDP parse + `a=control` resolution | stdlib | static-PT codec inference (RFC 3551) |
| RTP wire diagnostics (`diagnose_rtp` / `probe`) | stdlib | dump the wire shape for troubleshooting |
| Keyframe snapshot / short clip | `[capture]` (PyAV+Pillow) | in-process decode, no subprocess |
| Audio on clips, normalized to AAC | `[capture]` (PyAV) | opt-in `--audio`; degrades to video-only with a reason, never aborts |
| Codec/container planning + `--auto` | stdlib | refuses an unwritable pair *before* the wire; substitutes losslessly, never re-encodes |

### Test coverage

Two suites, deliberately. The default run is hermetic — no network, no
subprocesses, canned sockets and synthesized RTP — and is the commit gate. The
real-wire suite is opt-in (`pytest -m integration`) and runs the whole stack
against a locally spawned [MediaMTX](https://github.com/bluenviron/mediamtx)
fed by `ffmpeg -f lavfi -i testsrc2`, so it manufactures its own camera
reproducibly with no hardware involved.

Each catches what the other structurally cannot: the hermetic suite can script
packet loss, reordering and sequence-space wraparound that a healthy wire never
produces, while the real wire caught a PLAY-scope bug (RFC 2326 §10.5 scopes
PLAY to the presentation URL, not the SETUP track URL) that no canned socket
would have modeled.

## Install

```bash
pip install depackr            # pure-stdlib: validate + depacketize + diagnostics
pip install "depackr[capture]" # + PyAV/Pillow for JPEG snapshots and clips
pip install "depackr[whep]"    # + aiortc for WHEP/WebRTC ingest
```

Requires Python 3.12+.

## Quick start

```python
import depackr

# Canonical, transport-qualified entrypoint:
result = depackr.validate_rtsp_stream("rtsp://user:pass@198.51.100.23:554/stream1")
print(result.ok, result.rtsp.describe_code, result.rtsp.setup_code)

# Transport-specific detail hangs off the result; `result.rtp` carries the
# depacketizer's own counters (loss, reordering, abandoned fragments).
if result.rtp:
    print(result.rtp.packets_missing, result.rtp.packets_recovered)

# Or the scheme-dispatch shortcut (routes on the URL scheme):
result = depackr.validate("rtsp://198.51.100.23/stream1")
result = depackr.validate("rtp://0.0.0.0:5004")   # local bind, ffmpeg convention

# Snapshot a keyframe (requires the [capture] extra):
result = depackr.validate_rtsp_stream(url, do_capture=True)
if result.capture and result.capture.success:
    jpeg = result.capture.data   # base64 JPEG

# Clip with audio (requires the [capture] extra). Audio is opt-in and never
# fails the clip — result.audio reports what happened to the track:
result = depackr.clip_rtsp_stream(url, "out.mp4", seconds=5, audio=True)
if result.audio:
    print(result.audio.action, result.audio.codec)  # e.g. "transcode" "PCMA"

# Not every codec fits every container — VP8 cannot go into .mp4 at all, and
# that is refused before the wire is read. `auto=True` substitutes a container
# that works and reports it, so always read result.path rather than assuming
# the one you asked for:
result = depackr.clip_rtsp_stream(url, "out.mp4", seconds=5, auto=True)
if result.substituted_from:
    print(f"asked for {result.substituted_from}, wrote {result.path}")
```

## CLI

```bash
depackr validate rtsp://host/stream                     # liveness gate, exit 0 if frames flow
depackr snap     rtsp://host/stream out.jpg             # one keyframe   ([capture])
depackr clip     rtsp://host/stream out.mp4 --seconds 5 # short clip     ([capture])
depackr clip     rtsp://host/stream out.mp4 --audio     # clip with audio (→ AAC)
depackr clip     rtsp://host/stream out.mp4 --auto      # write .mkv if .mp4 can't hold it
depackr probe    rtsp://host/stream                     # dump RTP wire shape

depackr validate rtp://0.0.0.0:5004                     # RTP-direct: the URL is a local bind
depackr snap     whep://host/live/whep out.jpg          # WHEP/WebRTC     ([whep])
depackr validate whep://host/whep --token STREAMKEY     # bearer auth, RFC 9725 §4
```

`depackr probe` prints the RTP wire distributions (channels, X/P bits, ext
words, first-byte modes, FU-A balance, sample packets). If a stream won't
validate or capture, attach its output to an issue.

### Containers, and why `clip` sometimes refuses

`clip` is a stream copy, so the container has to accept the codec as it
arrived. Not every pair works — **VP8 cannot go into `.mp4` at all** — and
depackr refuses those *before* reading the wire, since both the codec and the
extension are known up front:

```
$ depackr clip rtsp://host/stream out.mp4
clip failed: vp8 cannot be written to mp4 — use mkv webm, or --auto
```

`--auto` means *never get stuck*: it substitutes a container that works,
writes the corrected extension, and says so.

```
$ depackr clip rtsp://host/stream out.mp4 --auto
wrote out.mkv  74 frames  3.00s  221184 bytes  vp8
  container substituted: vp8 cannot be written as out.mp4 — wrote out.mkv instead
```

It changes the container freely, because that is lossless, and normalizes
audio — but it **never re-encodes video**. A codec with no compatible
container anywhere is still refused rather than transcoded.

| Codec | `.mp4` | `.mkv` | `.webm` |
|-------|:------:|:------:|:-------:|
| H.264 / H.265 / MPEG-4 | ✅ | ✅ | — |
| MJPEG | ✅ | ✅ | — |
| VP8 | **refused** | ✅ | ✅ |
| VP9 / AV1 | ✅ | ✅ | ✅ |

## Known limitations

Two gaps are deliberate and documented rather than unnoticed, so that a reader
who trips over one knows it is a decision and not a bug:

- **`rtp://` reports VP8 as MJPEG.** Bare RTP carries no signaling at all, so
  the codec has to be guessed from the payload — and a real VP8 keyframe
  satisfies the RFC 2435 heuristic that runs first. Tightening that heuristic
  would risk MJPEG, which works today, to serve a transport that can always be
  told the answer instead: pass an SDP with `--sdp` and the codec is resolved
  explicitly. A test pins the wrong answer on purpose, so a real fix goes red
  rather than passing silently. `docs/transports.md` §26g has the reasoning.
- **AV1 `clip` has one independent wire confirmation, not two.** Publishing AV1
  into RTSP needs ffmpeg 7.0 or newer (RFC 9134); a 6.x build answers `400` and
  cannot run the test at all. The path is proven — this is a narrower evidence
  base than the other six codecs have, and worth saying so.

## Design

`depackr` is layered by concern, not by transport. Only `transports/` is
transport-specific; the depacketizer, SDP parser, and codec/capture layers are
shared. See [`docs/transports.md`](docs/transports.md) for the contract that
keeps adding a transport a clean addition rather than a refactor.

## License

Apache-2.0.
