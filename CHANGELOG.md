# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0]

First public release.

### Added

- **Transport-agnostic RTP depacketize core**, pure stdlib. Packet model,
  ordering and loss accounting, fragment reassembly with an explicit loss
  contract, access-unit assembly, and wire diagnostics (`diagnose_rtp`).
- **Seven video codecs** — H.264 (RFC 6184), H.265 (RFC 7798, including
  DONL/DOND ordering), MPEG-4 Part 2 (RFC 3016), MJPEG (RFC 2435, with
  reconstructed Huffman tables), VP8 (RFC 7741), VP9
  (draft-ietf-payload-vp9), and AV1 (AOMedia RTP payload spec).
- **Four audio families** — G.711, G.726 (both packings), Opus, and AAC in
  both RFC 3640 and RFC 6416 LATM encapsulations.
- **Three transports** — RTSP (`rtsp://`), RTP-direct over UDP including
  multicast (`rtp://`), and WHEP (`whep://`, `whep+http://`). WHEP uses aiortc
  for ICE/DTLS/SRTP only and taps decrypted RTP for depackr's own
  depacketizer, which is why HEVC works over WHEP where browsers will not.
- **`validate`** — a real liveness gate: `DESCRIBE → SETUP → PLAY`, reporting
  success only when RTP actually flows.
- **`snap`** — in-process keyframe capture to JPEG, no ffmpeg subprocess.
- **`clip`** — true stream-copy remux, never re-encoding video, with opt-in
  `--audio` that normalizes to AAC and downgrades to a video-only clip with a
  stated reason rather than ever failing the capture.
- **Codec × container policy** — an unwritable pair is refused *before* the
  wire is read, naming the containers that would work; `--auto` substitutes a
  working container losslessly and reports the substitution.
- **`probe`** — RTP wire-shape dump for troubleshooting, with passwords
  redacted.
- Tolerant URL and SDP parsing for non-compliant firmware, basic and digest
  auth, and RTCP sender-report parsing for exact A/V sync.

### Known limitations

- `rtp://` misidentifies VP8 as MJPEG. Bare RTP carries no signaling, so codec
  detection falls back to a payload heuristic that a real VP8 keyframe
  satisfies. Pass an SDP (`--sdp`) to resolve the codec explicitly. See
  `docs/transports.md` §26g.
- AV1 `clip` has one independent wire confirmation rather than two: publishing
  AV1 into RTSP requires ffmpeg 7.0 or newer (RFC 9134), and a 6.x build
  answers `400`.

[Unreleased]: https://github.com/Andrei-Dr/depackr/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Andrei-Dr/depackr/releases/tag/v0.1.0
