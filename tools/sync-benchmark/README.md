# A/V sync-accuracy benchmark

A maintainer-run measurement of how accurately depackr places audio relative to
video in a clip, versus `ffmpeg`. It is **not** part of the test suite: it needs
`gst-rtsp-server`, which is not `brew`-installable and not in the integration
harness, so wiring it as a test would only ever produce a skip on CI. The method
and the number live here instead, reproducible by anyone who installs the
dependency.

## The number

On the RTCP-SR path, depackr's audio placement is within **~2 ms of ffmpeg** on
the identical stream — measured differentially, drift-corrected, stable across
five pairs (depackr and ffmpeg edges landed −130.0 ms and −128.0 ms
respectively, every pair; the −2.0 ms difference is depackr's added error, and
the shared −128/−130 is the source's own marker skew, which cancels).

## Why differential, and why gst

Two things make a naive absolute measurement wrong, and the method works around
both:

1. **The source is not truly same-instant.** `videotestsrc` and `audiotestsrc`
   share the pipeline *clock* but not marker *phase* — they are independent
   generators, so the video luma-flip and the audio tick are a fixed but nonzero
   distance apart at the source (~130 ms here). That offset is present in an
   `ffmpeg -c copy` capture with depackr nowhere in the loop, so it is the
   source's, not depackr's. Measuring **depackr's edge minus ffmpeg's on the
   identical stream** cancels it.

2. **The markers have slightly different periods.** AAC's 1024-sample frame grid
   and frame-rate rounding make the audio and video markers drift apart a few ms
   per cycle. `measure_edge_onset.py` fits the per-pair offset against time and
   takes the **t=0 intercept**, removing the drift.

`gst-rtsp-server` is used as the source rather than republishing through a media
server because depackr's exact alignment is the **RTCP sender-report path**, and
gst emits SRs frequently and deterministically. A server that delivers SRs
sparsely (or only after a ~10 s interval) drops a short clip onto the
arrival-order fallback, where the offset is a per-session approximation of
hundreds of ms rather than the sub-frame SR-path figure — and on that path the
depackr-vs-ffmpeg differential does **not** cancel, because each tool anchors
independently. So the sub-frame number genuinely requires the deterministic SR
source; there is no media-server shortcut.

## Files

- `gst_rtsp_server.py` — the known-edge H.264 + G.711 RTSP source.
- `run_matrix.sh` — captures N depackr/ffmpeg pairs and prints the
  drift-corrected edge of each.
- `measure_edge_onset.py` — the onset ruler: detects the audio-tick and
  video-flip rising edges in a file, pairs them, and reports the drift-corrected
  A/V edge at t=0.

## Reproduce

Install GStreamer with gst-rtsp-server (see the header of
`gst_rtsp_server.py`), plus `ffmpeg`, and a Python with `depackr[capture]` and
`numpy`. Then:

```bash
# terminal 1 — the source
python3 tools/sync-benchmark/gst_rtsp_server.py 8554

# terminal 2 — the measurement (pairs default to 5)
tools/sync-benchmark/run_matrix.sh rtsp://127.0.0.1:8554/edge /path/to/.venv/bin/python
```

Each `pairN depackr=… ffmpeg=…` line should show the two edges within a couple
of ms of each other; their difference is depackr's added A/V error.

## A caveat on reproduction

This is a maintainer's measurement, not a turnkey one. `gst-rtsp-server` media
factories are sensitive to how the pipeline is threaded, and the exact source
here has been observed to need per-environment tuning to stay up under a
dual-track interleaved RTSP client — the `queue` elements in the launch string
are one such fix, and a given GStreamer build may want more (or an alternate
encoder to `openh264enc`). The **method** is the durable part: a single known
source, captured by depackr and by ffmpeg, differenced and drift-corrected so
the source's own skew cancels. If the bundled source will not stay up in your
environment, any source that emits H.264 + G.711 with a correlated per-second
marker on each track and delivers RTCP SRs works the same way — swap it in and
the measurement is unchanged.
