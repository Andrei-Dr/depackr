#!/bin/bash
# depackr vs ffmpeg A/V edge on the identical stream, N pairs.
#
# Both tools capture the same known-edge source (gst_rtsp_server.py). The
# source's own marker skew is intrinsic and cancels in the depackr-minus-ffmpeg
# difference, so what remains is depackr's TRUE added A/V error. Each edge is
# drift-corrected (measure_edge_onset.py fits per-pair offset vs time and takes
# the t=0 intercept) to remove the marker-period mismatch.
#
# Usage: run_matrix.sh [rtsp_url] [python] [pairs]
#   rtsp_url : the gst_rtsp_server.py endpoint (default rtsp://127.0.0.1:8554/edge)
#   python   : interpreter with depackr[capture] installed (default: python3)
#   pairs    : number of depackr/ffmpeg pairs (default 5)
#
# Requires: ffmpeg, ffprobe, and a python3 with numpy for measure_edge_onset.py.
set -u
URL="${1:-rtsp://127.0.0.1:8554/edge}"
PY="${2:-python3}"
PAIRS="${3:-5}"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
RULER="$HERE/measure_edge_onset.py"
SECONDS_PER=14

edge() { "$PY" "$RULER" "$1" 2>/dev/null | "$PY" -c \
  "import sys,json;print(json.load(sys.stdin).get('edge_at_t0_ms'))" 2>/dev/null; }

for i in $(seq 1 "$PAIRS"); do
  "$PY" -c "
from depackr.transports.rtsp import clip_rtsp_stream
r = clip_rtsp_stream('$URL', '$WORK/dp_$i.mp4', seconds=$SECONDS_PER, audio=True)
print('dp$i', round(r.audio.sync_offset_ms, 1), r.audio.sync_source)
"
  ffmpeg -v error -rtsp_transport tcp -i "$URL" -t "$SECONDS_PER" \
    -c copy -y "$WORK/ff_$i.mkv" 2>/dev/null
done

echo "=== depackr - ffmpeg edge_at_t0_ms (drift-corrected) ==="
for i in $(seq 1 "$PAIRS"); do
  echo "pair$i depackr=$(edge "$WORK/dp_$i.mp4") ffmpeg=$(edge "$WORK/ff_$i.mkv")"
done
rm -rf "$WORK"
