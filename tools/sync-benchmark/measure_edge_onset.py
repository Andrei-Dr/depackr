"""Single-event A/V edge ruler. The source gates video-flash and audio-tone
from ONE t-expression (window on every 2s), so the video luma RISE and the
audio energy RISE are the same source event. Measure both rise-onset times in
the output file and pair them: the median (audio_onset - video_onset) is the
true A/V edge the file carries. 0 => audio and video co-incident.

Run: measure_edge_onset.py <mediafile>
"""
import json
import subprocess
import sys

import numpy as np

path = sys.argv[1]

# --- audio energy onsets (rising edges of the tone window) ---
pcm = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", path, "-map", "0:a", "-ar", "8000",
     "-ac", "1", "-f", "s16le", "-"], capture_output=True).stdout
a = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
sr = 8000
hop = int(sr * 0.002)  # 2 ms resolution
env = np.array([np.sqrt(np.mean(a[i:i+hop] ** 2))
                for i in range(0, len(a) - hop, hop)])
env_t = np.arange(len(env)) * 0.002
# binarize: in-window vs silence
a_hi = env > (0.3 * env.max())
a_onsets = env_t[1:][(~a_hi[:-1]) & (a_hi[1:])]  # low->high transitions

# --- video luma onsets (rising edges of the white flash) ---
raw = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", path, "-vf", "scale=16:16,format=gray",
     "-f", "rawvideo", "-"], capture_output=True).stdout
npx = 16 * 16
nfr = len(raw) // npx
luma = np.frombuffer(raw[:nfr*npx], dtype=np.uint8).reshape(nfr, npx).mean(1)
pr = subprocess.run(
    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
     "stream=avg_frame_rate", "-of", "json", path], capture_output=True).stdout
num, den = json.loads(pr)["streams"][0]["avg_frame_rate"].split("/")
fps = float(num) / float(den)
v_t = np.arange(nfr) / fps
v_hi = luma > (luma.min() + luma.max()) / 2.0
v_onsets = v_t[1:][(~v_hi[:-1]) & (v_hi[1:])]


def pair_edges(a_on, v_on, tol=0.5):
    """Match each video onset to the nearest audio onset within tol seconds;
    return the signed differences (audio - video)."""
    diffs = []
    for vt in v_on:
        if not len(a_on):
            break
        j = np.argmin(np.abs(a_on - vt))
        if abs(a_on[j] - vt) <= tol:
            diffs.append(a_on[j] - vt)
    return diffs


diffs = pair_edges(a_onsets, v_onsets)
edge_ms = float(np.median(diffs)) * 1000.0 if diffs else None

# Drift-corrected edge: the two markers can have slightly different PERIODS
# (e.g. video flip 1.993s vs audio 2.0s), so per-pair diff drifts linearly.
# Fit diff vs video-onset-time and take the intercept = edge extrapolated to
# t=0, which removes the period-mismatch confound.
edge0_ms = None
if diffs:
    vt_paired = []
    for vt in v_onsets:
        if len(a_onsets):
            j = int(np.argmin(np.abs(a_onsets - vt)))
            if abs(a_onsets[j] - vt) <= 0.5:
                vt_paired.append(vt)
    if len(vt_paired) >= 2:
        m, b = np.polyfit(np.array(vt_paired), np.array(diffs), 1)
        edge0_ms = float(b) * 1000.0
        drift_ms_per_s = float(m) * 1000.0
    else:
        edge0_ms = edge_ms
        drift_ms_per_s = 0.0

print(json.dumps({
    "file": path.split("/")[-1],
    "n_audio_onsets": int(len(a_onsets)),
    "n_video_onsets": int(len(v_onsets)),
    "n_paired": len(diffs),
    "true_edge_ms": None if edge_ms is None else round(edge_ms, 2),
    "edge_at_t0_ms": None if edge0_ms is None else round(edge0_ms, 2),
    "per_pair_ms": [round(d * 1000, 1) for d in diffs[:8]],
    "first_audio_onsets": [round(t, 3) for t in a_onsets[:5].tolist()],
    "first_video_onsets": [round(t, 3) for t in v_onsets[:5].tolist()],
}))
