"""Real-wire harness: ffmpeg testsrc2 → MediaMTX → depackr, all on loopback.

MediaMTX doesn't capture anything, it republishes what is pushed to it, and the
feed is synthetic — so the harness manufactures its own camera, reproducibly,
with no hardware and no network anywhere in the picture.

Deselected by default (``addopts = -m 'not integration'``) so the hermetic suite
stays the commit gate. Run with ``pytest -m integration``.

Design constraints, all of which have bitten someone before:

* **Ephemeral ports chosen per run**, never MediaMTX's defaults. A dev server
  already on 8554 or 8889 would otherwise redden the suite in a way that looks
  exactly like a depackr bug.
* **Poll for readiness, never sleep and hope.** A fixed sleep is either flaky on
  a loaded machine or slow on an idle one, and it silently becomes both.
* **Teardown in ``finally``.** A test failure, an assertion, or Ctrl-C must not
  leak a media server that keeps listening after the suite exits.
* **Skip loudly.** A missing binary means the real-wire path was *not* proven;
  that has to be visible, not a silent green.
"""
from __future__ import annotations

import json
import pathlib
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

import pytest

MEDIAMTX = shutil.which("mediamtx")
FFMPEG = shutil.which("ffmpeg")

# How long a locally spawned process gets to start listening / publishing.
_READY_TIMEOUT = 20.0
_POLL_INTERVAL = 0.05
_STOP_TIMEOUT = 5.0

# ffmpeg encoder arguments per codec. Adding a codec to the real-wire matrix is
# a row here plus a parametrize id — the same shape as the hermetic hole-punch
# test's registry, so the two matrices stay comparable.
ENCODERS: dict[str, list[str]] = {
    "h264": ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
             "-g", "15", "-pix_fmt", "yuv420p"],
    # repeat-headers=1 puts VPS/SPS/PPS before every keyframe, which is what
    # real cameras do. Without it x265 emits them once at startup, so any
    # receiver that joins mid-stream — which is every receiver here — never
    # gets the parameter sets and cannot decode a thing.
    "hevc": ["-c:v", "libx265", "-preset", "ultrafast",
             "-x265-params", "log-level=none:keyint=15:repeat-headers=1",
             "-pix_fmt", "yuv420p"],
    # +global_header makes ffmpeg advertise the VOS/VOL configuration as the
    # RFC 6416 `config=` fmtp parameter. MPEG-4 sends those headers once at the
    # start of the stream and never repeats them, so without this a receiver
    # joining mid-stream has no decoder configuration by any route — which is
    # exactly why the RFC defines the SDP parameter, and what real cameras do.
    "mpeg4": ["-c:v", "mpeg4", "-g", "15", "-pix_fmt", "yuv420p",
              "-flags", "+global_header"],
    # realtime/cpu-used 8 because libvpx's default deadline is "good", which
    # on a `-re` publisher encodes slower than real time and starves the
    # stream. A fixed bitrate keeps the frames small enough that a keyframe
    # fits a handful of RTP packets rather than dozens.
    "vp8": ["-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8",
            "-g", "15", "-b:v", "500k", "-pix_fmt", "yuv420p"],
    # `-strict experimental` is required, not optional: ffmpeg's RTP muxer
    # refuses to packetize VP9 without it ("Packetizing VP9 is experimental
    # and its specification is still in draft state"), and the publisher then
    # exits having written nothing — which looks like a depackr failure.
    "vp9": ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8",
            "-g", "15", "-b:v", "400k", "-pix_fmt", "yuv420p",
            "-strict", "experimental"],
    # Same `-strict experimental` gate as VP9 — the AV1 RTP payload format is
    # also still a draft as far as ffmpeg is concerned. preset 10 keeps
    # libsvtav1 encoding faster than real time on a `-re` publisher.
    "av1": ["-c:v", "libsvtav1", "-preset", "10", "-g", "15", "-b:v", "400k",
            "-pix_fmt", "yuv420p", "-strict", "experimental"],
    # -huffman default is required, not cosmetic: ffmpeg's mjpeg encoder
    # emits optimized Huffman tables by default, RFC 2435 mandates the
    # standard ones, and libavformat's RTP muxer then refuses to packetize
    # every single frame — the publisher runs happily and sends nothing.
    # (This is the same constraint that makes depackr rebuild the standard
    # tables on receive: the payload never carries them.)
    "mjpeg": ["-c:v", "mjpeg", "-q:v", "5", "-huffman", "default",
              "-pix_fmt", "yuvj420p"],
}

# Audio encoders for the A/V matrix. G.711 leads because it is what cameras
# overwhelmingly emit (A-law / µ-law) and because PyAV refuses to mux it into an
# .mp4, so it is the pairing that exercises the transcode rung rather than
# skipping past it.
AUDIO_ENCODERS: dict[str, list[str]] = {
    "pcma": ["-c:a", "pcm_alaw", "-ar", "8000", "-ac", "1"],
    "pcmu": ["-c:a", "pcm_mulaw", "-ar", "8000", "-ac", "1"],
    "g726": ["-c:a", "g726", "-ar", "8000", "-ac", "1", "-b:a", "32k"],
    "opus": ["-c:a", "libopus", "-ar", "48000", "-ac", "2", "-b:a", "64k"],
    # Cameras rarely emit AAC, so this is the only place the RFC 3640 path
    # meets an implementation that did not write it.
    "aac": ["-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "64k"],
}

#: A tone rather than silence. Silence transcodes to a valid, correctly-timed,
#: entirely empty track, so every assertion about the audio would pass on a
#: pipeline that decoded nothing.
AUDIO_SOURCE = "sine=frequency=440:sample_rate={rate}"

#: A source whose picture and sound change at the *same instant*, for measuring
#: A/V sync in the written file rather than trusting the timeline arithmetic.
#: The screen goes white and a 1 kHz tone starts together, twice a second, both
#: driven from the same filter-graph time `t`, so the alignment is ground truth
#: rather than something depackr also computed.
#:
#: **Two limits, both measured, before trusting a number off this source.**
#:
#: These are two separate `-f lavfi -i` inputs, and separate inputs do not share
#: a start of time: video lavfi has been measured taking ~0.96 s to its first
#: frame while an audio source starts at 0, which lands as a ~960 ms A/V skew in
#: the packet timestamps. A genuinely same-instant source needs **one
#: `filter_complex` graph** with `settb`/`setpts`/`asetpts` onto a common origin;
#: done that way the first packet PTS come out V=0.000 / A=0.046.
#:
#: The pattern is also *periodic*, so any offset is only ever recoverable modulo
#: one second, and AAC's 1024-sample frame grid adds a +24 ms-per-cycle ramp to
#: the measured tone onsets. See the comment in
#: `test_the_picture_and_the_sound_change_at_the_same_time`.
#:
#: Both are fine for the gross-desync guard this drives, and disqualifying for
#: an accuracy figure — that needs a single-event source and a differential
#: against a reference decoder on the identical stream.
#:
#: `volume`'s `enable` bypasses the filter when false rather than muting, so the
#: gate is written the other way round — volume 0 during the *silent* half.
#: Built on testsrc2 rather than a flat color, deliberately: a flat source is
#: the one that omits in-band parameter sets (see `FLAT_VIDEO`), and using it
#: here would couple a sync test to a video-initialization concern.
SYNC_VIDEO = ("testsrc2=size={w}x{h}:rate=25,"
              "drawbox=x=0:y=0:w={w}:h={h}:color=white:t=fill:"
              r"enable='gte(mod(t\,1)\,0.5)'")
SYNC_AUDIO = ("sine=frequency=1000:sample_rate=8000,"
              r"volume=volume=0:enable='lt(mod(t\,1)\,0.5)'")

#: A near-flat source, used by the muxer-extradata regression test.
#:
#: What makes it useful is that it signals SPS/PPS **only in SDP** and never
#: repeats them in-band, which is what exposes an output stream initialized from
#: an encoder's defaults instead of the stream's own parameter sets. It also
#: happens to provoke pure STAP-A, which is how the defect was first found, but
#: the packetization is incidental — see the docstring on that test.
FLAT_VIDEO = "color=c=black:s={w}x{h}:r=25"

FRAME_WIDTH = 320
FRAME_HEIGHT = 240


def require_binaries() -> None:
    """Skip with a reason that makes the gap obvious, not a quiet pass."""
    missing = [name for name, path in (("mediamtx", MEDIAMTX), ("ffmpeg", FFMPEG))
               if path is None]
    if missing:
        pytest.skip(
            f"{' and '.join(missing)} not on PATH — the real-wire integration "
            f"path was NOT exercised, only this skip. Install with: "
            f"brew install {' '.join(missing)}"
        )


def free_port() -> int:
    """Ask the OS for an unused port. Bound and released, so a race is possible
    but vanishingly unlikely on loopback within one test run."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _stop(proc: subprocess.Popen | None) -> None:
    """Terminate, wait, then SIGKILL. Never leaves the process running."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=_STOP_TIMEOUT)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=_STOP_TIMEOUT)
        except subprocess.TimeoutExpired:
            pass


def _await(predicate, proc: subprocess.Popen, what: str,
           timeout: float = _READY_TIMEOUT) -> None:
    """Poll until ``predicate()`` is true, the process dies, or time runs out.

    Checking ``proc.poll()`` each round means a process that exits immediately
    (bad config, port collision) fails in milliseconds with its own output
    attached, instead of after the full timeout with no explanation.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"{what}: process exited early with code {proc.returncode}\n"
                f"{_drain(proc)}"
            )
        if predicate():
            return
        time.sleep(_POLL_INTERVAL)
    _stop(proc)
    raise RuntimeError(f"{what}: not ready within {timeout}s\n{_drain(proc)}")


def _spawn(argv: list[str], log_dir) -> subprocess.Popen:
    """Start a child with its output going to a file, not a pipe.

    A PIPE nobody reads during the run fills the OS buffer and blocks the child
    forever — a hang that looks like "the server never became ready". A file
    can't backpressure, and it is still readable for diagnostics.
    """
    log = open(log_dir / f"{pathlib.Path(argv[0]).name}.log", "w+")  # noqa: SIM115
    proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, text=True)
    proc._depackr_log = log  # type: ignore[attr-defined]
    return proc


def _drain(proc: subprocess.Popen) -> str:
    log = getattr(proc, "_depackr_log", None)
    if log is None:
        return ""
    try:
        log.flush()
        log.seek(0)
        return log.read().strip()[:2000]
    except Exception:
        return ""


@dataclass
class MediaMtx:
    """A running MediaMTX instance on loopback."""
    rtsp_port: int
    api_port: int
    whep_port: int

    def rtsp_url(self, path: str) -> str:
        return f"rtsp://127.0.0.1:{self.rtsp_port}/{path}"

    def whep_url(self, path: str) -> str:
        """The plaintext WHEP endpoint for a path — MediaMTX serves WHEP at
        ``/<path>/whep`` on its WebRTC port. ``whep+http://`` is depackr's
        plaintext scheme (``whep://`` is the TLS one)."""
        return f"whep+http://127.0.0.1:{self.whep_port}/{path}/whep"

    def path_ready(self, path: str) -> bool:
        """True once MediaMTX reports a publisher feeding ``path``."""
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.api_port}/v3/paths/get/{path}", timeout=1
            ) as resp:
                return bool(json.load(resp).get("ready"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return False

    def api_up(self) -> bool:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{self.api_port}/v3/paths/list", timeout=1
            ) as resp:
                return resp.status == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False


#: Every listener MediaMTX offers is either bound to an ephemeral port or turned
#: off, because this fixture runs concurrently with itself.
#:
#: **`moq: no` is load-bearing, not tidiness.** MediaMTX's MoQ listener defaults
#: to a *fixed* port with no ephemeral option, so a second instance fails to
#: bind and takes the whole server down with it — which surfaces as a dozen-plus
#: unrelated RTSP tests failing at once, nowhere near whatever change enabled
#: it. Anything added here that binds a fixed port does the same; check before
#: turning a listener on.
#:
#: `webrtcEncryption: no` is what makes the endpoint `whep+http://` (depackr's
#: plaintext scheme) rather than `whep://`, and `webrtcLocalUDPAddress` exists so
#: the *media* port is ephemeral too — left unset it also defaults fixed.
_CONFIG = """\
logLevel: error
api: yes
apiAddress: 127.0.0.1:{api_port}
rtsp: yes
rtspTransports: [tcp]
rtspAddress: 127.0.0.1:{rtsp_port}
rtmp: no
hls: no
webrtc: yes
webrtcAddress: 127.0.0.1:{whep_port}
webrtcEncryption: no
webrtcLocalUDPAddress: 127.0.0.1:{whep_udp_port}
srt: no
moq: no
paths:
  all_others:
"""


@pytest.fixture
def mediamtx(tmp_path):
    """Spawn MediaMTX on ephemeral loopback ports; guarantee it's gone after."""
    require_binaries()
    server = MediaMtx(rtsp_port=free_port(), api_port=free_port(),
                      whep_port=free_port())
    config = tmp_path / "mediamtx.yml"
    config.write_text(_CONFIG.format(api_port=server.api_port,
                                     rtsp_port=server.rtsp_port,
                                     whep_port=server.whep_port,
                                     whep_udp_port=free_port()))

    proc = _spawn([MEDIAMTX, str(config)], tmp_path)
    try:
        _await(server.api_up, proc, "MediaMTX API")
        yield server
    finally:
        _stop(proc)


@pytest.fixture
def publish(mediamtx, tmp_path):
    """Publish a synthetic stream and return its RTSP URL once it's live."""
    started: list[subprocess.Popen] = []
    log_dir = tmp_path

    def _publish(codec: str = "h264", path: str = "cam",
                 audio: str | None = None, sync: bool = False,
                 video_source: str | None = None) -> str:
        url = mediamtx.rtsp_url(path)
        video_in = (video_source
                    or (SYNC_VIDEO.format(w=FRAME_WIDTH, h=FRAME_HEIGHT) if sync
                        else f"testsrc2=size={FRAME_WIDTH}x{FRAME_HEIGHT}:rate=15"))
        argv = [FFMPEG, "-loglevel", "error", "-re", "-f", "lavfi", "-i", video_in]
        if audio:
            rate = 48000 if audio == "opus" else (44100 if audio == "aac" else 8000)
            argv += ["-f", "lavfi",
                     "-i", SYNC_AUDIO if sync else AUDIO_SOURCE.format(rate=rate)]
        argv += ENCODERS[codec]
        if audio:
            argv += AUDIO_ENCODERS[audio]
        argv += ["-f", "rtsp", "-rtsp_transport", "tcp", url]

        proc = _spawn(argv, log_dir)
        started.append(proc)
        _await(lambda: mediamtx.path_ready(path), proc,
               f"ffmpeg {codec}{'+' + audio if audio else ''} publisher")
        return url

    try:
        yield _publish
    finally:
        for proc in started:
            _stop(proc)


@pytest.fixture
def rtp_publisher(tmp_path):
    """Push plain RTP/UDP at a local port and return ``(url, sdp_path)``.

    No media server in the loop — ffmpeg speaks RTP directly, so this exercises
    the RTP-direct transport against a real encoder without MediaMTX in the
    middle. The destination port is *not* bound by ffmpeg (it only sends), so it
    stays free for depackr to bind as the receiver.

    Readiness is the ``-sdp_file`` appearing: ffmpeg writes it once the output
    is configured, which is a genuine signal rather than a guess. The stream is
    continuous, so depackr binding a moment later still catches it mid-flow —
    unlike a fixed batch of datagrams, nothing is lost by arriving late.
    """
    started: list[subprocess.Popen] = []

    def _publish(codec: str = "h264") -> tuple[str, pathlib.Path]:
        port = free_port()
        sdp_path = tmp_path / f"{codec}.sdp"
        proc = _spawn(
            [FFMPEG, "-loglevel", "error", "-re",
             "-f", "lavfi",
             "-i", f"testsrc2=size={FRAME_WIDTH}x{FRAME_HEIGHT}:rate=15",
             *ENCODERS[codec],
             "-f", "rtp", "-sdp_file", str(sdp_path),
             f"rtp://127.0.0.1:{port}"],
            tmp_path)
        started.append(proc)
        _await(lambda: sdp_path.exists() and sdp_path.stat().st_size > 0,
               proc, f"ffmpeg {codec} RTP publisher")
        return f"rtp://127.0.0.1:{port}", sdp_path

    require_binaries()
    try:
        yield _publish
    finally:
        for proc in started:
            _stop(proc)
