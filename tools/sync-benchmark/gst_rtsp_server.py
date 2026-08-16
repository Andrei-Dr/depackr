#!/usr/bin/env python3
"""Known-edge A/V RTSP source for the sync-accuracy benchmark (GStreamer).

Serves H.264 video + G.711 (µ-law) audio over RTSP, both from live sources on
one shared pipeline clock, with a correlated 1 Hz marker on each track:

  - video: ``pattern=ball flip=true`` inverts the whole frame's colors on a
    periodic boundary -> a large, unambiguous luma-mean step.
  - audio: ``wave=ticks tick-interval=1e9`` -> a sharp click on the same period.

Because both markers ride one clock, the difference between the video luma
step and the audio tick in a captured file is a measurable A/V edge. The
benchmark does not trust that difference as an absolute (the two testsrc
generators do not share marker *phase* — see tools/sync-benchmark/README.md);
it measures depackr's edge *minus* ffmpeg's on the identical stream, so the
source-intrinsic marker skew cancels and what remains is depackr's added error.

G.711 µ-law is used because it is the common camera-audio case and it exercises
depackr's transcode-to-AAC path rather than a straight copy.

gst-rtsp-server (its own RTSP server) is used rather than republishing through a
media server because it emits RTCP sender reports frequently and
deterministically. depackr's exact A/V alignment is the RTCP-SR path; a server
that delivers SRs sparsely (or only after a long interval) drops short clips
onto the arrival-order fallback, where the number is not the sub-frame figure.

Serves at ``rtsp://0.0.0.0:<port>/edge`` (default port 8554).

Requires GStreamer with gst-rtsp-server + the base/good/bad plugin sets and the
GObject-introspection Python binding. On Debian/Ubuntu:

    apt-get install gstreamer1.0-tools gstreamer1.0-plugins-base \\
        gstreamer1.0-plugins-good gstreamer1.0-plugins-bad \\
        gstreamer1.0-rtsp python3-gi gir1.2-gst-rtsp-server-1.0
"""
import sys

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstRtspServer", "1.0")
from gi.repository import GstRtspServer, GLib  # noqa: E402

PORT = sys.argv[1] if len(sys.argv) > 1 else "8554"

# The `queue` elements are load-bearing, not cosmetic: gst-rtsp-server hands
# each branch to its own streaming thread, and without a queue decoupling the
# source from the payloader the factory can segfault on client connect. With
# them the server survives repeated captures.
LAUNCH = (
    "( videotestsrc is-live=true pattern=ball flip=true "
    "  ! video/x-raw,width=320,height=240,framerate=25/1 "
    "  ! queue ! openh264enc "
    "  ! queue ! rtph264pay name=pay0 pt=96 config-interval=1 "
    "  audiotestsrc is-live=true wave=ticks tick-interval=1000000000 "
    "  ! audio/x-raw,rate=8000,channels=1 "
    "  ! queue ! mulawenc "
    "  ! queue ! rtppcmupay name=pay1 pt=97 )"
)


def main():
    server = GstRtspServer.RTSPServer()
    server.set_service(PORT)
    factory = GstRtspServer.RTSPMediaFactory()
    factory.set_launch(LAUNCH)
    factory.set_shared(True)
    server.get_mount_points().add_factory("/edge", factory)
    server.attach(None)
    print(f"gst-rtsp-server up on rtsp://0.0.0.0:{PORT}/edge", flush=True)
    GLib.MainLoop().run()


if __name__ == "__main__":
    main()
