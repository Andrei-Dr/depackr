# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Frame capture: RTP → depacketize → PyAV decode → JPEG snapshot.

Shared across transports (anything producing RTP can capture). PyAV and Pillow
are imported LAZILY inside capture_frame — the ``[capture]`` extra — so
``import depackr`` never requires them and the validation core stays pure-stdlib.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Any

from ..depacketize.codecs import codec_supported, sprop_max_don_diff
from ..depacketize.stats import DepackStats
from ._collect_units import collect_access_units, has_usable_keyframe
from ._deps import require_capture

# Canonical NAL ordering for parameter-set extradata. libavcodec rejects
# parameter sets that reference unseen predecessors — PPS references an
# SPS that must already be parsed, SPS references VPS (HEVC), prefix SEI
# may reference earlier parameter sets. Vendors don't always emit sprop
# parameters in this order in SDP fmtp, so we sort by NAL type before
# assembly. See Shaka Packager Issue #297 for the HEVC hvcC ordering bug
# that motivated this discipline upstream.
_H264_ORDER = {7: 0, 8: 1, 6: 2}   # SPS → PPS → prefix-SEI
_HEVC_ORDER = {32: 0, 33: 1, 34: 2, 39: 3}  # VPS → SPS → PPS → prefix-SEI


@dataclass
class CaptureResult:
    """Result of capture_frame() — a single JPEG snapshot from an RTP PLAY."""
    success: bool
    data: str | None = None     # base64-encoded JPEG
    codec: str | None = None    # PyAV format: "h264", "hevc", "mpeg4", "mjpeg"
    width: int = 0
    height: int = 0
    rtp_bytes: int = 0             # raw bytes collected from socket
    es_bytes: int = 0              # depacketized elementary stream size
    error: str | None = None    # "no_rtp_data" | "depacketize_too_small" | "decode_failed" | ...
    error_diag: dict[str, Any] | None = None  # RTP wire diagnostics on depack failure
    # Depacketizer counters for the RTP actually read — loss, reordering,
    # abandoned fragments. Set whenever depacketization ran, on success as well
    # as failure: a frame that decoded fine off a lossy link is still worth
    # knowing about. Transports project it onto public names via
    # RtpDetail.from_stats. Typed loosely to keep this module import-light.
    stats: Any = None              # DepackStats | None

    def to_dict(self) -> dict:
        """Neutral serializable summary (no base64 data blob).

        Includes wire diagnostics on failure so a caller can feed error_diag to
        downstream diagnostics.
        """
        d: dict = {
            "success": self.success,
            "codec": self.codec,
            "rtp_bytes": self.rtp_bytes,
            "es_bytes": self.es_bytes,
        }
        if self.success:
            d["width"] = self.width
            d["height"] = self.height
            d["jpeg_bytes"] = len(self.data) * 3 // 4 if self.data else 0
        if self.error:
            d["error"] = self.error
        if self.error_diag:
            d["error_diag"] = self.error_diag
        if self.stats is not None:
            depack = self.stats.to_dict()
            if depack:
                d["depack"] = depack
        return d


def _h264_nal_type(nal: bytes) -> int:
    return nal[0] & 0x1F if nal else -1


def _hevc_nal_type(nal: bytes) -> int:
    return (nal[0] >> 1) & 0x3F if nal else -1


def _b64_padded_decode(s: str) -> bytes | None:
    """Decode base64 string tolerating stripped '=' padding (vendor quirk)."""
    s = s.strip()
    if not s:
        return None
    try:
        return base64.b64decode(s + '=' * (-len(s) % 4))
    except Exception:
        return None


def build_extradata_from_sprop(sdp: dict[str, Any] | None,
                                codec_format: str) -> bytes | None:
    """Assemble Annex-B extradata from SDP sprop-* fmtp parameters.

    H.264: parses comma-separated `sprop-parameter-sets`, sorts NALs by
    type so SPS (7) precedes PPS (8) precedes prefix-SEI (6).

    HEVC: parses separate `sprop-vps`, `sprop-sps`, `sprop-pps`,
    `sprop-sei` fmtp parameters (RFC 7798 §7.1) and orders them
    VPS (32) → SPS (33) → PPS (34) → prefix-SEI (39).

    Returns None when no sprop parameters are present or when all values
    fail base64 decoding. Unknown NAL types are appended after the known
    types (preserves their relative SDP order).
    """
    if not sdp:
        return None
    video = sdp.get("video") or {}
    fmtp = video.get("format_params") or {}
    if not fmtp:
        return None

    nals: list[bytes] = []

    if codec_format == "h264":
        sprop = fmtp.get("sprop-parameter-sets")
        if sprop:
            for part in sprop.split(","):
                nal = _b64_padded_decode(part)
                if nal:
                    nals.append(nal)
        order_map = _H264_ORDER
        type_fn = _h264_nal_type
    elif codec_format == "hevc":
        # RFC 7798 §7.1 canonical form: separate sprop-vps/sps/pps/sei params.
        for key in ("sprop-vps", "sprop-sps", "sprop-pps", "sprop-sei"):
            v = fmtp.get(key)
            if not v:
                continue
            # Spec allows comma-separated within each parameter for
            # multiple instances (rare — Hikvision etc emit one each).
            for part in v.split(","):
                nal = _b64_padded_decode(part)
                if nal:
                    nals.append(nal)
        # Non-canonical variant: some HEVC encoders reuse the H.264-style
        # combined `sprop-parameter-sets` key, packing VPS+SPS+PPS into one
        # comma list. Fall back to it when the RFC 7798 separate keys are
        # absent, so such a stream still yields out-of-band extradata — without
        # it the muxer gets no hvcC and rejects every packet (EINVAL) unless
        # parameter sets also happen to arrive in-band.
        if not nals:
            combined = fmtp.get("sprop-parameter-sets")
            if combined:
                for part in combined.split(","):
                    nal = _b64_padded_decode(part)
                    if nal:
                        nals.append(nal)
        order_map = _HEVC_ORDER
        type_fn = _hevc_nal_type
    elif codec_format == "mpeg4":
        # RFC 6416 §7.1: MP4V-ES advertises its decoder configuration as a
        # hex-encoded `config` parameter holding the VOS/VOL headers verbatim.
        # It is the only out-of-band route MPEG-4 has, and it matters more than
        # the NAL codecs' sprop: a receiver joining mid-stream may never see
        # those headers on the wire, since they are sent once at the start and
        # nothing in the format requires repeating them. Without it there is no
        # way to decode or mux the stream at all.
        config = fmtp.get("config")
        if not config:
            return None
        try:
            return bytes.fromhex(config.strip())
        except ValueError:
            return None
    else:
        return None

    if not nals:
        return None

    # Stable sort by canonical order; unknown types get a high rank so
    # they trail (preserves their SDP-encounter order via stable sort).
    nals.sort(key=lambda n: order_map.get(type_fn(n), 99))

    prefix = bytearray()
    for nal in nals:
        prefix.extend(b'\x00\x00\x00\x01')
        prefix.extend(nal)
    return bytes(prefix) if prefix else None


def capture_frame(collector, codec_format: str, read_timeout: float = 4.0,
                  sdp: dict[str, Any] | None = None) -> CaptureResult:
    """Pump a packet collector, depacketize, decode → JPEG snapshot.

    Pure Python RTP depacketization + PyAV decode. No subprocess.
    Adaptive retry: if the first collection window has no keyframe, keeps
    reading from the same socket (RTP still flowing) with increasing
    windows up to 3 attempts total.

    Requires the ``[capture]`` extra (PyAV + Pillow), imported lazily here.

    This function is transport-agnostic and socket-agnostic: it never sees a
    descriptor. The collector owns the read mechanism, the framing and the wire
    diagnostics — the three things that genuinely differ between an RTSP TCP
    stream and a UDP datagram feed. Everything decided here is driven by
    depacketizer statistics, which come out identical either way.

    Args:
        collector: A packet collector (see ``transports/_collect.py``) already
            bound to a live source. Pumped in place across retry attempts, and
            drained within each attempt so no generator outlives the read.
        codec_format: PyAV format name ("h264", "hevc", "mpeg4", "mjpeg").
        read_timeout: Max seconds per collection attempt.
        sdp: Parsed SDP dict for sprop-parameter-sets extraction.

    Returns:
        CaptureResult with base64 JPEG on success, error string on failure.

    Raises:
        RuntimeError: The ``[capture]`` extra is missing or PyAV is below the
            supported floor. Checked here, at the door, because the alternative
            is discovering it inside the decoder with a misleading message.
    """
    require_capture(pillow=True)

    if not codec_supported(codec_format, kind="video"):
        return CaptureResult(success=False, codec=codec_format,
                             error="unsupported_codec", stats=DepackStats())

    # snap is satisfied by one keyframe it can actually decode. Everything else
    # about getting there — expanding windows, the mid-IDR bonus, the strict
    # window, the low-bandwidth bail — is shared with clip and lives in
    # collect_access_units.
    got = collect_access_units(
        collector, codec_format,
        is_satisfied=has_usable_keyframe,
        read_timeout=read_timeout,
        sprop_max_don_diff=sprop_max_don_diff(sdp))

    units, stats, rtp_bytes = got.units, got.stats, got.rtp_bytes
    es_bytes_raw = b"".join(u.data for u in units)

    if not got.satisfied:
        if got.reason == "no_rtp_data":
            return CaptureResult(success=False, codec=codec_format,
                                 rtp_bytes=rtp_bytes, error="no_rtp_data",
                                 stats=stats)
        error = ("no_keyframe_in_window" if got.reason == "not_satisfied"
                 else got.reason)
        diag = collector.diagnose()
        if got.reason == "low_bandwidth":
            diag["total_bytes_4s"] = rtp_bytes
            diag["packets_nalus"] = stats.to_dict().get("nalus", 0)
        return CaptureResult(success=False, codec=codec_format,
                             rtp_bytes=rtp_bytes, es_bytes=len(es_bytes_raw),
                             error=error, error_diag=diag, stats=stats)


    # MJPEG: depacketizer produces a complete JPEG file — no codec decode needed
    if codec_format == "mjpeg":
        if es_bytes_raw[:2] == b'\xff\xd8' and len(es_bytes_raw) > 500:
            w = h = 0
            try:
                import io

                from PIL import Image as PILImage
                img = PILImage.open(io.BytesIO(es_bytes_raw))
                w, h = img.size
            except Exception:
                pass
            data_b64 = base64.b64encode(es_bytes_raw).decode('ascii')
            return CaptureResult(
                success=True, data=data_b64, codec="mjpeg",
                width=w, height=h,
                rtp_bytes=rtp_bytes, es_bytes=len(es_bytes_raw), stats=stats,
            )
        return CaptureResult(success=False, codec="mjpeg",
                             rtp_bytes=rtp_bytes, es_bytes=len(es_bytes_raw),
                             error="mjpeg_invalid_jpeg", stats=stats)

    # Build extradata from SDP sprop-* parameters for out-of-band codec
    # initialization. More reliable than prepending to the bitstream —
    # libavcodec uses extradata to seed the decoder BEFORE the first slice,
    # avoiding "non-existing PPS" / "VPS 0 not found" on streams that send
    # parameter sets late or only in SDP.
    extradata = build_extradata_from_sprop(sdp, codec_format)
    if extradata:
        # Also prepend to ES for streams starting mid-GOP where the
        # decoder needs SPS/PPS inline before the first IDR.
        es_bytes_raw = extradata + es_bytes_raw

    # Decode via PyAV CodecContext.parse() — bypasses container probing
    # (av.open's probe has limited probesize and fails on marginal streams).
    # CodecContext.parse() feeds raw Annex B directly to the codec parser.
    try:
        import io

        import av
        from PIL import Image as PILImage

        from ..depacketize.codecs import decoder_name

        # Decoder name, not codec name: they differ for AV1 (see
        # DECODER_NAMES). Using the codec name there yields a context
        # that accepts packets and raises on the first send.
        codec = av.CodecContext.create(decoder_name(codec_format), "r")
        if extradata:
            codec.extradata = extradata
        # Permissive error handling — tolerate mid-stream PPS changes
        # (adaptive bitrate) and other vendor quirks.
        #
        # NOTE: adding libav decoder hardening flags (flags2=+showall+chunks +
        # error_concealment=guess_mvs+deblock) regressed decode on healthy cams
        # in testing (showall emits pre-IDR partial frames that the
        # first-frame grab then can't convert). DO NOT re-apply without per-flag
        # isolation A/B and a synthetic damaged-bitstream fixture proving frame
        # extraction succeeds first.
        codec.options = {"err_detect": "ignore_err"}

        frame = None
        # Feed ES in chunks through parser → decoder
        chunk_size = 65536
        for offset in range(0, len(es_bytes_raw), chunk_size):
            chunk = es_bytes_raw[offset:offset + chunk_size]
            for packet in codec.parse(chunk):
                try:
                    for f in codec.decode(packet):
                        frame = f
                        break
                except av.error.InvalidDataError:
                    continue  # skip corrupt access units, try next
            if frame:
                break

        # Flush parser + decoder if no frame yet
        if not frame:
            for packet in codec.parse(b""):
                try:
                    for f in codec.decode(packet):
                        frame = f
                        break
                except av.error.InvalidDataError:
                    continue
        if not frame:
            try:
                for f in codec.decode(None):
                    frame = f
                    break
            except av.error.InvalidDataError:
                pass

        if not frame:
            return CaptureResult(success=False, codec=codec_format,
                                 rtp_bytes=rtp_bytes, es_bytes=len(es_bytes_raw),
                                 error="no_decodable_frame", stats=stats)

        img = frame.to_image()
        jpeg_buf = io.BytesIO()
        img.save(jpeg_buf, 'JPEG', quality=80)
        jpeg_bytes = jpeg_buf.getvalue()

        data_b64 = base64.b64encode(jpeg_bytes).decode('ascii')
        return CaptureResult(
            success=True, data=data_b64, codec=codec_format,
            width=img.width, height=img.height,
            rtp_bytes=rtp_bytes, es_bytes=len(es_bytes_raw), stats=stats,
        )
    except Exception as e:
        return CaptureResult(success=False, codec=codec_format,
                             rtp_bytes=rtp_bytes, es_bytes=len(es_bytes_raw),
                             error=f"decode_failed: {e}", stats=stats)


def _monotonic() -> float:
    import time
    return time.monotonic()
