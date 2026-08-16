# Adding a transport

`depackr` is layered by **concern**, not by transport. Only `transports/` is
transport-specific; everything below it is shared. This is the contract that
keeps adding a second transport (RTP-direct, WHEP/WebRTC, ONVIF, RTMP) a clean
*addition* rather than a *refactor*.

## The layering rule

The dependency arrow points strictly **downward**:

```
transports/rtsp.py   ──┐
transports/rtp.py    ──┼──> depacketize/   (pure stdlib RTP core)
transports/whep.py   ──┘         │
                                 └──> codec/         (decode/capture, [capture] extra)
net/ (url, auth, sdp) are shared leaves consumed by transports.
cli/ sits on top of everything.
```

**Hard invariant:** nothing under `depacketize/`, `codec/`, or `net/` may import
`depackr.transports`. This is enforced by `tests/test_layering.py` (AST-based).
If you find yourself wanting a shared module to reach into a transport, the
abstraction is wrong — push the transport-specific bit up into the transport
module instead.

**Second hard invariant:** `import depackr` stays pure-stdlib. PyAV/Pillow live
behind `[capture]`, aiortc behind `[webrtc]`, both imported lazily at
call sites. `tests/test_layering.py` proves it in a clean subprocess.

## What a new transport reuses vs. writes

A new transport module writes only the **session / handshake** that's genuinely
new to that transport, plus a *packet source*. It reuses everything else:

| Concern | Reused from | New per transport? |
|---|---|---|
| RTP depacketize (H.264/265/MPEG-4/MJPEG) | `depacketize/` | no |
| Packet ordering / loss accounting | `depacketize/source.py` | no |
| Wire diagnostics | `depacketize/` | no |
| Codec decode → JPEG (`capture_frame`) | `codec/` | no |
| SDP parse / negotiation | `net/sdp.py` | no |
| Auth (basic/digest) | `net/auth.py` | maybe |
| Result core (`StreamValidation`) | `transports/_result.py` | no — shared |
| Per-transport result detail (`RtspDetail`, …) | — | **yes** (small dataclass) |
| Session / handshake + byte→packet adaptation | — | **yes** (the only real new code) |

---

# Design delta — the packet model (Phase 0)

> Status: **merged, and everything since is built on it.** Phases 1-5 —
> RTP-direct, clip, WHEP, audio, and the VP8/VP9/AV1 codec expansion — all sit
> on these interfaces unchanged, which is the strongest evidence the contract
> was named right. Kept in its original form as the design record.

## Why the current seam is wrong

The core advertises itself as transport-agnostic but isn't. Every depacketizer
calls `iter_rtp_payloads(raw)` internally, which scans a contiguous byte blob
for `0x24` **RTSP interleaved framing**. The public contract is
`depacketize(raw: bytes, codec)`. So the "shared core" signature is literally
RTSP-over-TCP.

UDP and SRTP hand you **discrete packets**, not a framed byte stream. And
`iter_rtp_payloads` yields only `(payload, marker)` — it discards three fields
the roadmap needs:

- **timestamp** → `clip` cannot build PTS without it.
- **sequence** → irrelevant over TCP, load-bearing over UDP. There is no
  reorder or loss handling anywhere in the tree today.
- **ssrc** → one UDP port can carry several sources.

Redrawing the seam here is not "editing shared code to fit a transport." The
seam is in the wrong place; this moves it.

## 1. `RtpPacket` — the unit of exchange

```python
# depacketize/packet.py
@dataclass(frozen=True, slots=True)
class RtpPacket:
    seq: int            # 16-bit sequence number
    timestamp: int      # 32-bit RTP timestamp (media clock; rate from SDP)
    ssrc: int
    payload_type: int
    marker: bool
    payload: bytes      # CSRC list, extension header and padding already stripped
    lost_before: int = 0  # packets missing immediately before this one (see §3)
```

Frozen + slots: immutable, cheap, no accidental mutation between layers.
`payload` is post-strip so depacketizers stay dumb about the wire — all the
X-bit / CSRC / P-bit handling that lives in `iter_rtp_payloads` today moves into
the header parser, one implementation, shared by every source.

## 2. Sources — ordering is not opt-in

The only way to obtain `RtpPacket`s is through a **source**. A source is
responsible for ordering, de-duplication and loss accounting *before* any
depacketizer sees a packet. A depacketizer cannot tell a reordering datagram
source from a trivially in-order TCP one — that's the point.

```python
# depacketize/source.py
def interleaved_source(raw: bytes, channel: int = 0) -> Iterator[RtpPacket]:
    """RTSP interleaved TCP ($-framed). In-order and lossless by construction."""

def datagram_source(datagrams: Iterable[bytes], *,
                    reorder_window: int = 32,
                    ssrc: int | None = None) -> Iterator[RtpPacket]:
    """UDP / decrypted-SRTP. Buffers up to reorder_window, emits in seq order,
    drops duplicates, locks to the first SSRC seen unless one is pinned."""
```

Both funnel through **one** private `_ordered(pkts, window)` implementation.
`interleaved_source` runs it with `window=0` — a pass-through, but the *same*
code path, so sequence tracking and gap accounting are exercised identically on
both transports and there is exactly one place the logic can be wrong.

No public API accepts a hand-rolled `Iterable[RtpPacket]` into a depacketizer.
Getting packets means going through a source.

## 3. The loss contract — why ordering alone is not enough

A reorder window fixes *out-of-order*. It does **not** fix *loss*. A genuinely
dropped middle FU-A fragment leaves a hole, and today's reassembler would splice
across it and emit a corrupt NAL that decodes to garbage or a green smear —
silently, with no counter moving.

So loss is signaled on the packet (`lost_before`), and honoring it is made
structural rather than advisory:

```python
# depacketize/reassembly.py
class FragmentReassembler:
    """Shared cross-packet NAL reassembly. The single place that honors
    RtpPacket.lost_before — append() abandons the buffer on a gap, and
    finish() then returns None instead of a spliced NAL."""
    def start(self, header: bytes) -> None: ...
    def append(self, data: bytes, lost_before: int) -> None: ...
    def finish(self) -> bytes | None: ...
    @property
    def in_progress(self) -> bool: ...
```

H.264 FU-A and H.265 FU both use it — which also deletes ~60 lines of
near-identical start/end/cap/orphan logic currently copy-pasted between
`_depacketize_h264` and `_depacketize_h265`. MJPEG's offset-based reassembly
gets the same treatment (a missing fragment offset is a corrupt JFIF).

**Enforced by test, not by convention:** a table-driven test parametrized over
every codec in `PYAV_CODEC_NAMES` feeds a packet stream with a hole punched
mid-fragment and asserts, for each codec, *both ends of the same invariant*:

1. the fragment is **dropped and counted** (`fragments_dropped_on_loss`
   increments; the spliced NAL never appears in the output), and
2. every `AccessUnit` the dropped fragment touched has **`complete is False`**.

Drop-and-count and the `complete` flag are one invariant seen from two ends —
pinning only the first lets a codec silently mark damaged output as clean. A new
fragmenting codec that hand-rolls reassembly fails this test on arrival.

New `DepackStats` counters: `packets_lost`, `packets_reordered`,
`packets_duplicated`, `fragments_dropped_on_loss`.

## 4. `AccessUnit` — frames, not one flat blob

Depacketizers currently return a single concatenated `bytes`. `clip` needs
per-frame boundaries and timestamps, and it's the same change that fixes MJPEG
(which today hard-`break`s on the first marker bit and so can *structurally*
only ever emit one frame).

```python
@dataclass(frozen=True, slots=True)
class AccessUnit:
    timestamp: int    # RTP ts of the AU
    data: bytes       # Annex-B ES, or a complete JFIF for mjpeg
    keyframe: bool
    complete: bool    # False if loss touched any packet in this AU
```

### AU boundary detection is **per-codec**, not one universal rule

There is no single correct boundary rule, so the strategy is a hook on the
depacketizer rather than a shared assumption:

| Codec | Strategy | Rationale |
|---|---|---|
| H.264 / H.265 | marker bit, **or** RTP ts change | RFC 6184 §5.1 / 7798 §4.1 — marker = last packet of an AU; ts is constant within an AU |
| MJPEG | marker bit, **or** RTP ts change | RFC 2435 — one JFIF per ts, marker terminates the frame |
| **MPEG-4 Part 2** | **VOP start-code scan** (`00 00 01 B6`) | RFC 3016 delimits by start code, *not* by marker or ts |

The marker/ts fallback pair is required for the first two, not belt-and-braces:
`probe` already reports cameras that never set the marker (`marker bit set:
0/N`), and those are real.

**MPEG-4 must not go through the marker/ts splitter.** RFC 3016 VOP boundaries
are start-code delimited; MPEG-4 cameras are inconsistent about the marker bit,
and a single VOP can legally span several packets sharing one timestamp — so
both fallbacks can under-split (two VOPs fused) *or* over-split (one VOP torn in
half). It gets a scanner that finds `00 00 01 B6` in the concatenated payload
stream, exactly the way H.264/H.265 already scan for NAL start codes.

Doing it properly now rather than deferring, because the scan is ~15 lines and
it also buys real keyframe detection for free: `vop_coding_type` is the top 2
bits of the byte following the VOP start code (`00` = I-VOP). That replaces
`_scan_for_keyframe`'s unconditional `return True` for MPEG-4, which today
reports every P-VOP as a keyframe and hands `capture_frame` an undecodable
inter-frame.

`complete` lets `clip` drop damaged AUs rather than muxing garbage, and lets
`capture_frame` prefer a clean keyframe. `keyframe` subsumes
`codec/capture.py::_scan_for_keyframe`, which goes away.

## 5. The new core, and `depacketize()` demoted

```python
def iter_access_units(source: Iterator[RtpPacket], codec: str, *,
                      sprop_max_don_diff: int = 0,
                      stats: DepackStats | None = None) -> Iterator[AccessUnit]
```

This is the canonical path. Stats are caller-owned (pass a `DepackStats` and
keep the reference) because a generator's counters aren't final until it's
drained — no contextvar games on the new API.

`depacketize()` survives as a **thin, demoted shim** so the pre-existing suite
and any external caller keep working, but it stops being the center of gravity:

```python
def depacketize(raw, codec, sprop_max_don_diff=0) -> bytes | None:
    stats = DepackStats()
    aus = iter_access_units(interleaved_source(raw), codec,
                            sprop_max_don_diff=sprop_max_don_diff, stats=stats)
    data = b"".join(au.data for au in aus)
    _set_last_stats(stats)
    return data if <codec supported> else None
```

Public, unchanged signature, not the recommended path. New code calls
`iter_access_units`.

## 5a. Generator lifetime vs. socket lifetime

`iter_access_units` is a generator, which puts a hazard at the transport seam:
**nothing is depacketized until it is consumed, and the counters are not final
until it is exhausted.** A transport that closes its socket and then reads
`stats` gets an empty picture, and one that returns the generator to a caller
hands out an object whose underlying socket may already be shut.

The rule: **the layer that owns the socket owns draining the generator.** It
must not escape the `with` block that owns the connection.

Today `capture_frame` satisfies this by construction — it reads the socket into
a buffer first and depacketizes the buffer, so the generator never outlives the
read. `validate_rtsp_stream` then reads `cap.stats` after `capture_frame` has
returned, which is after the generator is exhausted. Nothing is currently at
risk.

It becomes live at Phase 1. A long-running RTP-direct source is the natural
place to want a streaming generator rather than a buffer, and `clip` genuinely
wants one — collecting a multi-second window into memory before emitting the
first access unit is exactly the wrong shape. When that lands:

- A transport exposing access units to a caller returns a context manager that
  owns both the socket and the generator, closing them together. Not a bare
  generator.
- Anything reading `DepackStats` does so *after* draining, or documents that it
  is reading a partial view. The caller-owned-stats design already makes this
  the caller's explicit choice rather than a hidden one.
- `GeneratorExit` on early close must not be swallowed into a partial access
  unit being emitted as if complete — an abandoned final unit is incomplete by
  definition.

## 6. Diagnostics

`diagnose_rtp(raw)` stays exactly as-is — its output keys are load-bearing
(`ch{N}` / `pt{N}`, `first_byte_modes`, `ext_word_modes`, `channels`) and it is
deliberately a *byte-level wire dumper* that reports malformed shapes a parsed
model would reject. That value is lost if it's rebuilt on `RtpPacket`.

RTP-direct gets a sibling, `diagnose_datagrams(datagrams)`, emitting the **same
key shape** so `cli/probe.py`'s formatter is shared rather than forked.

## 7. `StreamValidation` split

Flat RTSP fields move into a per-transport detail slot. Done now, while one
transport depends on the shape instead of three.

```python
@dataclass
class StreamValidation:
    url: str
    ok: bool
    transport: str = ""                 # "rtsp" | "rtp" | "whep"
    host: str = ""
    port: int = 0                       # was 554 — an RTSP default in a neutral type
    server: str | None = None           # peer identification (all transports have one)
    sdp: dict[str, Any] = field(default_factory=dict)
    sdp_bytes: int = 0
    elapsed_ms: int = 0
    error: str | None = None
    capture: CaptureResult | None = None
    rtsp: RtspDetail | None = None
    rtp: RtpDetail | None = None
    whep: WhepDetail | None = None

@dataclass
class RtspDetail:
    describe_code: int | None = None
    describe_auth: str | None = None    # "none" | "basic" | "digest" | None
    setup_code: int | None = None
    setup_auth: str | None = None
    session_id: str | None = None

@dataclass
class RtpDetail:
    packets_missing: int = 0
    packets_recovered: int = 0
    packets_dropped_late: int = 0
    packets_duplicated: int = 0
    packets_from_other_sources: int = 0
    source_restarts: int = 0
    fragments_dropped: int = 0
    access_units: int = 0

@dataclass
class WhepDetail:                       # landed with WHEP in Phase 3
    post_code: int | None = None
    resource_url: str | None = None     # for the DELETE teardown
    ice_state: str | None = None
    dtls_state: str | None = None
```

`RtpDetail` is **not** a transport slot — it is the RTP *layer*, orthogonal to
transport. RTSP-over-TCP carries RTP and fills it in today; RTP-direct and WHEP
will fill in the same field. Built via `RtpDetail.from_stats(DepackStats)`.

### The counter names are load-bearing

The internal counters are diagnostic shorthand and must not leak. `packets_lost`
internally means "holes observed", which is *not* what a reader assumes, and
`lost=1, late=1` on the public surface would read as either two problems or as
"the packet came back, so nothing was really lost". Both are wrong: it is one
packet's worth of data, counted once as the hole it left and once as the doomed
arrival that couldn't fill it.

So the projection renames at the boundary — `packets_missing` /
`packets_dropped_late` / `packets_recovered` — and the class docstring states
outright that **the counters are not additive**. `RtpDetail.clean` gives callers
a single honest predicate without needing to know which counters mean damage
(duplicates and a foreign SSRC don't).

`sdp` stays on the core — all three transports negotiate with SDP.

**This is a clean break, no compat shims.** `result.describe_code` becomes
`result.rtsp.describe_code`. Justified: unreleased, private repo, and per repo
policy we don't carry back-compat aliases. (`depacketize()` is kept for a
different reason — it costs nothing and the test suite leans on it.)

## 8. Scheme dispatch: `rtp://` and `whep://`

`webrtc://` does not exist in the wild. What MediaMTX / Cloudflare Stream /
Broadcast Box actually speak is **WHEP** — POST an SDP offer over HTTP, get an
answer, DELETE to tear down.

```python
_VALIDATE_DISPATCH = {
    "rtsp":      validate_rtsp_stream,
    "rtp":       validate_rtp_stream,
    "whep":      validate_whep_stream,   # → https:// endpoint
    "whep+http": validate_whep_stream,   # → http://  (local/dev, e.g. MediaMTX :8889)
}
```

An alias keeps the dispatch table clean and avoids hijacking bare `https://`,
which would be hostile. `whep+http` is not cosmetic — the integration harness
runs MediaMTX on plaintext loopback and needs it.

`rtp://` follows ffmpeg's receiver convention: the URL is the **local bind**,
not a peer. `rtp://0.0.0.0:5004`, joining the group if the address is
multicast. Codec comes from a caller-supplied SDP (`sdp=` kwarg / `--sdp` file),
falling back to `detect_codec_from_rtp()` sniffing on the first packets.

## 9. Timestamps: RTP ts only. RTCP is out of scope.

`pts = unwrap(pkt.timestamp) - first_ts`, timebase `1 / clock_rate`, where
`clock_rate` comes from SDP `a=rtpmap` (default 90000 for video). A muxer needs
a consistent timebase and monotonic PTS, not wallclock.

RTCP SR's job is mapping a stream's random ts base onto NTP so **two streams can
be synchronized**. depackr is video-only end to end. So:

> **The trigger to revisit:** the day `clip` grows an audio track, RTCP SR
> becomes required for A/V sync. Until then it is additive.

> **Fired at Phase 4.** See §23. SR is authoritative but cannot be *required* —
> it arrives every ~5s and a 3-second clip can finish first — so arrival-order
> anchoring is a stated fallback rather than an error.

Also out of scope, with reasons: RR keeping a strict sender alive (RFC 3550
§6.3.5 timeout is 25s+; our windows are seconds), and PLI to demand a keyframe
instead of waiting out a GOP — attractive, but WebRTC-only.

> **Corrected at Phase 3.** This paragraph used to add "and aiortc's
> `RTCRtpReceiver` already does it below our tap point." That is false under
> the design in §11a: the tap sits *above* the receiver, so overriding it means
> nothing sends PLI or NACK. The reasoning is now simply that both are
> WebRTC-only and out of scope for a first WHEP implementation — see §11b,
> which states the trade instead of assuming it away.

## 10. Integration harness

Green unit tests are the floor. **MediaMTX** is the target: one Go binary
serving RTSP, plain RTP/UDP and WHEP. It doesn't capture anything — it
republishes whatever is pushed to it, and the feed is synthetic
(`ffmpeg -f lavfi -i testsrc2`). The whole loop is `ffmpeg testsrc2 → MediaMTX
→ depackr` on loopback, so the harness manufactures its own camera,
reproducibly, with no hardware anywhere in the picture.

- Lives in `tests/integration/`, marked `@pytest.mark.integration`, deselected
  by default (`addopts = "-m 'not integration'"`) so the hermetic suite stays
  the commit gate.
- Skips loudly when `mediamtx` or `ffmpeg` is absent — never a silent empty
  pass that reads as green.
- **Ephemeral ports chosen by the fixture**, never MediaMTX's defaults. All ten
  (8554/8888/8889/8189/8000/8001/9997/9998/1935 + API) happen to be free today,
  but a future dev server on 8889 would turn the suite red for reasons that
  look exactly like a depackr bug.
- **Fixture-owned process lifecycle**: spawn → poll the API port until it
  listens (poll, don't sleep-and-pray) → yield → `terminate()`, `wait(timeout)`,
  `SIGKILL` fallback, guaranteed on failure and interrupt. No `brew services`,
  no daemon. It exists for the seconds a test needs it and is gone when the
  suite exits.
- Loopback (`127.0.0.1`) is correct here and does not violate the RFC 5737
  house rule — that rule keeps real third-party addresses out of examples and
  fixtures, it doesn't ban binding a local test server.

### Two matrices, two different jobs

Because ffmpeg synthesizes the feed, the encoder is a parameter. Same harness,
swap `-c:v`, and every depacketizer meets a real wire:

| `-c:v` | Exercises |
|---|---|
| `libx264` | H.264 — FU-A, STAP-A, `sprop-parameter-sets` |
| `libx265` | HEVC — FU, AP, DONL/DOND when `sprop-max-don-diff` is pushed |
| `mpeg4` | MPEG-4 Part 2 — the VOP start-code AU boundary, where the marker/ts rule specifically does not apply |
| `mjpeg` | Motion JPEG — offset reassembly, and proof the single-frame cap is really gone |

Parametrized over codec the same way the hole-punch test is parametrized over
`PYAV_CODEC_NAMES`, so adding a codec is a table row rather than a new test,
and the real-wire matrix stays honest against the unit matrix.

**The harness cannot replace the hermetic tests.** A clean loopback wire does
not drop or reorder, so it proves the happy path per codec and says *nothing*
about the loss contract that is the entire point of Phase 0. Adversarial cases
stay synthesized in memory in `tests/test_source.py` and the hole-punch test.
Unit = correctness under adversity; integration = end-to-end per codec on a
real wire. Both, never either.

### Scope split

The codec matrix needs a transport pointed at MediaMTX, and only RTSP exists in
Phase 0. So:

- **Phase 0 deliverable:** harness + fixture lifecycle + one H.264 RTSP
  round-trip green.
- **Grows with the transports that consume it:** RTP-direct and the remaining
  three codecs land alongside Phase 1.

"Harness done" at the end of Phase 0 does **not** mean all four codecs are
proven on the wire.

---

# Design delta — WHEP (Phase 3)

Extends §8. Written before implementation, as Phase 0 was. Two items were
deliberately left **open** at the bottom; **both are now closed** — see §16.

## 11. aiortc owns ICE, DTLS and SRTP. Nothing else.

The obvious way to use aiortc is the wrong one. Its public receive API hands
you a `MediaStreamTrack` whose `recv()` yields **decoded frames**. Taking that
surrenders depacketization *and* decode, and the cost is not stylistic:

- `RtpDetail` for WHEP would be empty or invented. Every other transport
  reports loss, reordering and abandoned fragments from our own counters.
- It breaks the invariant that `lost_before` is honored only in
  `FragmentReassembler` (§3) — WHEP would be the one wire where a hole is
  somebody else's business, and the hole-punch conformance test would not
  cover it.
- It makes `clip` impossible. Frames arrive decoded; writing them back out
  means re-encoding, which is the one thing `clip` exists not to do.

So the tap is **decrypted RTP, before aiortc's own depacketizer** — packets in,
our `datagram_source` and `iter_access_units` from there. That much is settled:
decrypted SRTP is packet-shaped, so `datagram_source` is the correct source and
`diagnose_datagrams` the correct dumper, whatever else changes.

> **Top risk, and it is not small.** That tap is not public API. Requirements
> before any WHEP code merges: a narrow pin, a single adapter module that is
> the only thing touching a private name, and a test that fails loudly and
> specifically when the seam moves — not one that silently collects zero
> packets. A WHEP path that quietly reports an empty stream after an aiortc
> upgrade is the exact shape of the PyAV-version bug that `codec/_deps.py`
> exists to prevent.

### 11a. The seam, read out of aiortc 1.15.0

Verified against the actual source, not assumed.

```python
# aiortc/rtcdtlstransport.py — RTCDtlsTransport._recv_next()
data = self._rx_srtp.unprotect(data)
await self._handle_rtp_data(data, arrival_time_ms=arrival_time_ms)
```

**`RTCDtlsTransport._handle_rtp_data(data: bytes, arrival_time_ms: int)` is the
tap.** It is better than the receiver-level seam in three ways:

- It takes **raw decrypted bytes**, straight out of `unprotect()`, *before*
  `RtpPacket.parse`. `depacketize/packet.py` stays the one RTP header parser
  in this library — tapping `RTCRtpReceiver._handle_rtp_packet` one layer down
  would hand that job to aiortc for WHEP only.
- Those bytes are exactly what `datagram_source` already consumes. No
  re-serialization, no second packet model.
- It is the sole RTP path. `_recv_next` splits RTCP to `_handle_rtcp_data` and
  everything else here, so there is one seam to guard rather than several.

**Override it; do not wrap and delegate.** Letting aiortc's own receive path
continue is not free, and the cost is unbounded:

```python
# aiortc/rtcrtpreceiver.py
self._queue: asyncio.Queue = asyncio.Queue()      # RemoteStreamTrack — no maxsize
self.__decoder_queue: queue.Queue = queue.Queue()  # ditto
```

Neither queue is bounded. Delegating means aiortc parses, jitter-buffers,
**decodes** every frame on a worker thread and queues the decoded frames for a
`track.recv()` that a depackr caller never calls. Decoded frames are the
expensive kind; that is a leak, not a drift, and it would blow the 47–67 MB
collector envelope on the first clip.

Reaching the instance is public: `RTCRtpReceiver.transport` is a documented
property returning the `RTCDtlsTransport`. So the adapter touches exactly one
private name, on an instance obtained through public API.

### 11b. What overriding forfeits — three mechanisms, not one

An earlier draft of this section said the cost was RTCP receiver reports. That
was wrong, and wrong in the direction that matters. `_handle_rtp_packet` is
also where aiortc drives:

```python
if self.__nack_generator is not None and self.__nack_generator.add(packet):
    await self._send_rtcp_nack(packet.ssrc, sorted(self.__nack_generator.missing))
...
pli_flag, encoded_frame = self.__jitter_buffer.add(packet)
if pli_flag:
    await self._send_rtcp_pli(packet.ssrc)
```

So an override forfeits **NACK, PLI and RR**, and the first two are not
bookkeeping:

- **NACK loses packet recovery.** A WebRTC sender answers a NACK with an RTX
  retransmission. Our loss contract — mark the hole, abandon the access unit —
  exists because RTSP and RTP-direct have no recovery available. WHEP does.
  Overriding throws away the one wire where a lost packet is *repairable*, and
  every unit we then abandon is one aiortc might have completed.
- **PLI loses the keyframe request.** §9 dismissed PLI on the grounds that
  "aiortc's `RTCRtpReceiver` already does it below our tap point." Under this
  design that sentence is **false** — the tap is above it, and nothing does it.
  The whole expanding-retry-window apparatus in `_collect_units.py` exists
  because on RTSP we can only *wait* for the next keyframe. On WHEP we could
  ask for one, and overriding gives that up too.

This is a genuine trade, so state it rather than discover it: the override buys
clean bytes, one parser, and no unbounded decode; it costs the two mechanisms
that make WebRTC resilient. Accepted for a first implementation, with the
mitigation noted — depackr already computes exactly which sequence numbers are
missing, in `_ordered()`, more precisely than aiortc's `NackGenerator` does.
Feeding our own loss data into a NACK is a smaller job than it looks and is the
obvious follow-up if WHEP sources turn out to be lossy in practice. §9's PLI
paragraph must be corrected either way; it currently justifies a decision with
a fact this design invalidates.

The residual risk is precisely the one worth guarding: an override that stops
being called is silent. The seam test must assert packets *arrive*, not merely
that the attribute exists.

### 11c. The event loop is not the caller's thread

Unstated in the first draft, and it is the part most likely to produce a
Heisenbug. `_handle_rtp_data` runs on aiortc's event loop; `collect()` is
called from the synchronous caller. The buffer between them is shared mutable
state across threads.

`list.append` is atomic under CPython's GIL, so accumulating datagrams needs no
lock — but *swapping or draining* the buffer while the loop appends to it does,
and so does reading a byte counter the loop is incrementing if the two must
agree. The design commitment: one lock around take-and-reset, and the collector
never hands out the live list. Cheap, and the alternative is a truncated read
that reproduces once a week.

## 12. `[whep]` is a separate extra — and it moves PyAV

Declared separately from `[capture]`, because the reasons are separate: a
caller validating a WHEP endpoint has no business being told to install
Pillow.

The dependency footprint does not respect that separation, and the numbers
matter:

```
aiortc 1.15.0 requires  av<18.0.0,>=14.0.0
depackr[capture] requires  av>=11
```

**Installing `[whep]` downgrades PyAV.** Resolving `aiortc` against a
tree holding av 18.0.0 pulls it back to 17.1.0. That is compatible with our
own floor, so nothing breaks today — but three consequences follow:

1. `depackr[capture,whep]` is pinned below av 18 by a transitive constraint no
   depackr file mentions. It must be documented where someone will see it.
2. Any benchmark or measurement taken on av 18 is not automatically valid for
   a `[whep]` install.
3. `codec/_deps.py` currently checks a **floor only**. A dependency that
   actively moves PyAV is exactly what makes a ceiling worth having — if
   aiortc's cap ever drops below what the capture path needs, the guard as
   written blesses it and the failure resurfaces deep in the muxer, which is
   the bug the guard was built for. Adding a ceiling is cheap; deciding
   whether the ceiling is depackr's business is a Phase 3 call.

Unchanged: the pure-stdlib core. `import depackr` must not pull aiortc any
more than it pulls PyAV. Lazy import inside the transport, and
`tests/test_layering.py` extends to cover it in the same clean subprocess.

## 13. The async seam stops at the transport edge

aiortc is asyncio. depackr's public API is synchronous and stays that way.

**Rule: nothing under `depacketize/` or `codec/` learns what a coroutine is.**
`collect_access_units` is not made async, not given an async variant, and not
called from inside the event loop. `validate_whep_stream` and
`clip_whep_stream` are ordinary blocking functions that own a loop for their
duration and hand the rest of the library plain bytes.

Two hazards to design against rather than discover:

- **Reentrancy.** `asyncio.run()` raises if the calling thread already has a
  running loop, so a user calling depackr from inside their own async
  application gets an error from a library that never advertised itself as
  async. Either the transport runs its loop on a dedicated thread, or the
  constraint is documented and enforced with a clear message. Silently
  failing on the caller's loop is not an option.
- **§5a applies unchanged.** The layer owning the connection owns draining the
  generator. For WHEP the "connection" is a peer connection on another
  thread's loop, which makes the ordering easier to get wrong and no less
  mandatory: nothing may read `DepackStats` until the packets are drained, and
  teardown (`DELETE`) must not race the drain.

## 14. Handshake

POST the offer to the endpoint as `application/sdp`; expect `201 Created`, a
`Location:` header, and the answer in the body; `DELETE` that location to tear
down. One `recvonly` video transceiver. ICE gathered fully before the POST —
the base profile has no trickle, and adding one is not Phase 3's job.

Codec comes from the **answer**, not the offer: the server picks. `net/sdp.py`
already parses what is needed. Bearer-token auth on the POST, since every
hosted WHEP service wants one.

### 14a. No STUN by default, and it is not a micro-optimization

aiortc's `RTCIceGatherer.getDefaultIceServers()` returns
`[RTCIceServer("stun:stun.l.google.com:19302")]`, and a bare
`RTCPeerConnection()` uses it. So out of the box, **every peer connection sends
a STUN Binding Request to a Google server** and blocks gathering until it
answers or times out.

That default is right for the case WebRTC was designed around — two browsers
behind NATs, each needing to discover the public address its NAT maps it to
before either can be reached. It is wrong for us in three separate ways:

- **WHEP is client→server, not peer→peer.** The server is reachable by
  definition; we just POSTed an offer to its URL. Our host candidate plus the
  server's own candidates is sufficient — the server learns our reflexive
  address from the packets it receives. There is nothing we need to discover
  in advance.
- **Cameras live on isolated networks.** On a segment with no route out, the
  request cannot succeed and gathering simply waits out its timeout, every
  time.
- **Silent third-party contact.** depackr is used to audit and validate camera
  infrastructure. A library in that position making an unannounced outbound
  connection to Google on every capture is the kind of thing that ends a
  security review, regardless of latency.

Measured on loopback, offer to five packets received:

| | with the default STUN | `iceServers=[]` |
|---|---|---|
| ICE gathering (per peer) | 5 005 ms | 3 ms |
| total to five packets | 10 264 ms | 188 ms |

**54× on setup, and the 5 s is pure timeout — not work.** Actual ICE+DTLS
negotiation is ~20 ms; first packet lands ~60 ms in.

So the transport constructs its peer connection with `iceServers=[]`, and
exposes an `ice_servers=` argument for the genuine NAT-traversal case rather
than making everyone pay for it. Anything that needs TURN needs credentials
anyway, so it cannot be a default.

`WhepDetail` in `_result.py` alongside `RtspDetail` / `RtpDetail`, carrying
what is observable and diagnostic at this layer — HTTP status, resource
location, ICE and DTLS end states. `RtpDetail` is still populated from our own
`DepackStats`, which is the entire point of tapping where we tap.

## 15. The codec matrix does not carry over

Phases 1 and 2 proved four codecs on the wire. WHEP will not.

MJPEG and MPEG-4 are **not WebRTC video codecs** — there is no RTP payload
mapping for them in a browser-facing stack, so two of the four are gone by
specification, not by effort.

> **The premise inverted in Phase 5.** "The matrix does not carry over" is
> still the right rule and MJPEG/MPEG-4 are still excluded by specification —
> but WHEP now carries **five** video codecs to RTSP's seven, having gained
> VP8, VP9 and AV1. It is no longer the narrower transport by much, and the
> two it lacks are the two no WebRTC stack can carry.

The codec table has now been read rather than assumed:

```python
# aiortc/codecs/__init__.py — the entire default video set
add_video_codec("video/VP8")
add_video_codec("video/H264", {... "packetization-mode": "1" ...})   # x2 profiles
```

**aiortc offers VP8 and H.264 out of the box. No H.265, no VP9, no AV1.**

The scope line, which is not "whatever aiortc ships": **WHEP covers every codec
depackr already depacketizes and can be made to receive** — H.264 natively, and
**H.265 via a registry patch**. Not VP8/VP9/AV1 *at the time of writing*, which
would need new depacketizers in depackr and are genuinely later work — they
arrived in Phase 5 and the note below records what changed. MPEG-4 and MJPEG
are moot, being unservable over WHEP at all. So the Phase 3 matrix is **two
rows, both real coverage**.

> **Superseded in Phase 5 for VP8, VP9 and AV1.** The scope *rule* above is
> unchanged — still "every codec depackr can depacketize and receive" — but
> all three now satisfy it, so `WHEP_CODECS` is **five** entries:
> `{H.264, VP8, VP9, AV1, H.265}`. They cost different amounts. VP8 needed
> only the constant, since aiortc ships it; **VP9 and AV1 each needed the same
> registry append H.265 does**, because the sentence above is exact — aiortc
> offers VP8 and H.264 and nothing else. The exclusions below that read "VP8"
> as the example of an unreadable codec are historical; `video/rtx` is the live
> one. See §26.

H.265 belongs here rather than in a later phase because nothing about it is a
second implementation: `_access_units_h265` already exists, and the handshake,
tap, offer/answer and wire client are byte-identical between the two. Shipping
H.264-only would mean hardening the codec constraint to one codec and then
undoing that, plus re-running the whole negotiation matrix, to add a codec the
depacketizer already handles.

### 15a. Why the H.265 registry patch works — for a narrower reason than it seems

Registering H.265 gets defended with three facts about aiortc's receive path,
and **two of them do not apply to this design**. Worth writing down, because
relying on a true-but-irrelevant reason is how a plan survives review and then
fails.

Commonly cited, and both moot here:

- *"An unknown payload type is dropped at `self.__codecs.get(packet.payload_type)`,
  so H.265 must be registered to be received."* That gate is in
  `RTCRtpReceiver._handle_rtp_packet` — the method §11a overrides away. It never
  runs for us.
- *"`depayload()` has an `else: return payload` branch, so an unregistered
  codec's RTP flows through unchanged."* Also only reachable from
  `_handle_rtp_packet`. Also never runs.

The reason that does hold is simpler and stronger: **reception is unconditional.**
Tapping `_handle_rtp_data` is below routing, so every decrypted RTP packet
reaches us regardless of payload type, registration, or whether aiortc has the
faintest idea what the codec is. There is no reception gate to pass.

So the registry patch buys exactly one thing: **H.265 appearing in the SDP
offer** with a payload type, so the server is willing to send it.
`get_capabilities()` iterates `CODECS[kind]`, so appending before the
`RTCPeerConnection` is constructed is sufficient. No `RTCRtpReceiver`
subclassing, no depayloader stub.

Two decode-path escapes verified rather than assumed:

- `get_decoder` is called **inside `decoder_worker`**, lazily, on the first task
  to arrive on its queue. We never feed that queue, so it never fires and the
  absence of an H.265 decoder in aiortc is irrelevant.
- `get_encoder` is called only from `RTCRtpSender`'s encode path. A `recvonly`
  transceiver never encodes, so it never fires either.

Two implementation details that will bite if skipped:

- **Register the `video/rtx` partner too.** Every entry `init_codecs()` creates
  is a pair — the codec at `dynamic_pt`, then `video/rtx` at `dynamic_pt + 1`
  with `parameters={"apt": dynamic_pt}`. A lone H.265 entry is the one shape
  the table has never contained, and is the likely form of the reported
  `video/rtx` wrinkle.
- **Derive the payload type; never hardcode it.** `init_codecs()` allocates
  from a `dynamic_pt` counter starting at 97, so today the next free value is
  103 — *today*. Hardcoding it means an aiortc release that adds one codec
  silently produces a duplicate payload type in our offer, which is an interop
  bug no test of ours would catch. Take `max(existing payload types) + 1`.

**Confidence, stated honestly:** the code paths above are unambiguous and were
read in the source, but H.265 receive on aiortc is requested-and-unimplemented
upstream, so there is no shipped precedent to copy. Low risk, not no risk, and
the first thing the integration matrix must prove.

### 15b. Constraining the offer

The inverse of the table is still a trap: aiortc will happily offer **VP8,
which depackr cannot depacketize**. Left alone, negotiation can hand back a VP8
answer and produce a stream we receive perfectly and cannot read — a failure at
capture time for a session that succeeded at every protocol step.

So the offer is constrained rather than the answer checked afterwards.
`RTCRtpTransceiver.setCodecPreferences()` is public API and takes a list of
`RTCRtpCodecCapability`. The constraint set was **{H.264, H.265}** — which
makes an unsupportable answer unrepresentable rather than merely detectable.
A server offering none of the set then fails negotiation cleanly, which is the
correct and legible outcome.

The mechanism outlived its example. Phase 5 added VP8, then VP9, then AV1
(**{H.264, VP8, VP9, AV1, H.265}**) as depackr learned to depacketize them,
and the exclusion it enforces is now `video/rtx` — advertised by aiortc, never
requested by us, because the tap forfeits NACK (§11b). What is constrained
changes per phase;
that the offer is constrained does not.

This is worth stating up front because the integration harness is
matrix-shaped, and a Phase 3 matrix that silently listed four codecs would be
half skips pretending to be coverage. Two rows, both green, is coverage; four
rows with two skipped is a scoreboard. MediaMTX serves WHEP on `:8889`, which
is why `whep+http` exists (§8), so the harness extends rather than gains a
second server — and the H.265 row is the one that has to prove §15a, since it
is the part with no upstream precedent.

## 16. Open questions — both now closed

- ~~**Whether the collector protocol grows, or WHEP adapts to it.**~~
  **Closed: WHEP adapted, and the protocol is untouched.** `WhepCollector`
  buffers pushed packets behind the same `collect()` / `packets()` /
  `diagnose()` three, so `collect_access_units` and everything above it never
  learned a third wire shape exists. Two things made that the right call
  rather than the lazy one: what arrives is a list of decrypted RTP datagrams,
  which is exactly what `DatagramCollector` already holds, so only *who
  appends* differs; and the RSS envelope held, so there was no measured reason
  to reshape a protocol two transports and 500 tests depend on.

  It bucketed by payload type rather than filtering at ingest, which was not
  required by WHEP and is the seam a future audio track joins through — a
  second *selection*, not a second ingest path. `payload_types()` fell out of
  that for free and turned out to be the field that distinguishes "negotiated
  cleanly, sent nothing" from "sent only audio".

  One WHEP-only hazard surfaced in the adapting: packets arrive whether or not
  a collection window is open, so a round has to be measured between window
  *ends*. Resetting on entry silently loses everything that lands in the gap,
  and `_collect_units` reads that zero as "the source went quiet". The socket
  collectors have no equivalent problem — nothing arrives while they are not
  reading.

- ~~**Whether `codec/_deps.py` gains a version ceiling** (§12).~~ **Closed: no
  ceiling.** `[capture,whep]` was installed and the downgrade happened exactly
  as predicted (av 18.0.0 → 17.1.0), then the full hermetic *and* real-wire
  suites were run on av 17 — all green, including every mux and decode path.
  So the `av>=11` floor is now supported by evidence at 17 rather than only at
  18, and the gap to aiortc's `<18` cap is comfortable. A ceiling would be
  guarding a collision that does not exist. The residual risk runs the other
  way — capture one day needing an av 18 feature while `[whep]` holds the tree
  at 17 — and that is a *floor* problem, which the existing check already
  reports the moment the floor is raised.

Nothing in the WHEP design is open. Phase 3's core is implemented and proven
on a real wire, H.265 included.

# Design delta — audio on clips (Phase 4)

> The trigger in §9 has fired. `clip` grows an audio track, so RTCP SR stops
> being additive. This delta is the whole of that work; §17 restates the thesis
> after measuring it, and the measurement changed it.

## 17. The thesis, corrected by measurement

The framing this sprint started from: *ffmpeg's `-c copy` aborts a G.726 clip
because MP4's codec-tag table refuses the codec, so depackr wins by being
tolerant where ffmpeg is strict — the same story as the input-open column of
the benchmark.*

Half of that survives contact with the tooling. Measured on this tree
(av 17.1.0, ffmpeg 8.x libavformat) rather than assumed:

| audio codec | mp4 | mkv | mov | via **libavformat** (ffmpeg CLI) |
|---|---|---|---|---|
| `pcm_mulaw` / `pcm_alaw` | ✗ | ✓ | ✓ | tag table refuses mp4 only |
| `adpcm_g726` | ✗ | ✓ | ✓ | tag table refuses mp4 only |
| `aac`, `opus` | ✓ | ✓ | ✓ | |

| audio codec | mp4 | mkv | mov | via **PyAV** (`add_stream` / `add_mux_stream`) |
|---|---|---|---|---|
| `pcm_mulaw` / `pcm_alaw` | ✗ | ✗ | ✓ | PyAV allow-list, stricter than libavformat |
| `adpcm_g726` | ✗ | ✗ | ✗ | PyAV allow-list, stricter than libavformat |
| `aac`, `opus` | ✓ | ✓ | ✓ | |

Observed error, identically from both layers on the refused rows:
`ValueError: 'matroska' format does not support 'adpcm_g726' codec` (PyAV) and
`Could not find tag for codec adpcm_g726 in stream #0, codec not currently
supported in container` (ffmpeg).

Three corrections fall out, and each one moves work:

1. **MP4 really does refuse both G.711 and G.726**, at the libavformat level,
   for real. That part of the premise holds — and it holds for G.711 too, which
   the sprint plan had filed as "the common one, easy". G.711 is easy at the
   *depacketizer* and hard at the *container*; the difficulty was mis-attributed
   to the codec when it belongs to the mux.
2. **"Pick a container that holds it" is a remedy for ffmpeg and not for us.**
   libavformat will put G.726 in Matroska; PyAV's `supported_codecs` allow-list
   will not, because it is derived from the muxer's `codec_tag` tables and
   Matroska does not use tag tables — it maps codec IDs to strings. So PyAV
   under-reports, `add_mux_stream` refuses on the same check as `add_stream`,
   and there is no public escape hatch. **On this row depackr is the strict one,
   not ffmpeg.** Saying otherwise in the README would be a claim the tooling
   contradicts.
3. **The win therefore has to come from the ladder, not from permissiveness.**
   ffmpeg `-c copy` on an incompatible pair kills the *whole* mux and writes no
   file — the video goes down with the audio. depackr always writes the file and
   states what it did to the audio to get there. That is a real and defensible
   difference, and it is the one this phase must actually deliver.

### 17a. Decoding G.726 needs a route PyAV does not advertise

The transcode rung of the ladder needs a G.726 *decoder*, and the obvious call
fails: ffmpeg's `g726` decoder reads `bits_per_coded_sample` off the codec
context and rejects anything outside 2–5, and **PyAV exposes
`bits_per_coded_sample` on the video codec context only** — the audio one has
no such attribute. So `av.CodecContext.create("adpcm_g726", "r").decode(...)`
dies at open with `avcodec_open2("g726", {}) returned 22`. The decoder has no
AVOptions to set it by, either; only the *encoder* has `code_size`.

The route that works, verified: libavformat's **raw `g726` demuxer** does take
`code_size` as an option, so opening the reassembled elementary bytes as a
container configures the decoder correctly.

```python
av.open(io.BytesIO(elementary), "r", format="g726",
        options={"code_size": "4", "sample_rate": "8000"})
```

Measured: 4000 bytes → 8000 samples at 8 kHz, 4 frames. The same trick covers
`mulaw` and `alaw`, which also have raw demuxers, and it is the *only* route
for G.726 short of writing an ADPCM decoder in Python.

It also resolves the packing question for free. ffmpeg names the two variants
by their bit order — `g726` is "big-endian / left-justified", `g726le` is
"little-endian / right-justified" — which is exactly the RFC 3551 `G726-32`
versus AAL2 `AAL2-G726-32` split. The SDP encoding name selects the demuxer.

> **Was open; settled on the wire, and the guess above was backwards.** The
> question was whether RFC 3551 packing maps to `g726` and AAL2 to `g726le`.
> **It is the reverse**: plain `G726-*` is `g726le`, `AAL2-G726-*` is `g726`.
> Established against a real publisher by comparing spectra with a
> known-correct decode, and pinned by `tests/test_audio_g726_packing.py` —
> §25 and the §20 footnote.
>
> The reasoning for *why* it had to be settled on the wire held exactly:
> both decode without error on arbitrary bytes, so a swap produces **noise,
> not an exception**. Worth keeping as the shape of the risk, and as a
> reminder that the plausible reading of the names is the wrong one.

## 18. Audio reuses `AccessUnit`. No parallel type.

An audio frame is a timestamp, some bytes, and whether loss touched it —
`AccessUnit` already. Adding an `AudioAccessUnit` would fork every consumer
(`unwrap_timestamps`, `trim_*`, the muxer, the counters) for no new field.

Two fields need their audio reading stated, because both are video words:

- **`keyframe` is always `True`.** Every audio frame in every codec here is
  independently decodable. MJPEG already sets this unconditionally, so the
  precedent exists and nothing downstream is surprised.
- **`timestamp` still carries the RTP timestamp**, which for audio advances by
  *sample count* rather than by frame duration on a 90 kHz clock. `pts = ts`,
  `time_base = 1 / clock_rate` — the same two lines, with `clock_rate` read from
  `a=rtpmap` (8000 for G.711/G.726, 48000 for Opus) instead of defaulted to
  90000. `unwrap_timestamps` needs no change; 32-bit wrap at 8 kHz is ~6 days.

The consequence of `keyframe=True` everywhere is that `has_usable_keyframe` is
trivially satisfied by any audio unit, which is why §21 keeps audio out of the
stop condition entirely and §24 keeps it out of `snap`.

## 19. The loss contract has two shapes, and both are mandatory

`tests/test_loss_conformance.py` asserts one rule over every codec in
`PYAV_CODEC_NAMES`: *a media unit is never assembled across a hole.* It proves
it by fragmenting one unit across three packets and dropping the middle.

That test is unrunnable for most audio codecs, because **most audio codecs never
fragment**. G.711, G.726 and Opus put one or more whole frames in one packet and
define no fragmentation header; there is no "middle packet of a unit" to drop.
Only AAC fragments — RFC 3640 splits an oversized AU across packets sharing a
timestamp, and RFC 6416 LATM can do the same.

The wrong fix is to exempt the packet-aligned codecs, which turns the registry's
"no silent skips" guard into a loophole the next codec walks through. The right
fix is that there are **two contracts**, each with its own synthesizer table, and
every codec in the registry must appear in exactly one:

- **`_SPLICE_SYNTHESIZERS`** (h264, hevc, mpeg4, mjpeg, aac, latm) — the
  existing rule. Drop a continuation fragment; assert nothing splices, the unit
  is marked incomplete, and `fragments_dropped_on_loss` rises.
- **`_GAP_SYNTHESIZERS`** (pcm_mulaw, pcm_alaw, adpcm_g726, opus) — the
  packet-aligned rule, which is a different assertion and not a weaker one.
  Drop a whole packet; assert (a) the neighbors are emitted as **separate**
  units and are still `complete`, because nothing about them is damaged, (b)
  their timestamps leave a **gap of exactly the missing packet's duration**, so
  the muxer writes silence rather than shortening the track, and (c)
  `packets_lost` records it.

A codec in neither table fails the registry test, exactly as today.

Point (b) is the one worth stating twice. Concatenating either side of an audio
hole is not a decode error — it is a track that plays back *shorter than it was*
and drifts out of sync with the video from the hole onwards. That is the audio
equivalent of the spliced NAL: byte-for-byte plausible, silently wrong. Honoring
the RTP timestamp handles it for free, which is precisely why the timestamp must
come from the packet and never from a running sample count.

## 20. The codec set, and what each one actually is on the wire

| SDP encoding name | PyAV | RFC | wire shape |
|---|---|---|---|
| `PCMU` (static PT 0) | `pcm_mulaw` | 3551 §4.5.14 | raw samples, packet-aligned |
| `PCMA` (static PT 8) | `pcm_alaw` | 3551 §4.5.14 | raw samples, packet-aligned |
| `G726-16/24/32/40` | `adpcm_g726le`¹ | 3551 §4.5.4 | packed codewords |
| `AAL2-G726-16/…/40` | `adpcm_g726`¹ | 5391 | packed codewords |
| `mpeg4-generic` | `aac` | 3640 | AU-headers section, then AUs; fragments |
| `MP4A-LATM` | `aac` (LATM) | 6416 | AudioMuxElement; fragments |
| `opus` | `opus` | 7587 | one Opus packet per RTP packet |

¹ **The G.726 rows are crossed relative to their names, and that is correct.**
Plain `G726-*` maps to ffmpeg's `g726le`; `AAL2-G726-*` maps to `g726`. Reading
the names the obvious way round produces audio that decodes without error and
sounds wrong. Established on a live camera against a known-correct decode and
pinned by `tests/test_audio_g726_packing.py` — see §25. Do not "fix" this.

Two entries in that table are the sprint's real work and the rest are short:

- **G.726** because of §17a, and because the bits-per-sample is not on the wire
  — it is in the *encoding name* (`G726-32` → 4 bits) and must be parsed out of
  `a=rtpmap` rather than guessed. A wrong code size decodes to noise without
  erroring.
- **AAC** because it is two unrelated encapsulations behind one codec name, and
  the fmtp decides which: `mpeg4-generic` carries `sizeLength` / `indexLength` /
  `indexDeltaLength` and an AU-headers section whose length is in *bits*;
  `MP4A-LATM` carries a `config=` hex blob and a length-prefixed mux element.
  They share no parsing code. The reference implementation filed in the backlog
  (`tphakala/go-audio-stream`) splits them into separate packages for the same
  reason, and it is worth reading for the LATM framing specifically — it has no
  G.726, which is the one that bites.

Both AAC forms need `AudioSpecificConfig` as extradata before a decoder or a
muxer will take them, and it arrives in fmtp (`config=`), not in-band. That is
the audio twin of the SPS/PPS extradata problem `_muxer_extradata` already
solves for video, and it fails the same way: no extradata means the container
rejects every packet and writes an empty file.

New builders go in **`depacketize/audio.py`**, registered into
`_ACCESS_UNIT_BUILDERS` from `codecs.py`. `codecs.py` is already 726 lines and
these add roughly as much again; the dispatch table stays the single registry so
nothing about §19's guard changes.

## 21. Audio is a second *read*, never a second collection

This is the load-bearing structural decision of the phase, and it is the one
that keeps invariants 1 and 2 intact.

Both tracks arrive on **one** connection — one TCP socket for RTSP interleaved,
one DTLS transport for WHEP — so there is one collector and one buffer. Audio
therefore does not get its own `collect_access_units` call. **Video drives
collection; audio is a second read of bytes that are already in hand.**

```
collect_access_units(collector, video_fmt, is_satisfied=_enough)   # pumps
iter_access_units(collector.packets(stats, select=audio_sel), …)   # does not
```

Everything follows from that:

- `is_satisfied` is untouched, so **snap and clip still differ only in
  `is_satisfied`** (invariant 1) and audio has not become a new capture mode
  with its own loop (invariant 2).
- Audio can never make a clip wait longer, stop earlier, or fail. The worst case
  is a shorter audio track than video track, which is reported, not an error.
- It generalizes the WHEP payload-type seam to RTSP instead of inventing a
  second mechanism. `WhepCollector.packets(stats, payload_type=…)` already does
  this; `InterleavedCollector` gains the same shape as
  `packets(stats, channel=…)`, which is a one-line change because it already
  stores every channel's bytes and filters at read.

Per transport, what has to happen upstream of that read:

- **RTSP** — a second `SETUP` for the audio track's control URL on the same
  session, with `interleaved=2-3`, before `PLAY`. `DEFAULT_TRANSPORT` hardcodes
  `interleaved=0-1` today and becomes a per-track derivation. One `PLAY`
  covers both; the aggregate URL is already what §"PLAY targets the
  presentation URL" made it send.
- **WHEP** — a second `addTransceiver("audio", direction="recvonly")` in the
  offer, and the tap already carries the audio RTP: aiortc splits RTCP off
  before `_handle_rtp_data`, so *all* media on the connection reaches `feed()`
  and it is bucketed by payload type already. This is the seam paying off
  exactly as §16 predicted — a different selection, not a different ingest path.
- **`rtp://`** — out of scope, and not by omission. Bare RTP is one stream per
  port with no signaling to say what the other port carries; there is nothing
  to select between. Stated so it does not read as an oversight.

## 22. The muxer becomes multi-track, and grows a compatibility ladder

`_mux` is single-video by construction: one `add_stream`, one `width`/`height`/
`pix_fmt`, one PTS/DTS timeline, video-specific extradata. It takes a
`list[Track]` instead, where a `Track` carries its kind, PyAV codec name, units,
clock rate and channel count. The video branch keeps every hard-won behavior
unchanged — dimensions, `_PIX_FMT`, `_muxer_extradata`, the strictly-increasing
DTS nudge, the reorder-lag PTS shift. The audio branch needs none of it: no
B-frames means `dts == pts`, and there is nothing to derive a frame size from.

**The ladder**, applied to the audio track only, and only when the caller asked
for audio. Video never degrades — a clip that could be written before this phase
is written identically after it.

1. **copy** — the container accepts the codec already
   (`container.supported_codecs`). Free and lossless. In practice this rung is
   for AAC and Opus input only; see below.
2. **transcode to AAC** — it does not. Decode via §17a, re-encode to AAC.
   Verified to open at 8 kHz mono and to mux into mp4, mkv *and* mov, so the
   target is fixed rather than negotiated per container.
3. **drop** — the audio genuinely cannot be decoded (no encoder in this build,
   the decoder refused, the payload was unusable). Write the video-only clip and
   say why.

**The target is AAC, not "whatever this container accepts", and that is what
collapses the problem.** The first draft of this ladder tried to pick a
container per codec, which does not survive §17: PyAV will not put G.711 or
G.726 anywhere except G.711 into `.mov`. normalizing the *output* instead makes
the container matrix irrelevant — one encoder, three containers, every camera
codec. The remaining rung-1 check is one condition and it is worth keeping only
because re-encoding AAC to AAC, or Opus to AAC, is generation loss for nothing.
Both of those copy cleanly into all three containers.

So the honest name for the win is **normalize and always write**, not
container-permissiveness. depackr decodes whatever the camera emits and outputs
universal AAC; ffmpeg's `-c copy` on the same input aborts the mux and produces
no file at all, taking the video down with the audio. **Never abort** is the
invariant: a clip request that would have produced a file without audio must
still produce that file with `audio=True`.

The result carries the outcome rather than burying it:

```python
@dataclass
class AudioTrack:
    codec: str | None          # SDP encoding name, e.g. "G726-32"
    payload_type: int | None
    clock_rate: int
    channels: int
    frames: int
    duration_s: float
    action: str                # "copy" | "transcode" | "dropped"
    detail: str | None         # "adpcm_g726 -> aac: mp4 refuses adpcm_g726"
    sync_source: str           # "rtcp" | "arrival"
    sync_offset_ms: float
```

hung off `ClipResult.audio` as a detail slot — the same shape `StreamValidation`
uses, for the same reason: the core stays neutral and the layer-specific fields
live where they mean something.

## 23. A/V sync: RTCP SR is authoritative, arrival order is the stated fallback

Two tracks have independent, randomly-based RTP timestamp spaces. Nothing in the
RTP headers relates them. RTCP SR is the only thing on the wire that does — it
pairs each stream's RTP timestamp with an NTP wallclock, and two SRs give the
offset. §9's trigger has fired and this is why.

But a fallback is required, not optional, because SR arrives on its own schedule
(RFC 3550 §6.2, typically every ~5s) and a 3-second clip can legitimately finish
before one lands. Aborting the audio track over a missing SR would be the
ffmpeg-strictness failure mode reproduced in our own code.

- **`sync_source="rtcp"`** — an SR was seen for both tracks. Both RTP clocks map
  to NTP, the offset is exact, `sync_offset_ms` is the measured value. It is a
  property of *this session*, not of the sender: RFC 3550 has every session pick
  fresh random timestamp bases, and the first SR lands at a different phase
  relative to the video origin each time, so the same source reconnected reports
  a different correction. Comparing the value across sessions is meaningless;
  comparing it to zero tells you how much work the SRs did.
- **`sync_source="arrival"`** — one or both SRs are missing. Anchor on *arrival
  order*: the audio unit whose first packet arrived nearest the video unit that
  became PTS 0. Accurate to network jitter plus one packet interval, so tens of
  milliseconds on a loopback or LAN camera, and honest about it via the field.

**Accuracy, stated as a split.** The two paths are not comparable and a single
figure covering both would be false on the common one:

| `sync_source` | accuracy |
|---|---|
| `rtcp` | within ~2 ms of ffmpeg's placement on the identical stream — sub-frame |
| `arrival` | approximate and session-dependent; hundreds of ms are possible |

The `rtcp` figure is a differential against a reference decoder on one wire,
using a source with a single known A/V event, drift-corrected. It is measured
that way because every cheaper arrangement measures the fixture instead: a
*periodic* pattern only resolves offset modulo its period, two separate
synthetic inputs do not share a start of time, and a lossy audio encoder
quantizes the event onset to its own frame grid, which adds a per-cycle ramp
that averaging does not remove.

Anchoring on "each track's own first unit" is **not** an acceptable fallback and
is called out so it does not get written by accident. `trim_to_first_keyframe`
can discard seconds of video while the audio track keeps every frame, so
zeroing both at their own first unit shifts audio ahead of video by exactly the
trimmed interval — a large, silent, plausible-looking desync.

Arrival anchoring needs an arrival index at ingest, which is one counter:
`WhepCollector.feed` is already called once per datagram in arrival order, and
the socket collectors read in order too. It does not need a wallclock.

**RTCP itself is new plumbing on both transports** and lands last, after audio
is already capturing on the arrival fallback:

- **RTSP** — SR arrives on interleaved channel 1 (video) and 3 (audio).
  `interleaved_source` already filters by channel and already sees those bytes;
  it discards them today. An SR parser (RFC 3550 §6.4.1 — NTP 64-bit, RTP
  timestamp 32-bit, off a PT=200 packet) is ~30 lines.
- **WHEP** — the tap is on `_handle_rtp_data` and aiortc routes RTCP to
  `_handle_rtcp_data` separately, so this is a **second tap on a second seam**,
  and it must be read out of the installed aiortc the way §11a read the first
  one rather than assumed symmetric.

## 24. API surface, and what deliberately does not change

```python
clip_rtsp_stream(url, out_path, seconds=5.0, *, audio=False, …)
clip_whep_stream(url, out_path, seconds=5.0, *, audio=False, …)
capture_clip(collector, codec_format, out_path, *, audio_track=None, …)
```

- **Opt-in, and off by default.** `audio=False` keeps every existing caller,
  test and benchmark row byte-identical. The benchmark's clip numbers were
  measured video-only and stay comparable.
- **`snap` never gets audio.** A JPEG frame has no audio and the argument would
  be meaningless. This is not left to convention: `keyframe=True` on every audio
  unit means `has_usable_keyframe` is trivially satisfied, so an audio codec
  reaching `capture_frame` would "succeed" at collection and then fail in the
  decoder. `codec_kind(codec_format) -> "video" | "audio"` goes in
  `depacketize/codecs.py` and `capture_frame` refuses a non-video codec by name.
- **`codec_supported` becomes kind-aware** for the same reason — it currently
  gates `capture_clip`, and answering `True` for an audio codec in the video
  slot is the same trap one function further out.
- **CLI**: `depackr clip --audio`. `validate` reports the audio track in the
  detail block it already prints; it does not gain a flag.
- **Extras unchanged.** Decode, encode and mux are all PyAV, so audio is inside
  `[capture]` and the pure-stdlib core stays pure. `depacketize/audio.py` is
  stdlib-only like every other depacketizer.

## 25. Phase 4 order, and the items that were open

| Step | Scope | Ships |
|---|---|---|
| **4.1** | `depacketize/audio.py` — G.711, G.726, Opus. §19's two-contract conformance split. `codec_kind`. | **done** |
| **4.2** | Multi-track `_mux`, the §22 ladder, arrival-order sync, `ClipResult.audio`. | **done** |
| **4.3** | Track discovery + selection: SDP audio track, RTSP second SETUP on channel 2, WHEP audio transceiver, `packets(select=…)`; `audio=True`, `--audio`. | **done — `clip` has sound** |
| **4.4** | RTCP SR parser + both taps; `sync_source` upgrades to `"rtcp"`. | **done** |
| **4.5** | AAC *receive* — RFC 3640 and RFC 6416. Completeness, not the critical path; see below. | **done** |

Proven on the wire at 4.3, one source, one minute, both tools:

```
depackr   261437 bytes: hevc 2.91s + aac 8000 Hz mono 3.00s, peak -18.1 dBFS
ffmpeg    -c copy: "Could not find tag for codec pcm_alaw in stream #1"
                   "Could not write header" -> a 0-byte file
```

The pairing does not merely cost ffmpeg its audio. It costs it the video.

### 25a. What camera audio actually is, and how it reorders the work

Camera audio in practice is overwhelmingly G.711 — `pcm_alaw` and `pcm_mulaw`.
AAC and G.726 do occur but are rare by comparison. Three consequences follow
from that distribution, and they are the reason 4.5 moved to last:

- **G.711 is the codec that has to be rock-solid**, because it is what cameras
  actually emit. It is also the one PyAV will not mux outside `.mov`, so the
  common input takes the transcode rung — the ladder's *default* path, not its
  exception. Real-wire proof priority is G.711 and nothing else.
- **AAC receive stops being urgent and stops being a mux question entirely.**
  Output is always AAC, so the two RTP encapsulations only matter for the rare
  camera that *emits* AAC and only for depacketizing it. Both still get built;
  neither gates `clip` having sound.
- **G.726 keeps its priority as a correctness item, not a container one.** The
  packing mapping (§17a) still has to be settled on the wire, because a swap
  decodes to noise rather than erroring — but that is now about the decode being
  right, not about where the bytes can be stored.

**Phase 4 is complete.** Everything below was closed with evidence.

- ~~**The G.726 packing mapping** (§17a).~~ **Closed, and it was inverted.**
  Plain `G726-*` is ffmpeg's `g726le`; `AAL2-G726-*` is `g726` — the reverse of
  what the names suggest. Caught on a live camera by comparing spectra against a
  known-correct decode (low-band 0.239 vs 0.477, centroid 1998 Hz vs 1331 Hz),
  then confirmed from four independent data points before being changed. Now
  pinned by `tests/test_audio_g726_packing.py`, which correlates decoded audio
  against ffmpeg's encoder using **broadband noise** — a pure tone still
  correlates at 0.954 through the wrong packing and would have shipped the bug
  under a green test.
- ~~**Whether aiortc's RTCP seam is as clean as its RTP one** (§23).~~
  **Closed, and it is not symmetric.** `_handle_rtcp_data(data)` takes one
  argument where the RTP seam takes two, and — more importantly — it must be
  *chained* rather than replaced. The RTP override has to be terminal because
  aiortc's receive path starts a decoder thread and fills queues nobody drains;
  the RTCP path only records a stats object, so swallowing it would buy nothing
  and cost the connection its own bookkeeping. Assuming symmetry would have
  produced a working tap with a needless regression behind it.

- **Measured: MediaMTX emits SR every 10 seconds**, on both RTCP channels
  together, never before t=10. A clip has to outlast that to reach the exact
  path at all — which is the evidence for the arrival fallback being required
  rather than a nicety, not an assumption about it.
- **Two publishers, not one.** MediaMTX is one shape, and one shape is half a
  test: the payload-type selection bug was invisible against MediaMTX and only
  appeared against a second stack that answers one codec at two payload types.
  An H.265+G.711 pair is the first target, and unlike the video case it
  exercises the ladder's real path on the first try, because G.711 cannot be
  copied into an `.mp4`.
  <!-- This bullet used to cite a section title that has never existed in this
  document; the fact is stated inline rather than pointing at nothing. -->

## 26. Phase 5 — VP8 / VP9 / AV1

Three codecs that look like one item and are not. The depacketizers are the
easy third of the work; the container and the muxer decide the shape.

### 26a. What was measured before any of this was designed

The audio phase established that this matrix cannot be reasoned to, so it was
measured first — a real stream-copy remux of each codec into each container,
judged by reading the result back rather than by asking what is supported.

| codec | out-of-band config | `.mp4` | `.mkv` | `.webm` | aiortc offers it |
|---|---|---|---|---|---|
| VP8 | none | **refused** | copies | copies | **yes** — offer-list line only |
| VP9 | none | copies | copies | copies | **no** — registry patch, like H.265 |
| AV1 | `av1C`, **built by the muxer**¹ | copies | copies | copies | **no** — registry patch |

¹ The one codec here with out-of-band configuration that depackr neither
supplies nor synthesizes: the encoder-backed stream builds `av1C` from the
declared dimensions. Correct only because those come from `_dimensions()` —
declare wrong ones and the container lies while the file still decodes
(§26c).

Three consequences fall straight out:

- **VP8 is the first video codec with no `.mp4` path.** §26b.
- **VP8 and VP9 carry no out-of-band configuration at all**, so the
  encoder-extradata trap (§ the muxer notes) cannot bite them — an
  `add_stream` fallback is genuinely safe for those two. AV1 is the opposite
  case in every respect.
- **The container axis and the negotiation axis are independent, and they
  invert between VP8 and VP9.** VP8 is free to negotiate and awkward to
  contain; VP9 is the reverse. Reasoning about either from the other — "the
  VPx codecs are aiortc-native", "the VPx codecs need Matroska" — is wrong in
  both directions, and each error is a plausible-looking unification.

### 26b. A container it cannot carry is a refusal, and `--auto` is the escape

The default is to **refuse early** — codec and target extension are both known
before capture starts, so there is no reason to spend a capture window on a
file that cannot be written. The message names the extensions that do work and
mentions the flag.

`--auto` is opt-in and means *never get stuck*, bounded by one rule:

- **It substitutes the container freely, because that is lossless.** VP8 from
  `.mp4` to `.mkv` is a pure remux. It writes `out.mkv` — the corrected
  extension and an honest file, never `.mp4` with Matroska bytes inside — and
  reports the substitution in the result rather than burying it.
- **It normalizes audio**, which is only what §22's ladder already does.
- **It never re-encodes video.** A video codec with *no* compatible container
  is still refused under `--auto`, because the only remaining escape would be
  transcoding, and stream-copy-not-re-encode is the property `clip` exists to
  have.

This is the "always write" thesis applied, not excepted. That thesis says: do
not lose the **primary** payload over a **secondary** problem, using handling
that is lossless with respect to the primary. Audio is secondary, so it
degrades. A video codec the container refuses *is* the primary payload — there
is nothing preserved by degrading it, and the only "write anyway" available is
the one thing that forfeits the claim.

**As built** (`codec/_container.py`, pure stdlib so the refusal needs neither
PyAV nor a wire):

- The check runs **before `require_capture()`** and before the first packet.
  Both inputs are known up front, so the cost of getting it wrong is
  measurable: with the policy removed, the same VP8-to-`.mp4` request spends
  the full capture window and then dies in the muxer with
  `'mp4' format does not support 'libvpx' codec`. That is the failure the
  early refusal replaces, and it is what the mutation run produced.
- **A missing extension is refused too**, and `--auto` supplies one rather
  than refusing — it is missing information, not an incompatibility, which is
  precisely the case `--auto` exists for.
- `.mkv` is what `--auto` picks wherever it is available, over `.webm`: it
  carries audio codecs `.webm` will not, so a substitution made for the video
  track does not quietly constrain the audio one beside it.
- The substitution is reported as the **full original path**, not the old
  extension. An extension-less request substitutes to `out.mkv` with a
  requested extension of `""`, and a falsy field there would read as "nothing
  happened" to every caller that checks it — silently writing to a path
  nobody was told about.
- **VP9 is not VP8.** libav copies VP9 into `.mp4` and refuses VP8, so the
  tempting "the VPx codecs need Matroska" unification is a regression. It has
  its own test for that reason.

### 26c. AV1's muxer route: three dead ends, and the one that was not

Spiked before writing a depacketizer, because discovering this at the end is
the expensive order.

`av1C` is a four-byte configuration record followed by the sequence header OBU.
A reference stream copy produces `81000c00` + the stream's own sequence header.
depackr has to parse that OBU anyway to depacketize AV1, so **synthesizing
`av1C` is tractable and is the same pattern as the Opus head** already in the
tree.

Attaching it is the problem. Every route was tried and judged on read-back:

- `add_stream("av1")` resolves to an **encoder**, and an encoder owns its
  extradata. It writes a well-formed `av1C` containing *the encoder's* sequence
  header instead of the stream's — the phase-4 defect reproducing exactly, and
  silent as ever.
- `add_stream_from_template()` — the route that fixed that defect for H.264 —
  **raises `UnknownCodecError`** for AV1. The demuxer reports the *decoder
  implementation* name rather than the codec name, and no encoder answers to
  it. AV1 is the only codec in this set where those two names differ; H.264,
  HEVC, VP8 and VP9 all resolve natively, which is precisely why the template
  route works for them and looked general.

  > **Corrected while building VP8.** Resolving by name is necessary and not
  > sufficient: the template route also needs an elementary demuxer to parse a
  > head with, and libav ships **none for VP8 or VP9** (IVF is a container,
  > not bare frames). So they are not template-route codecs either — they take
  > the `add_stream` fallback, which is safe for them only because neither
  > carries out-of-band configuration. Proven by read-back for both, since
  > Opus is the precedent for a codec passing that path by coincidence. AV1 is
  > blocked on both counts at once.
- `add_mux_stream()`, whose entire purpose is pre-encoded data, produces a
  stream with **no codec context** — only the time base is settable, so there
  is nowhere to put configuration and the header write fails.

> **CORRECTION — this verdict was wrong, and AV1 clip ships working.**
> Re-tested on the box after the conclusion above was challenged. The three
> dead-ends are all real *as stated*, and the inference drawn from them was
> not: **no `av1C` needs attaching, because the encoder-backed stream
> synthesizes a correct one.** `add_stream("av1")`, set the dimensions, mux
> the packets as they arrived, attach no extradata — the written file carries
> a valid `av1C`, ffprobe reports `codec_name=av1` with the right profile and
> size, and it decodes clean. Verified byte-identical to the source stream's
> own `av1C`.
>
> The error was stopping at "`add_stream` builds an encoder, and encoders
> overwrite extradata". True, and the phase-4 defect is real — but that
> defect is about an encoder overwriting extradata *we supplied*. Here we
> supply none, and the thing the encoder builds is the thing we wanted.
>
> **The correctness condition is not the intuitive one, and it is what to
> pin.** The `av1C` is *not* parsed from the in-band sequence header. It is
> synthesized from the dimensions declared on the codec context. Measured
> three ways: declare the right size and the `av1C` matches the source
> byte-for-byte; declare a wrong one and it faithfully records the wrong one;
> declare none and it writes libsvtav1's 640x480 default. In the last two
> cases **the file still decodes cleanly and only the container header lies**
> — the phase-4 defect reproducing on AV1 after all, just one layer over.
>
> So AV1 clip is correct exactly as far as `_dimensions()` is, and that is
> already how `_video_stream` gets its numbers. `test_muxer_extradata.py`
> pins it at 426x178 — not 320x240, which is both the harness default and a
> number a test would plausibly declare itself, so a mismatch would hide.
>
> The lesson worth keeping: a spike that establishes *three routes fail* has
> established exactly that. "Therefore the thing is impossible" is a fourth
> claim, and it needed its own test.
>
> **A second instance of the same split turned up on the decode side.**
> `av.CodecContext.create("av1", "r")` builds a context that accepts packets
> and then raises `NotImplementedError: avcodec_send_packet()` — libav prefers
> `libdav1d`, whose name is not the codec's. `snap` would have failed on every
> AV1 stream. Handled by `DECODER_NAMES` in `depacketize/codecs.py`, which is
> consulted for decoding only; the muxer keeps using the codec name. AV1 is
> still the only codec in the set where the two differ, on either side.

**The format is fine and the underlying library is fine** — a reference
`-c copy` performs this remux correctly, and so, it turned out, does
`add_stream`. Two of the three routes above are genuinely closed by the name
resolution; the third was never closed at all.

So AV1 splits in two, and both halves ship:

1. **Depacketize and decode.** The RTP payload format, the aggregation header
   and OBU reassembly are ours, and `snap` needs only a decoder — via
   `DECODER_NAMES`, per the note above.
2. **`clip`.** `add_stream("av1")` with dimensions declared and no extradata
   supplied. Correct because the dimensions come from `_dimensions()`; see the
   correction block above for what happens when they do not.

`test_extradata_invariant.py`'s allow-list covers the `_video_stream` call
site that AV1 now uses deliberately. The list demands each entry either carry
no out-of-band configuration or be proven by read-back — and **AV1 is the
first entry that needs the second justification**, since unlike VP8 and VP9 it
does have an `av1C`. Proven by
`test_the_av1_clip_container_agrees_with_its_own_bitstream`, alongside a
fixture that drives the wrong-dimension failure so the assertion is not
vacuous.

### 26d. Order, and why it is not the obvious one

By negotiation difficulty VP8 is cheapest — the WebRTC stack offers it natively,
so unlike HEVC it needs no codec-registry patch. By **muxer** difficulty the
order inverts: VP9 is the only one of the three with no container caveat and no
configuration to carry, VP8 owns the container problem, and AV1 is hard at both
ends at once.

> **AV1's muxer difficulty turned out to be one-third real.** Two of the three
> routes are genuinely blocked; the third needed no work at all (§26c). The
> ordering above still held for the right reason — AV1 last, with its muxer
> question answered rather than discovered — but the answer it got the first
> time was wrong, and the row shipped refused for a phase because of it.

> **The VP9 row's one surprise: it is not the cheap negotiation VP8 was.**
> "The VPx codecs are aiortc-native" is false — aiortc ships **VP8 and H.264,
> and nothing else**. VP9 needs the same registry append H.265 does, verified
> against the live table rather than inferred from VP8. The two registrars are
> now one generic `register_video_codec`, because two near-identical copies is
> how the second stops matching the first, and `register_offer_codecs` is
> driven by `WHEP_CODECS` itself so a codec cannot be added to the offer list
> and left unregistered. What VP9 *is* cheap at is everything downstream: no
> container caveat, no configuration, no refusal path.
>
> Registering a second codec also moved H.265's payload type from 103 to 105,
> which a test had pinned two lines below a docstring saying not to pin it.
> Allocation order is not a stable fact.

VP8 goes first regardless, because it exercises the WHEP-with-audio harness on
a codec that needs no patching, and the container-refusal policy it forces is
shared by everything after it. VP9 follows as the trivial row. AV1 last, with
its muxer question already answered rather than discovered.

### 26e. The front door — a depacketizer is not reachability

A new codec is not usable when its depacketizer passes. It is usable when
something can *select* it, and selection lives in tables the codec's own tests
never touch:

| Table | Missing it costs |
|---|---|
| `SDP_TO_PYAV` | `clip`/`snap` over RTSP return `unknown_codec`. `validate` still passes — it only needs packets to arrive — so the two disagree, and the codec looks half-working rather than unrouted. Also gates WHEP: `_negotiated_codecs` filters the answer through this same table |
| `WHEP_CODECS` | The codec never enters the offer. A server that speaks only it has no intersection and rejects the POST outright — the failure is `whep_post_400`, which names the HTTP status and not the cause |
| `detect_codec_from_rtp` | `rtp://` cannot resolve the codec at all; there is no SDP to fall back on |
| `CONTAINERS_BY_CODEC` | `clip` refuses every container, including under `--auto`, because an absent row is indistinguishable from "no container can carry this" |
| `DECODER_NAMES` | Only when the codec's decoder answers to a different name — AV1 alone so far. `snap` fails on every stream with `avcodec_send_packet()`, an error naming a function rather than a cause |

VP8 shipped its depacketizer with the first three unset, and every VP8 test
was green throughout. Three of them are now covered by guards rather than
memory: `test_every_video_codec_is_reachable_from_an_sdp_name` fails for any
video codec absent from `SDP_TO_PYAV`,
`test_every_muxable_video_codec_has_a_container_row` does the same for
`CONTAINERS_BY_CODEC`, and the WHEP offer tests assert membership rather than
a fixed list.

There is a **fifth** door that is not a table, and it caught VP8 too: the
muxer route. `_ELEMENTARY_FORMAT` drives `add_stream_from_template`, and libav
ships **no raw VP8 or VP9 demuxer** — IVF is a container with its own file and
per-frame headers, not the bare frames RFC 7741 carries — so there is nothing
to build a template from. Both take the `add_stream` fallback, which is safe
for them and for no other reason than that neither carries out-of-band
configuration. §26a asserted that; it is now demonstrated by read-back, on the
Opus precedent that a codec can pass this path by coincidence.

### 26f. The two test surfaces cover different halves, and each hides the other's

Worth recording because the VP8 row demonstrated it twice in one sitting.

**ffmpeg's VP8 packetizer emits exactly one descriptor shape** — `X=1`, `I`
set, 15-bit PictureID, on 153 of 153 packets sampled. Deleting the entire
`L` (TL0PICIDX) branch from `_descriptor_length` leaves the whole real-wire
file green, and fails two hermetic tests. So the integration suite proves the
*foreign packetizer* and the front doors; it does not prove descriptor
breadth, and a green run there must not be read as though it did.

**VP9 is the same story with a different shape.** ffmpeg emits a *one-byte*
descriptor carrying only `B`/`E` — no I, P, L, F or V — so the PictureID,
layer-index, flexible-mode and scalability-structure branches are all
unexercised on the wire. Between VP8 and VP9 the two senders happen to cover
opposite ends of the range (widest and narrowest) and nothing in between, and
in neither case does the wire reach the temporal-scalability fields. Those are
hermetic-only, oracle-backed where the format allows it.

Also measured, and a fixture trap rather than a depackr one: **ffmpeg refuses
to packetize VP9 into RTP without `-strict experimental`**, exiting having
written nothing. A publisher that produces no packets looks exactly like a
receiver that reads none. AV1 has the same gate, for the same reason.

**Two separate AV1-publish traps both present as `400 Bad Request`**, and
they need distinguishing because the fix for one does nothing for the other.

*Check the ffmpeg version first.* **AV1 into RTSP needs ffmpeg 7.0 or later**
(RFC 9134 payload support). A 6.x ffmpeg cannot publish AV1 at all, whatever
the server config — and it says `400`, not "unsupported", so it reads as a
server problem. This is the one that blocked a second box from re-running the
AV1 wire tests; no amount of config work would have helped.

*Then check the server config.* Publishing AV1 to a MediaMTX started with
**no config file** also answers `400`, with nothing in the server log to say
why, even on an ffmpeg new enough to do it. The same publish against *any*
explicit config — including one that sets nothing relevant — succeeds.
Reproduced deterministically: four 400s on the bundled default, zero with a
config file.

```
ffmpeg -version | head -1        # must be >= 7.0 for AV1-into-RTSP
mediamtx /path/to/any.yml        # NOT bare `mediamtx`
ffmpeg -re -f lavfi -i "testsrc2=size=320x240:rate=15" \
  -c:v libsvtav1 -preset 10 -g 15 -b:v 400k -pix_fmt yuv420p \
  -strict experimental -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/av1
```

Verified working on ffmpeg 8.1.2 / SVT-AV1 4.x; the 400 was reproduced on
6.1.6. The integration harness always writes a config (`_CONFIG` in
`tests/integration/conftest.py`), which is why it never hit this.

**AV1 inverts the pattern, and then supplies a sharper example of it.** Its
packetizer is the broadest of the three: all four `Z`/`Y` combinations, `W` of
1 and 2, `N` on keyframes — so the fragmentation-continuation path genuinely
is exercised on the wire, unlike either VPx row. `W=0` and `W=3` remain
hermetic-only.

But the AV1 bug that cost the most to find is invisible to every one of those
real-wire tests. Remove the synthesized temporal delimiter and the whole
integration file stays green, while five hermetic tests fail. The reason is a
distinction worth keeping: **a decoder fed temporal units one at a time
tolerates missing delimiters; a demuxer handed the concatenation does not.**
`snap` only ever exercises the first. So "it decodes" and "it is a bitstream"
are different claims, and only the hermetic round trip against libsvtav1 makes
the second one.

Reopening AV1 clip made that gap *reachable* from the integration side —
and it still is not *closed*. With clip working, deleting the delimiter
failed one `.webm` run and then passed two full runs. Whether libav objects
depends on what else it can resynchronize on, which varies per encode, so
the catch is a coincidence of stream content rather than a guard. Named
rather than counted: the hermetic suite is still the only place this fails
deterministically.

The converse held for the front doors themselves: every hermetic VP8 test
passed while `SDP_TO_PYAV`, `WHEP_CODECS` and `CONTAINERS_BY_CODEC` were all
unset, because none of them is reachable from a depacketizer test.

Neither surface is the safety net for the other. Both get written
deliberately, and where one structurally cannot reach something, that is
stated in the file rather than left implied by a passing run.

### 26g. The sniffer, deliberately shut

The sniffer is **not** guarded, because VP8 arguably should not be in it. Its
descriptor byte 0 carries no forbidden-zero bit, no type field and three
reserved bits, so there is nothing in it to key on: a minimal
`X=0, S=1, PID=0` descriptor is just `0x10`.

The collision is worse than "hard to identify", and it was checked rather than
predicted. A real libvpx keyframe payload begins `1013009d 012a…`, and
`detect_codec_from_rtp` **already returns `mjpeg` for it today**. Not H.264 —
NAL type 16 is not in that arm's accepted set — but the RFC 2435 arm's
heuristic (plausible dimensions and quality byte) matches those bytes. So
`rtp://` VP8 is not merely unresolvable; it is actively misidentified, and
adding a VP8 arm after the existing ones would not fix that, because MJPEG
claims the packet first.

Doing this properly means reordering or tightening the MJPEG heuristic, which
risks a codec that currently works to serve one that has no signaling — the
wrong trade to make casually. So it stays an open decision, and `rtp://` VP8
is documented as unsupported rather than quietly wrong. Both SDP-bearing
transports (RTSP, WHEP) resolve VP8 correctly and neither goes near the
sniffer, so this blocks nothing in the row.

## Steps to add a transport (post-Phase 0)

1. Create `src/depackr/transports/<name>.py` with the session/handshake — the
   genuinely new code — and a `validate_<name>_stream(url, ...) -> StreamValidation`.
2. Adapt that transport's bytes into packets with the appropriate source
   (`interleaved_source` for a `$`-framed TCP stream, `datagram_source` for
   anything packet-shaped). Do not reimplement ordering or loss accounting.
3. Feed the source to `iter_access_units` and, for snapshots, to
   `codec/capture.py`. Reuse `net/sdp.py` for negotiation.
4. Add a `<Name>Detail` dataclass in `_result.py` and hang it off
   `StreamValidation`.
5. Export from `transports/__init__.py` and the top-level `__init__.py`, then
   register one dict entry per dispatch table in `__init__.py`.

The transport-qualified name (`validate_whep_stream`) is a **sibling** of
`validate_rtsp_stream`, not a rename — which is exactly why the API was
transport-qualified from day one.

## Phase order

| Phase | Scope |
|---|---|
| **0** | `RtpPacket` + sources + loss contract + `AccessUnit` / `iter_access_units`; `StreamValidation` split; `split_nalus` O(n²) fix; MediaMTX harness |
| **1** | RTP-direct (`rtp://`) — the transport that stresses reorder / loss / SSRC demux and proves the model |
| **2** | `clip` — Annex-B → PyAV **stream copy** (remux, no re-encode), MJPEG multi-frame |
| **3** | WHEP (`whep://`) — **done.** aiortc for ICE/DTLS/SRTP only, tap `RTCDtlsTransport._handle_rtp_data` for decrypted RTP, our core depacketizes. H.264 + H.265, the latter via a codec-registry patch |
| **4** | **Audio on clips** — G.711 / G.726 / AAC / Opus depacketizers, multi-track mux with a copy→transcode→drop ladder, A/V sync. Opt-in; `snap` stays video-only. See §17–25 |
| **5** | **VP8 / VP9 / AV1** — *done*. Three full rows: depacketize, snap and clip for all three, over RTSP and WHEP. AV1 clip shipped refused for one phase on a wrong premise and was reopened; see the correction in §26c |
