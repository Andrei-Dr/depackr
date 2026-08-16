# Security Policy

## Reporting a vulnerability

Please report security issues through
[GitHub's private vulnerability reporting](https://github.com/Andrei-Dr/depackr/security/advisories/new)
rather than a public issue.

Include the RTP or RTSP wire shape that triggers it — a `depackr probe` dump, a
packet capture, or a synthetic reproducer is ideal. Passwords are redacted in
probe output, so it is safe to attach.

This is a single-maintainer project. Expect an initial response within a week.

## Threat model

`depackr` parses bytes off a network socket that it does not control: RTSP
responses, SDP, RTP and RTCP packets, and the payload formats of eleven codecs.
**All of it is untrusted input**, and it is parsed in the same process as the
caller. That is the attack surface worth reporting against:

- Crashes, hangs, or unbounded memory growth on malformed RTP, RTCP, or SDP.
  Fragment reassembly is capped (`MAX_FU_BYTES`) precisely because a hostile
  sender would otherwise drive it — a way around that cap is a real finding.
- Anything that escapes the parser: a path written outside the requested output
  file, a URL that reaches an unintended host, credentials appearing in output
  or logs.
- Depacketizer output that a downstream muxer or decoder can be steered by
  beyond what the input format permits.

Out of scope: the behavior of PyAV, FFmpeg, or aiortc themselves (report those
upstream); resource use proportional to a legitimately large stream; and a
malicious *caller* — `depackr` trusts the code that invokes it.

## Supported versions

Pre-1.0. Fixes land on `main` and in the next release; there are no maintained
release branches.
