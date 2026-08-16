# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Getting frames off a flaky camera — the part ``snap`` and ``clip`` share.

Both need the same thing: keep reading until there is something usable, while
recognizing the several ways a camera can fail to deliver. Only the definition
of "usable" differs — ``snap`` wants one decodable keyframe, ``clip`` wants that
plus a span of media time. Everything else is identical, and it is not obvious
logic: it accumulated from real failure modes.

Keeping it in one place is deliberate. ``clip`` originally grew its own
collection loop on the reasoning that a duration goal is a different workload
from a keyframe hunt. The duration goal *is* different; the need to reliably
catch a keyframe off an awkward stream is not, and re-deriving the second while
varying the first left clip a generation behind on robustness — it lacked every
mechanism below. A stream ``snap`` can snapshot, ``clip`` must be able to clip.

The mechanisms, each earned:

* **Expanding retry windows.** A long GOP means the next keyframe can be
  seconds away; one fixed window that happens to land mid-GOP gives up on a
  perfectly good stream.
* **Mid-IDR bonus.** Joining mid-keyframe leaves orphaned fragments and no
  complete unit. If the source is still sending, one extra window catches the
  next one. A source that has gone silent gets no bonus, because waiting longer
  cannot help.
* **Early stop, gated on ``is_satisfied``.** A window may end at the first
  lull only when there is nothing left to collect. Deriving the permission
  from anything *other* than the caller's stop condition is how this went
  wrong: it read ``have_keyframe``, which is snap's condition spelled out, and
  clip — for which a keyframe is a beginning, not an end — cut its own windows
  short on a bursty source and returned a file shorter than the caller asked
  for, with no error.
* **Strict window.** A second brake on the above: once the depacketizer
  reports a fragment still in flight, early stop is refused outright rather
  than truncating the very unit being waited for.
* **Low-bandwidth bail.** A source that has started a keyframe but is trickling
  bytes will not finish it within any remaining window. Bailing early with wire
  diagnostics beats burning the whole retry budget to fail anyway.

**The invariant: snap and clip differ ONLY in ``is_satisfied``.**

Special-casing one caller anywhere else — a different budget, a separately
derived parameter, an extra branch keyed on which mode is running — is the bug,
not a feature. That is not a style preference; it is the specific way this
module has already failed. After the two loops were merged here they went on
diverging through argument values instead: clip passed a keyframe-hunting
budget derived from the clip length, giving it half the patience of snap, so
long-GOP streams that snap captured happily were abandoned. Nothing caught it,
because merging the loop only removed the *duplicated code*, not the
duplicated decision-making.

``tests/test_capture_parity.py`` now enforces this: every awkward stream shape
runs through both entry points and both must capture. A future divergence fails
there rather than downstream.

Corollary for anything added later: a new capture mode goes through this
function. A comment explaining why some path is special enough to need its own
loop is the smell — that comment has been written twice in this codebase and
was wrong both times.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..depacketize.access import AccessUnit
from ..depacketize.codecs import iter_access_units
from ..depacketize.stats import DepackStats

# A keyframe that loss touched decodes to a smear rather than failing, which is
# worse than not having one — so it does not count as satisfying anything.
_MIN_USEFUL_BYTES = 100

# Below this, a source that has begun a keyframe is trickling too slowly to
# finish one in any remaining window.
_LOW_BANDWIDTH_BYTES = 40_000


@dataclass
class Collected:
    """Outcome of a collection run."""

    units: list[AccessUnit] = field(default_factory=list)
    stats: DepackStats = field(default_factory=DepackStats)
    rtp_bytes: int = 0
    satisfied: bool = False
    #: ``None`` when satisfied, otherwise why it stopped: ``no_rtp_data``,
    #: ``depacketize_too_small``, ``low_bandwidth`` or ``not_satisfied``.
    reason: str | None = None


def has_usable_keyframe(units: list[AccessUnit]) -> bool:
    """A keyframe that is both present and undamaged by loss."""
    return any(u.keyframe and u.complete for u in units)


def collect_access_units(
    collector,
    codec_format: str,
    *,
    is_satisfied: Callable[[list[AccessUnit]], bool],
    read_timeout: float = 4.0,
    sprop_max_don_diff: int = 0,
    max_windows: int = 3,
) -> Collected:
    """Pump a collector until ``is_satisfied`` or the retry budget runs out.

    Args:
        collector: Packet collector bound to a live source, pumped in place.
        codec_format: PyAV codec name.
        is_satisfied: Given the access units gathered so far, whether to stop.
            ``snap`` passes :func:`has_usable_keyframe`; ``clip`` adds a media
            duration check on top of it.
        read_timeout: Base window length; later attempts scale up from it.
        sprop_max_don_diff: HEVC DON-ordering parameter (RFC 7798 §7.1).
        max_windows: Attempts before giving up, excluding the mid-IDR bonus.

    Returns:
        :class:`Collected`. Generators are drained inside each attempt, so
        nothing outlives the read.
    """
    windows = [read_timeout * (1.6 ** i) for i in range(max_windows)]
    strict_window = False
    bonus_used = False
    satisfied = False
    out = Collected(reason="no_rtp_data")

    attempt = 0
    while attempt < len(windows):
        # Early-stop-on-silence ends a window the moment the source goes quiet.
        # It is only ever safe once there is nothing left to collect, so the
        # permission is derived from ``is_satisfied`` — the caller's actual stop
        # condition — and from nothing else.
        #
        # This used to read ``have_keyframe``, which is snap's stop condition
        # written out longhand. Clip inherited it and was wrong: a keyframe is
        # where a clip *starts*, and it still owes the caller a span of media
        # time. So clip told the collector it could stop at the next lull while
        # still short, and a bursty low-bitrate source lost every frame after
        # the gap — silently, as a shorter file rather than a failure. Deriving
        # from ``is_satisfied`` makes the rule correct for both modes by
        # construction instead of by coincidence, and keeps the difference
        # between the two modes where the invariant says it lives.
        #
        # A bursty source before its first keyframe must not trip this either:
        # an inter-burst gap, or a slow start that yields no access unit for
        # seconds, would abandon a stream a patient reader captures fine. That
        # follows from the same rule — unsatisfied means keep reading.
        allow_early = satisfied and not strict_window
        collector.collect(windows[attempt], allow_early_stop=allow_early)
        out.rtp_bytes = collector.bytes_read
        arrived_this_round = collector.bytes_last_round

        if out.rtp_bytes == 0:
            out.reason = "no_rtp_data"
            attempt += 1
            continue

        stats = DepackStats()
        units = list(iter_access_units(collector.packets(stats), codec_format,
                                       stats, sprop_max_don_diff=sprop_max_don_diff))
        out.units, out.stats = units, stats
        satisfied = is_satisfied(units)

        if sum(len(u.data) for u in units) < _MIN_USEFUL_BYTES:
            out.reason = "depacketize_too_small"
            # A fragment is still in flight, so the sender's burst ends
            # mid-unit; stop letting silence cut the window short.
            if stats.incomplete_fu > 0:
                strict_window = True
                if attempt == 0 and out.rtp_bytes < _LOW_BANDWIDTH_BYTES:
                    out.reason = "low_bandwidth"
                    return out
        elif satisfied:
            out.satisfied, out.reason = True, None
            return out
        else:
            out.reason = "not_satisfied"

        attempt += 1
        if attempt >= len(windows) and not bonus_used and arrived_this_round > 0:
            # Still sending, still nothing usable — we most likely joined
            # mid-keyframe. One more window catches the next one. A source that
            # has gone quiet gets nothing, because more waiting cannot help.
            if stats.orphaned_fragments > 0 or stats.incomplete_fu > 0 \
                    or not has_usable_keyframe(units):
                bonus_used = True
                windows.append(read_timeout * 4)

    return out
