# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""The ``[capture]`` extra's precondition check.

Everything under ``codec/`` that decodes or muxes needs PyAV, and PyAV is
optional — ``import depackr`` must stay pure-stdlib. That makes the dependency
a *runtime* precondition, and runtime preconditions are worth checking at the
door rather than discovering three call frames deep.

Two failure modes, both previously silent in their own way:

**Absent.** ``import av`` raised ``ModuleNotFoundError: No module named 'av'``,
naming a package the user never asked for and offering no route to fixing it.
The extra is the thing they installed or didn't.

**Too old.** This is the one that cost real time. ``av==10`` imports, satisfies
every call site, and then dies inside the muxer with ``ValueError: Can only set
extradata for decoders`` — an error about encoder contexts, raised from
``_mux``, that looks exactly like a depacketizer bug. The restriction was
lifted in a later PyAV, which is why ``pyproject.toml`` declares ``av>=11``;
nothing enforced it, so an out-of-spec interpreter turned a working clip path
into a wall of identical, misleading failures. Checking the floor converts that
into one sentence naming both versions.

The guard deliberately does *not* fail on a version string it cannot parse. It
exists to remove phantom failures, and refusing to run because a distribution
labeled itself unusually would be a new one.

Keep the messages short. The transports funnel unexpected exceptions into a
result field truncated to 120 characters, so a message that runs long loses its
tail — which is where the install command is. ``test_capture_deps.py`` asserts
the fit rather than leaving it to whoever rewords this next.
"""
from __future__ import annotations

#: Minimum PyAV. Must equal the ``av>=`` floor in ``pyproject.toml``'s
#: ``[capture]`` extra — ``tests/test_capture_deps.py`` asserts they agree, so
#: this is one value written twice rather than two values free to drift.
AV_MIN_VERSION = "11"

_INSTALL_HINT = "pip install 'depackr[capture]'"


def _numeric_prefix(version: str) -> tuple[int, ...]:
    """Leading all-numeric dot components of a version string.

    ``"14.0.0rc1"`` → ``(14, 0)``; ``"unreleased"`` → ``()``. Enough to order
    release versions without taking a dependency on ``packaging`` just to
    compare two integers.

    The rule is per *component*, which has a consequence worth being explicit
    about: a suffix is only tolerated once a dot has already yielded a number.
    ``"10rc1"`` has no all-numeric leading component, so it reads as ``()`` and
    :func:`_below` will not call it too old — an out-of-spec pre-release would
    pass the guard. That follows from refusing to block on strings we cannot
    read, and PyAV tags releases ``X.Y.Z``, so the exposure is theoretical.
    Pinned in the test table rather than left for someone to rediscover.
    """
    parts: list[int] = []
    for component in version.split("."):
        if not component.isdigit():
            break
        parts.append(int(component))
    return tuple(parts)


def _below(found: str, floor: str) -> bool:
    """Whether ``found`` orders below ``floor``. Unreadable ``found`` is not."""
    found_parts = _numeric_prefix(found)
    if not found_parts:
        return False
    return found_parts < _numeric_prefix(floor)


def require_capture(*, pillow: bool = False) -> None:
    """Assert the ``[capture]`` extra is present and in spec.

    Args:
        pillow: Also require Pillow. Only the decode path (``snap``) needs it;
            ``clip`` remuxes without ever decoding a frame, and demanding a
            dependency it does not use would manufacture the exact class of
            phantom failure this module exists to prevent.

    Raises:
        RuntimeError: The extra is missing, or PyAV is older than
            :data:`AV_MIN_VERSION`. Deliberately not ``ImportError`` — callers
            already treat import failure as "optional feature absent", and this
            is a hard stop that should reach the user intact.
    """
    try:
        import av
    except ImportError as e:
        raise RuntimeError(
            f"depackr capture requires the [capture] extra: {_INSTALL_HINT}"
        ) from e

    found = getattr(av, "__version__", "")
    if _below(found, AV_MIN_VERSION):
        raise RuntimeError(
            f"depackr capture needs av>={AV_MIN_VERSION}, found av {found}; "
            f"it fails late in the muxer. pip install -U 'depackr[capture]'"
        )

    if pillow:
        try:
            import PIL  # noqa: F401
        except ImportError as e:
            raise RuntimeError(
                f"depackr snapshots require the [capture] extra: {_INSTALL_HINT}"
            ) from e
