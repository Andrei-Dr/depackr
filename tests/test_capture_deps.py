"""The capture extra's dependency guard.

An out-of-spec PyAV is not a hypothetical. ``av==10`` imports fine, satisfies
every ``import av`` in this package, and then fails deep inside the muxer with
``ValueError: Can only set extradata for decoders`` — a message that reads like
a depackr bug and sends the reader into ``_mux``. The encoder-context
restriction that produces it was lifted upstream; the only defect on our side
was importing a version we never claimed to support and letting it fail late.

So the guard has two jobs, and they are different failure modes:

* **absent** — say which extra installs it, rather than a bare ``ImportError``
  naming a package the user never asked for;
* **present but below the floor** — fail immediately, at the entry to capture,
  naming the version found. Failing early is the whole point: the late failure
  is what was misleading.

The floor lives in exactly one place. ``test_floor_matches_pyproject`` is what
keeps it there.
"""
from __future__ import annotations

import pathlib
import sys
import tomllib

import pytest

from depackr.codec import _deps


def test_current_environment_satisfies_the_guard():
    """Non-vacuity: the dev environment is in spec, so the guard must pass.

    Without this the other tests are satisfied by a function that raises
    unconditionally.
    """
    pytest.importorskip("av")
    pytest.importorskip("PIL")
    _deps.require_capture(pillow=True)


def test_missing_av_names_the_extra(monkeypatch):
    """A bare ImportError names 'av', which the user never installed by name."""
    monkeypatch.setitem(sys.modules, "av", None)   # makes `import av` raise
    with pytest.raises(RuntimeError) as exc:
        _deps.require_capture()
    assert "depackr[capture]" in str(exc.value)


def test_missing_pillow_names_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(RuntimeError) as exc:
        _deps.require_capture(pillow=True)
    assert "depackr[capture]" in str(exc.value)


def test_clip_does_not_require_pillow(monkeypatch):
    """clip remuxes and never decodes, so Pillow is not its dependency.

    Demanding it anyway would manufacture exactly the kind of phantom failure
    this module exists to prevent.
    """
    pytest.importorskip("av")
    monkeypatch.setitem(sys.modules, "PIL", None)
    _deps.require_capture()


def test_old_av_fails_loudly_and_names_both_versions(monkeypatch):
    av = pytest.importorskip("av")
    monkeypatch.setattr(av, "__version__", "10.0.0", raising=False)
    with pytest.raises(RuntimeError) as exc:
        _deps.require_capture()
    message = str(exc.value)
    assert _deps.AV_MIN_VERSION in message, "must say what is required"
    assert "10.0.0" in message, "must say what was found"


def test_unparseable_av_version_is_not_treated_as_too_old(monkeypatch):
    """A version string we cannot read is not evidence of anything.

    Blocking on it would turn a packaging oddity into an outage; the guard
    exists to remove phantom failures, not to add a new source of them.
    """
    av = pytest.importorskip("av")
    monkeypatch.setattr(av, "__version__", "unreleased", raising=False)
    _deps.require_capture()


@pytest.mark.parametrize(("found", "floor", "too_old"), [
    ("10.0.0", "11", True),
    ("11.0.0", "11", False),
    ("18.0.0", "11", False),
    ("9.2.0", "11", True),      # lexical comparison would call this newer
    ("11.0.0", "11.1", True),   # a point-release floor still orders correctly
    ("11.1.0", "11.1", False),
    ("14.0.0rc1", "11", False),  # trailing junk on a readable major
    # Known and accepted limitation, pinned so it is a decision rather than a
    # surprise: the suffix is only tolerated once a dot has yielded a number,
    # so a bare pre-release has no readable component at all and is therefore
    # not blocked. PyAV tags releases X.Y.Z, so this is theoretical.
    ("10rc1", "11", False),
])
def test_version_ordering(found, floor, too_old):
    assert _deps._below(found, floor) is too_old


def test_floor_matches_pyproject():
    """One floor, two places it is written down — keep them equal.

    A drifted floor is worse than none: the guard would bless a version the
    package declares unsupported, or reject one it declares fine.
    """
    root = pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not root.exists():         # installed from a wheel, nothing to compare
        pytest.skip("no pyproject.toml (not a source checkout)")
    meta = tomllib.loads(root.read_text(encoding="utf-8"))
    capture = meta["project"]["optional-dependencies"]["capture"]
    declared = [r for r in capture if r.replace(" ", "").startswith("av>=")]
    assert len(declared) == 1, f"expected one av requirement, got {declared}"
    floor = declared[0].replace(" ", "").split(">=", 1)[1]
    assert floor == _deps.AV_MIN_VERSION, (
        f"pyproject declares av>={floor} but _deps.AV_MIN_VERSION is "
        f"{_deps.AV_MIN_VERSION} — the guard and the package disagree"
    )


def test_messages_survive_the_transport_truncation(monkeypatch):
    """The transports put ``str(e)[:120]`` in the result's error field.

    A message longer than that loses its tail, and the tail is the install
    command — the only actionable part. Found by counting: the first draft came
    to 121 characters and shipped ``pip install -`` to the user.
    """
    from depackr.transports import rtp as rtp_transport

    source = pathlib.Path(rtp_transport.__file__).read_text(encoding="utf-8")
    assert "str(e)[:120]" in source, (
        "the truncation width moved; update this test and re-check the messages"
    )

    av = pytest.importorskip("av")
    monkeypatch.setattr(av, "__version__", "10.0.0", raising=False)
    for kwargs in ({}, {"pillow": True}):
        with pytest.raises(RuntimeError) as exc:
            _deps.require_capture(**kwargs)
        assert len(str(exc.value)) <= 120, str(exc.value)

    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(RuntimeError) as exc:
        _deps.require_capture()
    assert len(str(exc.value)) <= 120, str(exc.value)


class _ExplodingCollector:
    """Any use at all is a failure — the guard must fire before the wire."""

    bytes_read = 0
    bytes_last_round = 0

    def collect(self, window, *, allow_early_stop):
        raise AssertionError("read the wire before checking the dependency")

    def packets(self, stats):
        raise AssertionError("depacketized before checking the dependency")


@pytest.mark.parametrize("entry", ["snap", "clip"])
def test_entry_points_check_before_reading_the_wire(entry, monkeypatch, tmp_path):
    """The guard is wired in, and wired in *first*.

    Both halves matter. A guard nothing calls is dead code — this package has
    shipped one before. And a guard called after the collection loop would make
    the user wait out the whole retry budget to be told their PyAV is too old.
    """
    av = pytest.importorskip("av")
    monkeypatch.setattr(av, "__version__", "10.0.0", raising=False)

    from depackr.codec.capture import capture_frame
    from depackr.codec.clip import capture_clip

    with pytest.raises(RuntimeError, match="av>="):
        if entry == "snap":
            capture_frame(_ExplodingCollector(), "h264")
        else:
            capture_clip(_ExplodingCollector(), "h264", str(tmp_path / "c.mp4"))


def test_deps_module_does_not_import_av_at_module_level():
    """The pure-stdlib-core invariant, at the one module whose job is PyAV.

    ``tests/test_layering.py`` proves ``import depackr`` stays clean; this
    proves the guard itself is importable without the extra, which is what lets
    it produce a friendly message instead of an ImportError.
    """
    import ast
    tree = ast.parse(pathlib.Path(_deps.__file__).read_text(encoding="utf-8"))
    top_level = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [a.name for n in top_level if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in top_level if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n.split(".")[0] in {"av", "PIL"}], names
