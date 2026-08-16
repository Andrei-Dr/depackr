"""Architectural guardrail: the transport-agnostic core must not depend on
transports. This is what keeps adding transport #2 a clean addition rather than
a refactor — nothing under depacketize/codec/net may import
depackr.transports.
"""
from __future__ import annotations

import ast
import pathlib

import depackr

_SRC = pathlib.Path(depackr.__file__).parent
_SHARED_LAYERS = ["depacketize", "codec", "net"]


def _py_files(layer: str):
    return (_SRC / layer).rglob("*.py")


def _imports_transports(path: pathlib.Path) -> bool:
    """True if the module has a real (AST-level) import of depackr.transports.

    Uses the AST so a mention of 'transports' in a docstring/comment doesn't
    trip the guard — only actual import statements count.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            # absolute: depackr.transports...  |  relative: from ..transports import ...
            if mod.startswith("depackr.transports") or mod == "transports" or mod.endswith(".transports"):
                return True
            if node.level and mod.split(".")[0] == "transports":
                return True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("depackr.transports"):
                    return True
    return False


def test_shared_layers_do_not_import_transports():
    offenders = [
        str(path.relative_to(_SRC))
        for layer in _SHARED_LAYERS
        for path in _py_files(layer)
        if _imports_transports(path)
    ]
    assert not offenders, (
        "shared layers must not import depackr.transports (breaks the "
        f"multi-transport invariant): {offenders}"
    )


def test_importing_depackr_does_not_pull_pyav():
    """`import depackr` (full public API) must not import PyAV/Pillow.

    Run in a clean subprocess so a capture test having imported `av` earlier in
    this process can't mask a regression. If any module hoists `import av` to
    top-level, this fails.
    """
    import subprocess
    import sys

    code = (
        "import sys, depackr; "
        "assert 'av' not in sys.modules, 'importing depackr pulled PyAV'; "
        "assert 'PIL' not in sys.modules, 'importing depackr pulled Pillow'; "
        "assert 'aiortc' not in sys.modules, 'importing depackr pulled aiortc'; "
        "print('ok')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
