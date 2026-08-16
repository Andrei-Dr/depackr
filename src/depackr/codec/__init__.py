# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""Frame capture / decode (optional [capture] extra: PyAV + Pillow).

``CaptureResult`` is import-safe without PyAV; ``capture_frame`` imports PyAV/PIL
lazily and only raises if actually called without the extra installed.
"""
from __future__ import annotations

from .capture import CaptureResult, capture_frame

__all__ = ["CaptureResult", "capture_frame"]
