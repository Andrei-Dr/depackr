# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrei-Dr
"""`python -m depackr` entrypoint."""
from __future__ import annotations

import sys

from .cli.main import main

if __name__ == "__main__":
    sys.exit(main())
