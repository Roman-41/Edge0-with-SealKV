#!/usr/bin/env python3
"""Build and run the SealKV unit tests on an NVIDIA GeForce RTX 4080 (SM-89).

This is the RTX 4080 entry point of tools/run_sealkv_rtx_tests.py.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().with_name("run_sealkv_rtx_tests.py")


if __name__ == "__main__":
    sys.argv = [
        str(SCRIPT),
        "--require-name",
        "4080",
        "--report",
        "sealkv_rtx4080_report.txt",
        *sys.argv[1:],
    ]
    runpy.run_path(str(SCRIPT), run_name="__main__")
