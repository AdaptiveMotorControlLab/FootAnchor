#!/usr/bin/env python3
"""Estimate the world motion of one person from a video."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from footanchor.online import main


if __name__ == "__main__":
    raise SystemExit(main())
