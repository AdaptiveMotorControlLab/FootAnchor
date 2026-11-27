#!/usr/bin/env python3
"""Run the EMDB-2 evaluator from a source checkout."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from footanchor.evaluation.evaluate_emdb2 import main


if __name__ == "__main__":
    main()
