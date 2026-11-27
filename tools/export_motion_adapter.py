"""Run the MotionAdapter weight exporter from a source checkout."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from footanchor.export import main

    raise SystemExit(main())
