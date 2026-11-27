"""Source-checkout imports for opening a finished demo run."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from footanchor.viewer.world import DemoRun, load_run

__all__ = ["DemoRun", "load_run"]
