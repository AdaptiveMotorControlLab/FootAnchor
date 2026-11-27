"""Locate external checkpoints and body models."""

import os
from pathlib import Path


def checkout_root() -> Path | None:
    root = Path(__file__).resolve().parents[1]
    return root if (root / "demo/run_demo.py").is_file() else None


def default_assets_root() -> Path:
    configured = os.environ.get("FOOTANCHOR_ASSETS")
    if configured:
        return Path(configured).expanduser().resolve()
    return checkout_root() or Path.cwd()
