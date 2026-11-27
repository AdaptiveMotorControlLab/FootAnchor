"""Command-line entry point for MotionAdapter training."""

import argparse
from pathlib import Path

from ..assets import default_assets_root


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets"), help="prepared datasets directory")
    parser.add_argument("--assets-root", type=Path, default=None, help="directory containing data/smpl and training assets")
    parser.add_argument("--hmr-init", type=Path, help="HMR2.0b checkpoint used to initialize the backbone and SMPL head")
    parser.add_argument("--run-dir", type=Path, help="new output directory (default: a timestamped folder under training/runs)")
    parser.add_argument("--resume", type=Path, help="restore a full checkpoint written by the training command")
    parser.add_argument("--seed", type=int, help="model and data seed (default: 0)")
    parser.add_argument("--max-steps", type=int, help="total optimizer steps (default: 60000)")
    parser.add_argument("--batch-size", type=int, help="training windows per batch (default: 6)")
    parser.add_argument("--workers", type=int, help="data loading workers (default: 8)")
    parser.add_argument("--validation-windows", type=int, help="first valid 3DPW test windows to evaluate (default: 300)")
    parser.add_argument("--skip-initial-validation", action="store_true", help="omit the validation pass before the first update")
    args = parser.parse_args(argv)
    args.assets_root = default_assets_root() if args.assets_root is None else args.assets_root

    from .trainer import train

    train(args, argv)
    return 0
