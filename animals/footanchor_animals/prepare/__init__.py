"""Steps that prepare the per-sequence DigiDogs inputs for evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path


def add_sequence_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="extracted DigiDogs release, with <date>/<sequence>/ folders")
    parser.add_argument("--sequences", nargs="+", metavar="ID",
                        help="five-digit sequence IDs such as 00109 (default: every sequence in the dataset)")


def selected_sequences(args) -> list[str]:
    if args.sequences:
        return [sequence.removeprefix("dd") for sequence in args.sequences]
    return sorted({path.name for path in args.dataset_root.glob("*/[0-9][0-9][0-9][0-9][0-9]") if path.is_dir()})
