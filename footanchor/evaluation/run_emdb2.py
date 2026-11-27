"""Run the calibrated FootAnchor pipeline on raw EMDB-2 frames, then score the predictions."""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..online import _resolve_paths, add_inference_options, run_frames
from .evaluate_emdb2 import main as evaluate_saved

if TYPE_CHECKING:
    import numpy as np


@dataclass(frozen=True)
class SequenceInput:
    name: str
    annotation: Path
    frames: list[Path]
    intrinsics: np.ndarray
    boxes: np.ndarray
    valid_frames: int


def load_sequence(name, annotation_path, max_frames, start_frame) -> SequenceInput:
    import numpy as np

    with annotation_path.open("rb") as handle:
        annotation = pickle.load(handle)
    frames = sorted((annotation_path.parent / "images").glob("*.jpg"))
    count = int(annotation["n_frames"])
    if not count or len(frames) != count:
        raise ValueError(f"{name}: expected {count} JPEG frames in {annotation_path.parent / 'images'}, "
                         f"found {len(frames)}")
    intrinsics = np.asarray(annotation["camera"]["intrinsics"], dtype=np.float64)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all() or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0:
        raise ValueError(f"{name}: expected a finite 3x3 native camera matrix with positive focal lengths")
    boxes = np.asarray(annotation["bboxes"]["bboxes"], dtype=np.float32)
    if boxes.shape != (count, 4) or not np.isfinite(boxes).all():
        raise ValueError(f"{name}: expected {count} finite annotation boxes")
    if max_frames is not None:
        frames = frames[:max_frames]
    mask = np.asarray(annotation["good_frames_mask"], dtype=bool)
    if mask.shape != (count,):
        raise ValueError(f"{name}: expected {count} ground-truth frame validity flags")
    return SequenceInput(name, annotation_path, frames, intrinsics, boxes, int(mask[start_frame:len(frames)].sum()))


def read_frames(paths):
    import cv2

    for index, path in enumerate(paths):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not decode {path}")
        yield index, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def main(argv=None, *, prog=None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--emdb-root", type=Path, required=True, help="EMDB directory containing P0, P1, and so on")
    parser.add_argument("--run-dir", type=Path, required=True, help="new output directory")
    parser.add_argument("--sequence", action="append", help="EMDB-2 sequence name; repeat to select multiple")
    parser.add_argument("--evaluation-start-frame", type=int, choices=(0, 1), default=0)
    parser.add_argument("--cpu-threads", type=int, default=4, help="threads for the metrics stage")
    add_inference_options(parser)
    args = parser.parse_args(argv)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be at least one")

    import torch

    from .metrics import WORLD_ALIGNMENT_WINDOW
    from .sequence_io import discover_sequences

    args.emdb_root = args.emdb_root.expanduser().resolve()
    if not args.emdb_root.is_dir():
        parser.error(f"EMDB directory not found: {args.emdb_root}")
    _resolve_paths(args)
    sources = [
        load_sequence(name, annotation, args.max_frames, args.evaluation_start_frame)
        for name, annotation in discover_sequences(args.emdb_root, args.sequence)
    ]
    short = [source.name for source in sources if source.valid_frames <= WORLD_ALIGNMENT_WINDOW]
    if short and args.max_frames is None:
        parser.error(f"More than {WORLD_ALIGNMENT_WINDOW} valid frames are needed for {', '.join(short)}")
    if not short:
        for gender in ("NEUTRAL", "MALE", "FEMALE"):
            model_path = args.smpl_root / f"SMPL_{gender}.pkl"
            if not model_path.is_file():
                parser.error(f"SMPL model required for EMDB-2 scoring: {model_path}")
    if not torch.cuda.is_available():
        parser.error("Raw EMDB-2 inference requires a CUDA-enabled GPU")

    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=False)
    with torch.cuda.device(args.device):
        for source in sources:
            print(f"Processing {source.name} ({len(source.frames)} frames)", flush=True)
            sequence_dir = run_dir / "sequences" / source.name
            sequence_dir.mkdir(parents=True)
            sequence_args = argparse.Namespace(**vars(args))
            sequence_args.run_dir = sequence_dir
            frames = read_frames(source.frames)
            run_frames(
                sequence_args, next(frames), frames, name=source.name, input_path=source.frames[0].parent,
                fps=30.0, intrinsics=source.intrinsics, gt_boxes=source.boxes, predictions_root=run_dir,
            )

    metrics_path = None
    if short:
        print(f"Metrics skipped for this smoke run. W/WA-MPJPE needs more than {WORLD_ALIGNMENT_WINDOW} valid frames "
              f"per sequence; too few in {', '.join(short)}.")
    else:
        eval_args = [
            "--human-root", str(run_dir / "human"),
            "--final-camera-root", str(run_dir / "final_global_pose"),
            "--emdb-root", str(args.emdb_root),
            "--run-dir", str(run_dir / "evaluation"),
            "--smpl-root", str(args.smpl_root),
            "--cpu-threads", str(args.cpu_threads),
            "--evaluation-start-frame", str(args.evaluation_start_frame),
        ]
        for name in args.sequence or ():
            eval_args.extend(("--sequence", name))
        if args.max_frames is not None:
            eval_args.extend(("--max-frames", str(args.max_frames)))
        evaluate_saved(eval_args)
        metrics_path = "evaluation/global_pose.json"

    report = {
        "source": "raw_emdb2",
        "emdb_root": str(args.emdb_root),
        "max_frames": args.max_frames,
        "observer_preset": "release",
        "metrics": metrics_path,
        "metrics_skipped_for": short,
        "sequences": {
            source.name: {"source_frames": len(source.frames), "valid_frames": source.valid_frames,
                          "annotation": str(source.annotation.relative_to(args.emdb_root)),
                          "run_config": f"sequences/{source.name}/run_config.json"}
            for source in sources
        },
    }
    path = run_dir / "benchmark.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
