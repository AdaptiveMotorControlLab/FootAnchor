#!/usr/bin/env python3
"""Score saved EMDB-2 predictions and optionally replay FootAnchor on raw camera poses."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from ..assets import default_assets_root


def parse_args(argv: list[str] | None, prog: str | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--human-root", required=True, type=Path, help="directory of aligned human NPZ files")
    cameras = parser.add_mutually_exclusive_group(required=True)
    cameras.add_argument("--raw-camera-root", type=Path, help="directory of uncorrected C2W poses to replay")
    cameras.add_argument("--final-camera-root", type=Path, help="directory of C2W poses to score directly")
    parser.add_argument("--emdb-root", required=True, type=Path, help="EMDB directory containing P0, P1, and so on")
    parser.add_argument("--smpl-root", type=Path, default=default_assets_root() / "data/smpl")
    parser.add_argument("--run-dir", required=True, type=Path, help="new output directory")
    parser.add_argument("--sequence", action="append", help="name such as P9_77_outdoor_stairs_up; repeat to select multiple")
    parser.add_argument("--observer-preset", choices=("release", "clipped", "historical"),
                        help="raw-camera replay preset, defaults to release")
    parser.add_argument("--evaluation-start-frame", type=int, choices=(0, 1), default=0,
                        help="first frame scored; the filter always starts at frame zero")
    parser.add_argument("--max-frames", type=int,
                        help="score saved prefixes produced with the same frame limit")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.observer_preset and args.raw_camera_root is None:
        parser.error("--observer-preset requires --raw-camera-root")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be at least one")
    return args


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    args = parse_args(argv, prog)

    import numpy as np
    import torch
    from smplx import SMPL as BaseSMPL

    from .metrics import METRIC_UNITS, PROTOCOL, score_sequence
    from .sequence_io import (
        CAMERA_SUFFIX,
        camera_rotations,
        discover_sequences,
        load_predictions,
        reconstruct_feet,
        replay,
    )
    from ..models.smpl import SMPL

    camera_root = args.raw_camera_root or args.final_camera_root
    for root in (args.human_root, camera_root, args.emdb_root, args.smpl_root):
        if not root.is_dir():
            raise NotADirectoryError(root)
    sequences = discover_sequences(args.emdb_root, args.sequence)
    torch.set_num_threads(args.cpu_threads)
    smpl = {
        gender: BaseSMPL(
            str(args.smpl_root), gender=gender, create_body_pose=False,
            create_betas=False, create_global_orient=False, create_transl=False,
        ).eval()
        for gender in ("neutral", "male", "female")
    }
    raw = args.raw_camera_root is not None
    preset = (args.observer_preset or "release") if raw else None
    foot_smpl = SMPL(args.smpl_root).eval() if raw else None

    args.run_dir.mkdir(parents=True, exist_ok=False)
    final_root = args.run_dir / "final_global_pose"
    if raw:
        final_root.mkdir()
    all_samples = {key: [] for key in METRIC_UNITS}
    per_sequence = {}
    for sequence, annotation_path in sequences:
        with annotation_path.open("rb") as handle:
            annotation = pickle.load(handle)
        human_path = args.human_root / f"{sequence}.npz"
        camera_filename = f"{sequence}{CAMERA_SUFFIX}"
        camera_path = camera_root / camera_filename
        human, camera = load_predictions(human_path, camera_path, int(annotation["n_frames"]), args.max_frames)
        frames = len(human["frame_ids"])
        rotations = camera_rotations(camera)

        replay_details = None
        if foot_smpl is not None:
            feet = reconstruct_feet(human, foot_smpl)
            camera, replay_details = replay(camera, rotations, feet, preset)
            np.savetxt(final_root / camera_filename, camera, fmt="%.17g")

        samples = score_sequence(
            human, camera, rotations, annotation, smpl["neutral"],
            smpl[annotation["gender"]], args.evaluation_start_frame,
        )
        sequence_metrics = {name: float(values.mean()) for name, values in samples.items()}
        for name, values in samples.items():
            all_samples[name].append(values)
        per_sequence[sequence] = {
            "annotation": str(annotation_path.resolve()),
            "human": str(human_path.resolve()),
            "input_camera": str(camera_path.resolve()),
            "camera_replay": replay_details,
            "source_frames": frames,
            "metrics": sequence_metrics,
            "sample_counts": {name: int(values.size) for name, values in samples.items()},
        }
        print(f"[{sequence}] {frames} frames, W-MPJPE {sequence_metrics['w_mpjpe']:.2f} mm")

    combined = {name: np.concatenate(values) for name, values in all_samples.items()}
    report = {
        "protocol": PROTOCOL,
        "metric_units": METRIC_UNITS,
        "evaluation_start_frame": args.evaluation_start_frame,
        "max_frames": args.max_frames,
        "raw_camera_replay": raw,
        "observer_preset": preset,
        "cpu_threads": args.cpu_threads,
        "frame_weighted_mean": {name: float(values.mean()) for name, values in combined.items()},
        "sample_counts": {name: int(values.size) for name, values in combined.items()},
        "per_sequence": per_sequence,
    }
    report_path = args.run_dir / "global_pose.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()
