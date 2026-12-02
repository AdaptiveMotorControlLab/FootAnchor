"""Track the camera with MASt3R-SLAM and estimate its initial metric scale with MoGe-2.

This is the camera stage of the human FootAnchor pipeline (``footanchor.slam``
and ``footanchor.depth``), run on the unmasked frames with the known DigiDogs
intrinsics and the 256-keyframe SLAM preset. The initial scale (First2) is the
mean of the MoGe-2 depth scales of the first two tracked frames after the
first one. A frame that triggers or awaits relocalization is not tracked.

Needs the main ``footanchor`` package with its SLAM dependencies and assets
(docs/INSTALL.md). Writes ``<sequence>_camera.npz`` with one row
``scale tx ty tz qx qy qz qw`` per frame (camera-to-world, translation in raw
SLAM units, scale = First2), ``tracking_valid``, and the per-frame depth
scales ``scale_estimates`` with their validity.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import digidogs
from . import add_sequence_options, selected_sequences

FIRST_SCALE_FRAMES = 2


def track_sequence(frames: Path, focal: float, args) -> dict[str, np.ndarray]:
    import cv2
    import torch
    from mast3r_slam.frame import Mode
    from moge.model.v2 import MoGeModel

    from footanchor.depth import initial_scale
    from footanchor.slam import StreamingSLAM

    paths = sorted((frames / "images").glob("*.jpg"))
    first = cv2.cvtColor(cv2.imread(str(paths[0])), cv2.COLOR_BGR2RGB)
    height, width = first.shape[:2]
    intrinsics = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float32)
    depth_model = MoGeModel.from_pretrained(str(args.depth_checkpoint)).to(args.device).eval()
    no_mask = np.zeros((height, width), dtype=bool)
    slam = StreamingSLAM(args.slam_config, first.shape, args.mast3r_checkpoint, args.retrieval_checkpoint,
                         args.device, intrinsics=intrinsics)
    rows, tracked = [], []
    estimates = np.full(len(paths), np.nan)
    try:
        with torch.no_grad():
            for index, path in enumerate(paths):
                rgb = first if index == 0 else cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                step = slam.step(index, rgb)
                valid = step["mode"] == "init" or (step["mode"] == "tracking" and slam.states.get_mode() != Mode.RELOC)
                rows.append([1.0, *step["camera"]])
                tracked.append(valid)
                if index > 0 and valid and np.isfinite(estimates).sum() < FIRST_SCALE_FRAMES:
                    try:
                        estimates[index] = initial_scale(depth_model, rgb, step["depth"], no_mask, args.device)
                    except RuntimeError as error:  # no usable depth on this frame; try the next one
                        print(f"{frames.name} frame {index}: {error}", flush=True)
                    if np.isfinite(estimates).sum() == FIRST_SCALE_FRAMES:
                        del depth_model
                        torch.cuda.empty_cache()
        slam.stop()
        slam.check_backend()
    finally:
        slam.close()
    scale_valid = np.isfinite(estimates)
    if scale_valid.sum() < FIRST_SCALE_FRAMES:
        raise RuntimeError(f"{frames.name}: fewer than {FIRST_SCALE_FRAMES} tracked frames for the initial scale")
    rows = np.asarray(rows, dtype=np.float64)
    rows[:, 0] = estimates[scale_valid][:FIRST_SCALE_FRAMES].mean()
    return {"stems": np.array([path.stem for path in paths]), "rows": rows, "tracking_valid": np.asarray(tracked),
            "scale_estimates": estimates, "scale_estimate_valid": scale_valid, "K": intrinsics.astype(np.float64)}


def main(argv=None, *, prog=None) -> int:
    from footanchor.assets import default_assets_root
    from footanchor.online import MAST3R_NAME, RESOURCES, SLAM_PRESETS

    parser = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sequence_options(parser)
    parser.add_argument("--frames", type=Path, required=True, help="folder written by the frames step")
    parser.add_argument("--inputs", type=Path, required=True, help="output folder for <sequence>_camera.npz")
    parser.add_argument("--assets-root", type=Path, help="FootAnchor assets with checkpoints/ and data/pretrain/")
    parser.add_argument("--slam-config", type=Path, default=RESOURCES / SLAM_PRESETS["24gb"],
                        help="MASt3R-SLAM configuration (default: the 256-keyframe preset)")
    parser.add_argument("--focal", type=float, default=digidogs.FOCAL, help="focal length of the frames in pixels")
    parser.add_argument("--device", choices=("cuda", "cuda:0"), default="cuda:0")
    args = parser.parse_args(argv)
    assets = Path(args.assets_root or default_assets_root()).expanduser().resolve()
    args.mast3r_checkpoint = assets / "checkpoints" / f"{MAST3R_NAME}.pth"
    args.retrieval_checkpoint = assets / "checkpoints" / f"{MAST3R_NAME}_retrieval_trainingfree.pth"
    args.depth_checkpoint = assets / "data/pretrain/mogev2_model.pt"
    for path in (args.mast3r_checkpoint, args.retrieval_checkpoint, args.depth_checkpoint, args.slam_config):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.inputs.mkdir(parents=True, exist_ok=True)
    for sequence in selected_sequences(args):
        name = digidogs.sequence_name(sequence)
        data = track_sequence(args.frames / name, args.focal, args)
        np.savez_compressed(args.inputs / f"{name}_camera.npz", **data)
        print(f"{name}: tracked {int(data['tracking_valid'].sum())} of {len(data['rows'])} frames, "
              f"initial scale {data['rows'][0, 0]:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
