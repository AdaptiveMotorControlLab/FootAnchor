"""Convert the DigiDogs logs into camera-space ground truth for evaluation.

Writes ``<sequence>_gt.npz`` with, per exported frame: the camera-to-world pose
``T_c2w`` (OpenCV camera axes, metric z-up game world), all logged joints in
the camera (NaN when a joint is not logged), and the four paws in PAW_ORDER
as the mean of the two toe joints of each paw. Log entry ``k`` belongs to the
``k``-th captured image, which is not image number ``k + 1`` when a sequence
starts later (00067 starts at ``img_00002``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import digidogs
from . import add_sequence_options, selected_sequences


def ground_truth(sequence_dir: Path, stems: list[str]) -> dict[str, np.ndarray]:
    names = digidogs.joint_names(sequence_dir / "2DCoordinates.log")
    joints_3d = digidogs.read_joints_3d(sequence_dir / "3DCoordinates.log")
    cameras = digidogs.read_cameras(sequence_dir / "CameraInfo.log")
    first = min(int(path.stem.split("_")[1]) for path in (sequence_dir / "images").glob("img_*.tiff"))
    joints = np.full((len(stems), len(names), 3), np.nan)
    poses = np.zeros((len(stems), 4, 4))
    for row, stem in enumerate(stems):
        entry = int(stem.split("_")[1]) - first
        game = joints_3d[entry][:len(names)]
        logged = game[:, 0] != -1
        joints[row, logged] = game[logged] @ digidogs.GAME_TO_OPENCV.T
        poses[row] = cameras[entry]
    index = {name: k for k, name in enumerate(names)}
    paws = np.stack([joints[:, [index[a], index[b]]].mean(1) for a, b in digidogs.GT_PAWS], 1)
    return {"stems": np.array(stems), "names": np.array(names), "joints_cam": joints, "paws_cam": paws, "T_c2w": poses}


def main(argv=None, *, prog=None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    add_sequence_options(parser)
    parser.add_argument("--frames", type=Path, required=True, help="folder written by the frames step")
    parser.add_argument("--inputs", type=Path, required=True, help="output folder for <sequence>_gt.npz")
    args = parser.parse_args(argv)
    args.inputs.mkdir(parents=True, exist_ok=True)
    for sequence in selected_sequences(args):
        name = digidogs.sequence_name(sequence)
        stems = sorted(path.stem for path in (args.frames / name / "images").glob("*.jpg"))
        if not stems:
            raise FileNotFoundError(f"no frames for {name} under {args.frames}; run the frames step first")
        data = ground_truth(digidogs.find_sequence(args.dataset_root, sequence), stems)
        np.savez_compressed(args.inputs / f"{name}_gt.npz", **data)
        print(f"{name}: ground truth for {len(stems)} frames", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
