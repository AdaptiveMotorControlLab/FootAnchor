"""Run the DigiDogs 3D pose model on every frame and save metric camera-space joints.

Needs a checkout of https://github.com/mshooter/DigiDogs_release (commit
156160f) with the GTA checkpoint ``checkpoints/gta_poseF16``. Per joint the
model predicts crop-normalized image coordinates in [-1, 1] and an NDC depth
(near plane 0.15 m, far plane 8 km), which decode to metric camera
coordinates with the DigiDogs focal length. The crop follows the model's
GTADogs loader: a square around the dog-mask box with a margin of 90 px at
720p (67.5 px at 540p, the mean of its training range), resized to 448 and
ImageNet-normalized.

Writes ``<sequence>_digidogs_model.npz`` with the 26 joints in :data:`NAMES`,
the paws (toe tips) in PAW_ORDER, and ``valid`` per frame.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .. import digidogs
from . import add_sequence_options, selected_sequences

CHECKPOINT = Path("checkpoints/gta_poseF16/epoch=15_val_loss=0.4664.ckpt")
NAMES = ("SKEL_Pelvis", "SKEL_Spine0", "SKEL_Spine3", "SKEL_Neck2", "SKEL_Head", "SKEL_L_Clavicle", "SKEL_L_UpperArm",
         "SKEL_L_Forearm", "SKEL_L_Hand", "SKEL_L_Finger01", "SKEL_R_Clavicle", "SKEL_R_UpperArm", "SKEL_R_Forearm",
         "SKEL_R_Hand", "SKEL_R_Finger01", "SKEL_L_Thigh", "SKEL_L_Calf", "SKEL_L_Foot", "SKEL_L_Toe1", "SKEL_R_Thigh",
         "SKEL_R_Calf", "SKEL_R_Foot", "SKEL_R_Toe1", "SKEL_TAIL_02", "SKEL_TAIL_04", "SKEL_TAIL_05")
PAWS = ("SKEL_L_Finger01", "SKEL_R_Finger01", "SKEL_L_Toe1", "SKEL_R_Toe1")
FAR, NEAR = 8000 * 1000, 0.15 * 1000  # millimetres
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
CROP_SIZE = 448
MIN_MASK_PIXELS = 50


def crop(rgb: np.ndarray, mask: np.ndarray, margin: float) -> tuple[np.ndarray, int, int, int] | None:
    """Square crop around the mask with ``margin`` pixels on each side; outside the image is black."""
    import cv2

    ys, xs = np.nonzero(mask)
    if len(xs) < MIN_MASK_PIXELS:
        return None
    x0, x1, y0, y1 = xs.min() - margin, xs.max() + margin, ys.min() - margin, ys.max() + margin
    side = max(x1 - x0, y1 - y0)
    left, top = int(round((x0 + x1) / 2 - side / 2)), int(round((y0 + y1) / 2 - side / 2))
    side = int(round(side))
    height, width = rgb.shape[:2]
    canvas = np.zeros((side, side, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(left, 0), max(top, 0), min(left + side, width), min(top + side, height)
    canvas[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = rgb[sy0:sy1, sx0:sx1]
    image = cv2.resize(canvas, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return (image - MEAN) / STD, left, top, side


def run_sequence(model, frames: Path, focal: float, margin: float) -> dict[str, np.ndarray]:
    import cv2
    import torch

    paths = sorted((frames / "images").glob("*.jpg"))
    joints = np.full((len(paths), len(NAMES), 3), np.nan)
    valid = np.zeros(len(paths), bool)
    a, b, c = FAR - NEAR, FAR + NEAR, -2 * FAR * NEAR
    for i, path in enumerate(paths):
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(frames / "masks" / f"{path.stem}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
        cropped = crop(rgb, mask, margin)
        if cropped is None:
            continue
        image, left, top, side = cropped
        tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()[None].cuda()
        with torch.no_grad():
            xy, zy, xz, _ = model(tensor)
            xyz = model._compute_coords(xy, zy, xz)[0, :len(NAMES)].cpu().numpy().astype(np.float64)
        u = (xyz[:, 0] + 1) / 2 * side + left
        v = (xyz[:, 1] + 1) / 2 * side + top
        depth = c / (a * (xyz[:, 2] - b / a)) / 1000.0
        height, width = rgb.shape[:2]
        joints[i] = np.stack([(u - width / 2) * depth / focal, (v - height / 2) * depth / focal, depth], 1)
        valid[i] = True
    paws = joints[:, [NAMES.index(name) for name in PAWS]]
    return {"stems": np.array([path.stem for path in paths]), "names": np.array(NAMES), "joints_cam": joints,
            "paws_cam": paws, "valid": valid}


def main(argv=None, *, prog=None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sequence_options(parser)
    parser.add_argument("--frames", type=Path, required=True, help="folder written by the frames step")
    parser.add_argument("--inputs", type=Path, required=True, help="output folder for <sequence>_digidogs_model.npz")
    parser.add_argument("--digidogs-root", type=Path, required=True, help="DigiDogs_release checkout with its checkpoints")
    parser.add_argument("--focal", type=float, default=digidogs.FOCAL, help="focal length of the frames in pixels")
    parser.add_argument("--margin", type=float, default=67.5, help="crop margin in pixels at 960x540")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.digidogs_root))
    from digidogs.models.litposev2 import LitPoser

    model = LitPoser.load_from_checkpoint(str(args.digidogs_root / CHECKPOINT), map_location="cuda").cuda().eval()
    args.inputs.mkdir(parents=True, exist_ok=True)
    for sequence in selected_sequences(args):
        name = digidogs.sequence_name(sequence)
        data = run_sequence(model, args.frames / name, args.focal, args.margin)
        np.savez_compressed(args.inputs / f"{name}_digidogs_model.npz", **data)
        print(f"{name}: DigiDogs model on {int(data['valid'].sum())} of {len(data['valid'])} frames", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
