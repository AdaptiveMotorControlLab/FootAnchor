"""Run PRIMA on every frame and save camera-space SMAL dogs.

Needs a checkout of PRIMA (https://github.com/AdaptiveMotorControlLab/PRIMA)
with its checkpoint and SMAL files under ``data/``. The crop box comes from
the dataset's dog mask, so detection does not decide which frames have a dog.
The full-image translation is recovered from PRIMA's crop camera with the true
DigiDogs focal length. Joints are the 35 SMAL joints regressed from the posed
vertices, joint 0 being the root.

Writes ``<sequence>_prima.npz`` with ``vertices`` and ``joints_smal35``
relative to ``translation_true_focal``, and ``valid`` per frame.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np

from .. import digidogs
from . import add_sequence_options, selected_sequences

SMAL_FILE = Path("data/smal/my_smpl_00781_4_all.pkl")


def mask_box(mask: np.ndarray, min_area_fraction: float = 0.002, merge_gap_fraction: float = 0.02) -> np.ndarray | None:
    """Box ``[x0, y0, x1, y1]`` of the dog with the largest box in a class mask, or None.

    Components smaller than ``min_area_fraction`` of the image are dropped. A
    dog cut in two by a thin occluder arrives as two components, so components
    whose boxes come within ``merge_gap_fraction`` of the image diagonal are
    merged.
    """
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    minimum = min_area_fraction * mask.shape[0] * mask.shape[1]
    kept = [k for k in range(1, count) if stats[k, cv2.CC_STAT_AREA] >= minimum]
    if not kept:
        return None
    gap = merge_gap_fraction * float(np.hypot(*mask.shape))
    parent = {k: k for k in kept}

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, a in enumerate(kept):
        ax, ay, aw, ah = stats[a, :4]
        for b in kept[i + 1:]:
            bx, by, bw, bh = stats[b, :4]
            if max(bx - (ax + aw), ax - (bx + bw), by - (ay + ah), ay - (by + bh)) <= gap:
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for k in kept:
        groups.setdefault(find(k), []).append(k)
    instances = []
    for group in groups.values():
        ys, xs = np.nonzero(np.isin(labels, group))
        instances.append((len(xs), np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)))
    # The largest box wins; among boxes of equal area, the one with the larger mask.
    instances.sort(key=lambda instance: -instance[0])
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for _, box in instances]
    return instances[int(np.argmax(areas))][1]


class Prima:
    def __init__(self, root: Path, device: str) -> None:
        import torch

        sys.path.insert(0, str(root))
        os.chdir(root)  # PRIMA resolves its configuration and assets relative to the checkout.
        from prima.datasets.vitdet_dataset import ViTDetDataset
        from prima.models import load_prima
        from prima.utils import recursive_to
        from prima.utils.renderer import cam_crop_to_full
        from prima.utils.weights import resolve_prima_checkpoint_path

        checkpoint = resolve_prima_checkpoint_path("", data_dir=root / "data", auto_download=False)
        self.model, self.config = load_prima(checkpoint)
        self.device = torch.device(device)
        self.model = self.model.to(self.device).eval()
        with open(root / SMAL_FILE, "rb") as handle:
            smal = pickle.load(handle, encoding="latin1")
        regressor = smal["J_regressor"]
        self.regressor = regressor.toarray() if hasattr(regressor, "toarray") else np.asarray(regressor)
        self._dataset, self._to, self._crop_to_full = ViTDetDataset, recursive_to, cam_crop_to_full

    def __call__(self, bgr: np.ndarray, box: np.ndarray, focal: float) -> tuple[np.ndarray, np.ndarray]:
        """Posed SMAL vertices and the full-image translation for one dog."""
        import torch

        loader = torch.utils.data.DataLoader(self._dataset(self.config, bgr, box[None]), batch_size=1)
        batch = self._to(next(iter(loader)), self.device)
        with torch.inference_mode():
            out = self.model(batch)
        translation = self._crop_to_full(out["pred_cam"], batch["box_center"].float(), batch["box_size"].float(),
                                         batch["img_size"].float(), torch.tensor(focal, device=self.device))
        return out["pred_vertices"][0].cpu().numpy(), translation.cpu().numpy()[0]


def run_sequence(prima: Prima, frames: Path, focal: float) -> dict[str, np.ndarray]:
    import cv2

    paths = sorted((frames / "images").glob("*.jpg"))
    count = len(paths)
    vertices = np.zeros((count, 3889, 3), np.float32)
    translation = np.zeros((count, 3), np.float32)
    boxes = np.zeros((count, 4), np.float32)
    valid = np.zeros(count, bool)
    for i, path in enumerate(paths):
        bgr = cv2.imread(str(path))
        mask = cv2.imread(str(frames / "masks" / f"{path.stem}_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
        box = mask_box(mask)
        if box is None:
            continue
        vertices[i], translation[i] = prima(bgr, box, focal)
        boxes[i], valid[i] = box, True
    joints = np.einsum("jv,tvc->tjc", prima.regressor, vertices).astype(np.float32)
    return {"stems": np.array([path.stem for path in paths]), "vertices": vertices, "joints_smal35": joints,
            "translation_true_focal": translation, "boxes_xyxy": boxes, "valid": valid, "focal": np.float64(focal)}


def main(argv=None, *, prog=None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    add_sequence_options(parser)
    parser.add_argument("--frames", type=Path, required=True, help="folder written by the frames step")
    parser.add_argument("--inputs", type=Path, required=True, help="output folder for <sequence>_prima.npz")
    parser.add_argument("--prima-root", type=Path, required=True, help="PRIMA checkout with its data/ assets")
    parser.add_argument("--focal", type=float, default=digidogs.FOCAL, help="focal length of the frames in pixels")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    frames, inputs = args.frames.resolve(), args.inputs.resolve()
    sequences = selected_sequences(args)
    inputs.mkdir(parents=True, exist_ok=True)
    prima = Prima(args.prima_root.resolve(), args.device)
    for sequence in sequences:
        name = digidogs.sequence_name(sequence)
        data = run_sequence(prima, frames / name, args.focal)
        np.savez_compressed(inputs / f"{name}_prima.npz", **data)
        print(f"{name}: PRIMA on {int(data['valid'].sum())} of {len(data['valid'])} frames", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
