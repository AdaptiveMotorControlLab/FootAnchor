"""Export 960x540 JPEG frames and dog masks from the DigiDogs TIFFs.

Each TIFF holds the RGB image on its first page and a label buffer on its
third page; the dog mask is the label buffer normalized to [0, 1] and
thresholded at 0.5. A TIFF without the label page gets an empty mask, which
later marks the frame as invalid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import digidogs
from . import add_sequence_options, selected_sequences

COMPLETE = ".complete"


def export_sequence(sequence_dir: Path, out: Path) -> int:
    import cv2
    from PIL import Image

    images, masks = out / "images", out / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    size = (digidogs.WIDTH, digidogs.HEIGHT)
    tiffs = sorted((sequence_dir / "images").glob("img_*.tiff"))
    for tiff in tiffs:
        image = Image.open(tiff)
        image.seek(0)
        rgb = np.asarray(image.convert("RGB"))
        try:
            image.seek(2)
            labels = np.asarray(image, dtype=np.float32)
            span = labels.max() - labels.min()
            mask = (labels - labels.min()) / span > 0.5 if span > 0 else np.zeros(labels.shape, dtype=bool)
        except EOFError:
            print(f"No label page in {tiff}; its mask is empty", flush=True)
            mask = np.zeros(rgb.shape[:2], dtype=bool)
        cv2.imwrite(str(images / f"{tiff.stem}.jpg"), cv2.resize(rgb[:, :, ::-1], size, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(masks / f"{tiff.stem}_mask.png"),
                    cv2.resize(mask.astype(np.uint8) * 255, size, interpolation=cv2.INTER_NEAREST))
    return len(tiffs)


def main(argv=None, *, prog=None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    add_sequence_options(parser)
    parser.add_argument("--frames", type=Path, required=True, help="output folder; writes <frames>/<sequence>/{images,masks}")
    args = parser.parse_args(argv)
    for sequence in selected_sequences(args):
        out = args.frames / digidogs.sequence_name(sequence)
        if (out / COMPLETE).is_file():
            print(f"{out} is complete, skipping", flush=True)
            continue
        count = export_sequence(digidogs.find_sequence(args.dataset_root, sequence), out)
        (out / COMPLETE).touch()
        print(f"{out}: {count} frames", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
