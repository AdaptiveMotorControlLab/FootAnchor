"""Export MotionAdapter inference weights from a training checkpoint, leaving out the SMPL model."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .models import without_smpl


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="training checkpoint, such as checkpoint.pth.tar or checkpoint_best.pth.tar")
    parser.add_argument("output", type=Path, help="path to a new inference checkpoint")
    args = parser.parse_args(argv)

    import numpy as np
    import torch

    # Training checkpoints also store their validation score as a NumPy scalar.
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    step = payload.get("global_step")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, mode="w+b") as output:
        # The SMPL model may not be redistributed, so the exported file leaves its layer out.
        torch.save({"model": without_smpl(payload["model"]), "global_step": step}, output)
        output.flush()
        os.link(output.name, args.output)
    print(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
