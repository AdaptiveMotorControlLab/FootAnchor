"""Export the 60,000-step MotionAdapter inference weights from a training checkpoint."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="original 60,000-step training checkpoint")
    parser.add_argument("output", type=Path, help="path to a new inference checkpoint")
    args = parser.parse_args(argv)

    import numpy as np
    import torch

    # The original training record also stores its validation score as a NumPy scalar.
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    step = payload.get("global_step")
    if step != 60_000:
        raise ValueError(f"Expected the 60,000-step MotionAdapter checkpoint, got step {step}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, mode="w+b") as output:
        torch.save({"model": payload["model"], "global_step": step}, output)
        output.flush()
        os.link(output.name, args.output)
    print(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
