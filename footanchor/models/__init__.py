"""Load the MotionAdapter inference model and its matched checkpoint."""

from pathlib import Path

from ..assets import default_assets_root


def load_motion_adapter(checkpoint, config, device, *, smpl_root=None):
    import torch
    import yaml

    from .hmr import MotionAdapterHMR

    if smpl_root is None:
        smpl_root = default_assets_root() / "data" / "smpl"
    smpl_root = Path(smpl_root).expanduser()
    with Path(config).open(encoding="utf-8") as config_file:
        settings = yaml.safe_load(config_file)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("global_step") != settings["checkpoint_step"]:
        raise ValueError(
            f"{checkpoint}: expected MotionAdapter step {settings['checkpoint_step']}, "
            f"got {payload.get('global_step')}"
        )
    model = MotionAdapterHMR(smpl_root, **settings["decoder"])
    model.load_state_dict(payload["model"], strict=True, assign=True)
    return model.to(device).eval()
