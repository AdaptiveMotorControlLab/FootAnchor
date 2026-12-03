"""Load the MotionAdapter inference model from an exported checkpoint."""

from pathlib import Path

from ..assets import default_assets_root

SMPL_LAYER = "smpl."


def without_smpl(weights):
    """Drop the SMPL layer, whose constants each user rebuilds from their own SMPL files."""
    return {name: tensor for name, tensor in weights.items() if not name.startswith(SMPL_LAYER)}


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
    model = MotionAdapterHMR(smpl_root, **settings["decoder"])
    # The SMPL layer always comes from the SMPL files in smpl_root, which the model has just read.
    own_smpl = {name: tensor for name, tensor in model.state_dict().items() if name.startswith(SMPL_LAYER)}
    model.load_state_dict({**without_smpl(payload["model"]), **own_smpl}, strict=True, assign=True)
    model.checkpoint_step = payload.get("global_step")
    return model.to(device).eval()
