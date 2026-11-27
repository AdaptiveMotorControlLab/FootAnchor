"""Neutral SMPL with the OpenPose and SPIN joint order used by MotionAdapter."""

from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from smplx import SMPL as BaseSMPL
from smplx.lbs import vertices2joints


class SMPL(BaseSMPL):
    def __init__(self, smpl_root: Path, create_default: bool = False):
        smpl_root = Path(smpl_root)
        with redirect_stdout(None):
            super().__init__(
                model_path=str(smpl_root / "SMPL_NEUTRAL.pkl"),
                create_body_pose=create_default,
                create_betas=create_default,
                create_global_orient=create_default,
                create_transl=create_default,
            )
        regressor = np.load(smpl_root / "J_regressor_extra.npy")
        self.register_buffer("J_regressor_extra", torch.tensor(regressor, dtype=torch.float32))
        joint_map = torch.tensor([
            # OpenPose joints, including the six foot landmarks at indices 19–24.
            24, 12, 17, 19, 21, 16, 18, 20, 0, 2, 5, 8, 1, 4, 7, 25, 26, 27, 28,
            29, 30, 31, 32, 33, 34,
            # Additional joints in the SPIN joint order.
            8, 5, 45, 46, 4, 7, 21, 19, 17, 16, 18, 20, 47, 48, 49, 50, 51, 52, 53,
            24, 26, 25, 28, 27,
        ], dtype=torch.long)
        self.register_buffer("joint_map", joint_map, persistent=False)

    def forward(self, default_smpl: bool = False, **kwargs):
        output = super().forward(**kwargs)
        if not default_smpl:
            extra_joints = vertices2joints(self.J_regressor_extra, output.vertices)
            output.joints = torch.cat([output.joints, extra_joints], dim=1)[:, self.joint_map]
        return output

    def query(self, prediction):
        rotmat = prediction["pred_rotmat"]
        return self(
            global_orient=rotmat[:, [0]],
            body_pose=rotmat[:, 1:],
            betas=prediction["pred_shape"],
            pose2rot=False,
        )
