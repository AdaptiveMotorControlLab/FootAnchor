"""Streaming human mesh recovery with MotionAdapter."""

import torch
from torch import nn

from .decoder import MotionAdapterDecoder
from .geometry import rotation_6d_to_matrix
from .smpl import SMPL
from .vit import vit_huge


class MotionAdapterHMR(nn.Module):
    def __init__(self, smpl_root, *, num_layers, state_dim, motion_heads):
        super().__init__()
        self.smpl = SMPL(smpl_root)
        self.backbone = vit_huge()
        self.smpl_decoder = MotionAdapterDecoder(
            smpl_root, num_layers=num_layers, state_dim=state_dim, motion_heads=motion_heads,
        )

    def image_patches(self, image):
        with torch.autocast(device_type=image.device.type, enabled=image.is_cuda):
            features = self.backbone(image[:, :, :, 32:-32]).float()
        return features.flatten(2).transpose(1, 2)

    @torch.inference_mode()
    def inference_step(self, batch, state=None):
        """Predict one frame and return the SMPL joints and updated motion state."""
        patches = self.image_patches(batch["img"])
        pose, shape, camera, state = self.smpl_decoder.step(patches, state)
        output = {
            "pred_pose": pose,
            "pred_shape": shape,
            "pred_cam": camera,
            "pred_rotmat": rotation_6d_to_matrix(pose).reshape(-1, 24, 3, 3),
        }
        joints = self.smpl.query(output).joints
        output["trans_full"] = camera_translation(
            camera, batch["center"], batch["scale"], batch["img_focal"], batch["img_center"],
        )
        return output, joints, state


def camera_translation(camera, center, scale, focal, image_center):
    """Convert the crop's weak-perspective camera to translation in metres."""
    weak_scale, tx, ty = camera.unbind(-1)
    box_scale = scale * 200 * weak_scale
    tx = tx + 2 * (center[:, 0] - image_center[:, 0]) / box_scale
    ty = ty + 2 * (center[:, 1] - image_center[:, 1]) / box_scale
    tz = 2 * focal / box_scale
    return torch.stack((tx, ty, tz), dim=-1).unsqueeze(1)
