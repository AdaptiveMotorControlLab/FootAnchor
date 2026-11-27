"""MotionAdapter training losses and the fixed 3DPW checkpoint-selection metric."""

import torch
import torch.nn.functional as F

from ..evaluation.metric_helpers import batch_compute_similarity_transform_torch
from ..models.geometry import rotation_6d_to_matrix
from ..models.hmr import camera_translation
from .data import WARMUP_FRAMES
from .geometry import batch_rodrigues

J14 = [6, 5, 4, 1, 2, 3, 16, 15, 14, 11, 12, 13, 8, 10]


def select_scored(tensor):
    return tensor[:, WARMUP_FRAMES:].flatten(0, 1)


def project_keypoints(joints, camera, batch):
    translation = camera_translation(camera, batch["center"], batch["scale"], batch["img_focal"], batch["img_center"])
    camera_joints = joints + translation
    intrinsics = torch.zeros((len(joints), 3, 3), device=joints.device)
    intrinsics[:, 0, 0] = batch["img_focal"]
    intrinsics[:, 1, 1] = batch["img_focal"]
    intrinsics[:, 2, 2] = 1
    intrinsics[:, :2, 2] = batch["img_center"]
    normalized = camera_joints / camera_joints[..., 2:]
    projected = torch.einsum("bij,bkj->bki", intrinsics, normalized)[..., :2]
    box_size = batch["scale"] * 200
    crop_origin = batch["center"] - box_size[:, None] / 2
    pixels = (projected - crop_origin[:, None, :]) * (256 / box_size)[:, None, None]
    return (pixels - 128) / 128


def train_loss(model, batch, weights, beta_weight):
    batch_size, length = batch["img"].shape[:2]
    patches = model.image_patches(batch["img"].flatten(0, 1)).reshape(batch_size, length, 192, 1280)
    pose, shape, camera = map(select_scored, model.smpl_decoder.training_sequence(patches))
    target = {key: select_scored(value) for key, value in batch.items() if key != "img"}
    joints_per_frame = 24
    rotations = rotation_6d_to_matrix(pose).reshape(-1, joints_per_frame, 3, 3)
    body = model.smpl.query({"pred_rotmat": rotations, "pred_shape": shape})
    joints = body.joints
    projected = project_keypoints(joints, camera, target)

    confidence_2d = target["keypoints"][..., 2:].clone()
    confidence_2d[:, :25] = 0
    loss_2d = (confidence_2d * F.mse_loss(projected, target["keypoints"][..., :2], reduction="none")).mean()

    predicted_3d = joints[:, 25:]
    predicted_3d = predicted_3d - ((predicted_3d[:, 2] + predicted_3d[:, 3]) / 2)[:, None]
    ground_truth_3d = target["pose_3d"][..., :3]
    ground_truth_3d = ground_truth_3d - ((ground_truth_3d[:, 2] + ground_truth_3d[:, 3]) / 2)[:, None]
    confidence_3d = target["pose_3d"][..., 3:]
    loss_3d = (confidence_3d * F.mse_loss(predicted_3d, ground_truth_3d, reduction="none")).mean()

    predicted_3d = predicted_3d.reshape(batch_size, -1, joints_per_frame, 3)
    confidence_3d = confidence_3d.reshape(batch_size, -1, joints_per_frame, 1)
    velocity = predicted_3d[:, 1:] - predicted_3d[:, :-1]
    acceleration = predicted_3d[:, 2:] - 2 * predicted_3d[:, 1:-1] + predicted_3d[:, :-2]
    velocity_loss = (confidence_3d[:, 1:] * velocity.square()).sum() / (confidence_3d[:, 1:].sum() + 1e-8)
    acceleration_loss = (confidence_3d[:, 2:] * acceleration.square()).sum() / (confidence_3d[:, 2:].sum() + 1e-8)
    action_loss = velocity_loss + 0.5 * acceleration_loss

    has_smpl = target["has_smpl"].bool()
    loss_smpl = loss_vertices = rotations.new_zeros(())
    if has_smpl.any():
        gt_rotations = batch_rodrigues(target["pose"].reshape(-1, 3)).reshape(-1, joints_per_frame, 3, 3)
        pose_loss = F.mse_loss(rotations[has_smpl], gt_rotations[has_smpl])
        # The reference applies both SMPL pose terms to the same final rotations.
        loss_smpl = pose_loss + pose_loss + beta_weight * F.mse_loss(shape[has_smpl], target["betas"][has_smpl])
        gt_vertices = model.smpl.query({"pred_rotmat": gt_rotations, "pred_shape": target["betas"]}).vertices
        loss_vertices = F.l1_loss(body.vertices[has_smpl], gt_vertices[has_smpl])

    shape_sequence = shape.reshape(batch_size, -1, 10)
    shape_change = (shape_sequence[:, 1:] - shape_sequence[:, :-1]).square().sum()
    losses = {
        "KPT2D": loss_2d,
        "KPT3D": loss_3d,
        "SMPL_PLUS": loss_smpl,
        "V3D": loss_vertices,
        "ACTION_RATE_L2": action_loss,
        "BETA_T": shape_change,
    }
    return sum(weight * losses[name] for name, weight in weights.items()), losses


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    regressor = loader.dataset.regressor.to(device)
    total_pa = total_mpjpe = total_pve = 0.0
    frames = 0
    for batch in loader:
        image = batch["img"].to(device)
        batch_size, length = image.shape[:2]
        patches = model.image_patches(image.flatten(0, 1)).reshape(batch_size, length, 192, 1280)
        state = None
        rotations, shapes = [], []
        for frame, patch in enumerate(patches.unbind(dim=1)):
            pose, shape, _, state = model.smpl_decoder.step(patch, state)
            if frame >= WARMUP_FRAMES:
                rotations.append(pose)
                shapes.append(shape)
        rotmat = rotation_6d_to_matrix(torch.stack(rotations, dim=1)).reshape(-1, 24, 3, 3)
        fitted = model.smpl.query({"pred_rotmat": rotmat, "pred_shape": torch.stack(shapes, dim=1).flatten(0, 1)})
        predicted_vertices = fitted.vertices
        predicted_joints = torch.matmul(regressor[None].expand(len(predicted_vertices), -1, -1), predicted_vertices)
        pelvis = predicted_joints[:, :1]
        predicted_vertices = predicted_vertices - pelvis
        predicted_joints = (predicted_joints - pelvis)[:, J14].cpu()
        true_joints = select_scored(batch["pose_3d"])[:, J14, :3]
        true_vertices = select_scored(batch["vertices"]).to(device)

        total_mpjpe += float((predicted_joints - true_joints).norm(dim=-1).mean(dim=-1).double().sum()) * 1000
        aligned = batch_compute_similarity_transform_torch(predicted_joints, true_joints)
        total_pa += float((aligned - true_joints).norm(dim=-1).mean(dim=-1).double().sum()) * 1000
        total_pve += float((predicted_vertices - true_vertices).norm(dim=-1).mean(dim=-1).double().sum()) * 1000
        frames += len(predicted_joints)
    return {"frames": frames, "pa_mpjpe_mm": total_pa / frames, "mpjpe_mm": total_mpjpe / frames, "pve_mm": total_pve / frames}
