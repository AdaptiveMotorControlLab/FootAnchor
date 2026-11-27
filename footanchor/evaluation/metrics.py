"""World-coordinate metrics under the causal W8 EMDB-2 protocol."""

from __future__ import annotations

import numpy as np
import torch

from ..models.geometry import axis_angle_to_matrix, matrix_to_axis_angle

from .metric_helpers import (
    batch_align_by_pelvis,
    batch_compute_similarity_transform_torch,
    compute_error_accel,
    compute_jpe,
    compute_rte,
    computer_erve,
    first_align_joints,
    global_align_joints,
)


PROTOCOL = "strict_causal_root_gaussian_w8_s3"
METRIC_UNITS = {
    "pa_mpjpe": "mm",
    "mpjpe": "mm",
    "pve": "mm",
    "accel": "m/s^2",
    "wa_mpjpe": "mm",
    "w_mpjpe": "mm",
    "rte": "%",
    "erve": "mm/frame",
}
M_TO_MM = 1000.0
WORLD_ALIGNMENT_WINDOW = 100


def smooth_root(joints: torch.Tensor) -> torch.Tensor:
    """Apply a trailing eight-frame Gaussian to the root position."""
    root = joints[:, 0]
    smoothed = []
    for row in range(len(root)):
        values = root[max(0, row - 7):row + 1]
        lags = torch.arange(len(values) - 1, -1, -1, dtype=root.dtype, device=root.device)
        weights = torch.exp(-0.5 * torch.square(lags / 3.0))
        weights /= weights.sum()
        smoothed.append(torch.sum(weights[:, None] * values, dim=0))
    return joints + (torch.stack(smoothed) - root)[:, None]


def metric_samples(
    gt_joints_world: torch.Tensor,
    gt_orientation_world: torch.Tensor,
    gt_joints_camera: torch.Tensor,
    gt_vertices_camera: torch.Tensor,
    pred_joints_camera: torch.Tensor,
    pred_vertices_camera: torch.Tensor,
    pred_joints_world: torch.Tensor,
    pred_orientation_world: torch.Tensor,
) -> dict[str, np.ndarray]:
    pred_local, gt_local, pred_vertices_local, gt_vertices_local = batch_align_by_pelvis(
        [pred_joints_camera, gt_joints_camera, pred_vertices_camera, gt_vertices_camera],
        pelvis_idxs=[1, 2],
    )
    pred_pa = batch_compute_similarity_transform_torch(pred_local, gt_local)
    pa_mpjpe = compute_jpe(pred_pa, gt_local) * M_TO_MM
    mpjpe = compute_jpe(pred_local, gt_local) * M_TO_MM
    pve = compute_jpe(pred_vertices_local, gt_vertices_local) * M_TO_MM
    accel = compute_error_accel(joints_pred=pred_local, joints_gt=gt_local)[1:-1] * (30**2)

    valid_frames = len(gt_joints_world)
    chunk_length = WORLD_ALIGNMENT_WINDOW
    if valid_frames <= chunk_length:
        raise ValueError(f"W/WA-MPJPE requires more than 100 valid frames, got {valid_frames}")
    w_mpjpe_parts = []
    wa_mpjpe_parts = []
    # Preserve the benchmark's 100-frame boundaries, including the final-row rule.
    for start in range(0, valid_frames - chunk_length, chunk_length):
        end = start + chunk_length
        if start + 2 * chunk_length > valid_frames:
            end = valid_frames - 1
        target = gt_joints_world[start:end]
        prediction = pred_joints_world[start:end]
        w_mpjpe_parts.append(compute_jpe(target, first_align_joints(target, prediction)))
        wa_mpjpe_parts.append(compute_jpe(target, global_align_joints(target, prediction)))

    return {
        "pa_mpjpe": pa_mpjpe,
        "mpjpe": mpjpe,
        "pve": pve,
        "accel": accel,
        "wa_mpjpe": np.concatenate(wa_mpjpe_parts) * M_TO_MM,
        "w_mpjpe": np.concatenate(w_mpjpe_parts) * M_TO_MM,
        "rte": compute_rte(gt_joints_world[:, 0], pred_joints_world[:, 0]) * 100,
        "erve": computer_erve(
            gt_orientation_world, gt_joints_world, pred_orientation_world, pred_joints_world
        ) * M_TO_MM,
    }


@torch.inference_mode()
def score_sequence(
    human: dict,
    camera: np.ndarray,
    camera_rotation: torch.Tensor,
    annotation: dict,
    smpl_neutral: torch.nn.Module,
    smpl_ground_truth: torch.nn.Module,
    start_frame: int,
) -> dict[str, np.ndarray]:
    frames = len(human["frame_ids"])
    gt_smpl = annotation["smpl"]
    gt_body = torch.as_tensor(gt_smpl["poses_body"][:frames], dtype=torch.float32)
    gt_root = torch.as_tensor(gt_smpl["poses_root"][:frames], dtype=torch.float32)
    gt_betas = torch.as_tensor(gt_smpl["betas"], dtype=torch.float32).reshape(1, -1)
    gt_betas = gt_betas.repeat(len(gt_root), 1)
    gt_translation = torch.as_tensor(gt_smpl["trans"][:frames], dtype=torch.float32)
    gt_extrinsics = torch.as_tensor(annotation["camera"]["extrinsics"][:frames], dtype=torch.float32)
    gt_orientation_world = axis_angle_to_matrix(gt_root)
    gt_root_camera = matrix_to_axis_angle(gt_extrinsics[:, :3, :3] @ gt_orientation_world)

    gt_joints_world = smpl_ground_truth(
        body_pose=gt_body, global_orient=gt_root, betas=gt_betas, transl=gt_translation
    ).joints[:, :24]
    gt_camera = smpl_ground_truth(body_pose=gt_body, global_orient=gt_root_camera, betas=gt_betas)

    pred_rotmat = torch.as_tensor(human["pred_rotmat"], dtype=torch.float32)
    pred_shape = torch.as_tensor(human["pred_shape"], dtype=torch.float32)
    pred_trans = torch.as_tensor(human["pred_trans"], dtype=torch.float32).reshape(-1, 3)
    pred_smpl = smpl_neutral(
        body_pose=pred_rotmat[:, 1:], global_orient=pred_rotmat[:, [0]],
        betas=pred_shape, transl=pred_trans, pose2rot=False,
    )
    pred_joints_camera = pred_smpl.joints[:, :24]
    translation = torch.as_tensor(camera[:, 1:4], dtype=torch.float32)
    translation = translation * torch.as_tensor(camera[:, :1], dtype=torch.float32)
    pred_joints_world = torch.einsum("bij,bnj->bni", camera_rotation, pred_joints_camera)
    pred_joints_world = smooth_root(pred_joints_world + translation[:, None])
    pred_orientation_world = torch.einsum("bij,bjk->bik", camera_rotation, pred_rotmat[:, 0])

    # Keep frame zero in the filter history when scoring starts at frame one.
    mask = np.asarray(annotation["good_frames_mask"][:frames], dtype=bool).copy()
    mask[:start_frame] = False
    return metric_samples(
        gt_joints_world[mask], gt_orientation_world[mask], gt_camera.joints[mask, :24],
        gt_camera.vertices[mask], pred_joints_camera[mask], pred_smpl.vertices[mask],
        pred_joints_world[mask], pred_orientation_world[mask],
    )
