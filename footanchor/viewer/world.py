"""Load a finished run and reconstruct its meshes, cameras, and optional scene."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


CAMERA_SUFFIX = "_images_incremental_all.txt"
Y_UP = np.diag([1.0, -1.0, -1.0])
ROOT_WINDOW, ROOT_SIGMA = 8, 3.0  # Frames, current frame included.


@dataclass(frozen=True)
class DemoRun:
    name: str
    fps: float
    focal: float
    width: int
    height: int
    vertices: np.ndarray
    faces: np.ndarray
    camera_centers: np.ndarray
    camera_rotations: np.ndarray
    scene: tuple[np.ndarray, np.ndarray, float] | None


def quaternion_to_matrix(q):
    """Convert an array of xyzw camera quaternions to rotation matrices."""
    x, y, z, w = (q / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(-1, 3, 3)


def smooth_root(vertices, joints):
    """Apply the causal Gaussian root filter used by the EMDB-2 evaluator."""
    root = joints[:, 0].astype(np.float64)
    lags = np.arange(ROOT_WINDOW - 1, -1, -1, dtype=np.float64)
    weights = np.exp(-0.5 * (lags / ROOT_SIGMA) ** 2)
    smoothed = np.empty_like(root)
    for row in range(len(root)):
        history = root[max(0, row - ROOT_WINDOW + 1):row + 1]
        kernel = weights[-len(history):]
        smoothed[row] = kernel @ history / kernel.sum()
    offset = (smoothed - root)[:, None].astype(np.float32)
    return vertices + offset, joints + offset


def smpl_camera(human, smpl_root):
    """Reconstruct camera-frame SMPL vertices and joints on CPU, in metres."""
    import smplx
    import torch

    smpl = smplx.SMPL(str(smpl_root), gender="neutral")
    rotation = torch.from_numpy(human["pred_rotmat"]).float()
    shape = torch.from_numpy(human["pred_shape"]).float()
    vertices, joints = [], []
    with torch.no_grad():
        for start in range(0, len(rotation), 200):
            rows = slice(start, start + 200)
            result = smpl(
                betas=shape[rows], global_orient=rotation[rows, :1],
                body_pose=rotation[rows, 1:], pose2rot=False,
            )
            vertices.append(result.vertices.numpy())
            joints.append(result.joints[:, :24].numpy())
    translation = human["pred_trans"].reshape(-1, 1, 3).astype(np.float32)
    return np.concatenate(vertices) + translation, np.concatenate(joints) + translation, smpl.faces


def display_up(joints):
    """Estimate ground up from the feet, using the body axis on steep slopes."""
    up = (joints[:, 15] - joints[:, 0]).mean(axis=0)
    if np.linalg.norm(up) < 1e-8:
        return np.array([0.0, 1.0, 0.0])
    up /= np.linalg.norm(up)
    feet = joints[:, [7, 8, 10, 11]]
    ground = feet[np.arange(len(feet)), np.argmin(feet @ up, axis=1)]
    ground = ground - ground.mean(axis=0)
    first = np.cross(up, [1, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1])
    first /= np.linalg.norm(first)
    second = np.cross(up, first)
    flat, height = ground @ np.stack([first, second], axis=1), ground @ up
    slope = np.linalg.solve(flat.T @ flat + len(flat) * 0.5**2 * np.eye(2), flat.T @ height)
    normal = up - slope[0] * first - slope[1] * second
    normal /= np.linalg.norm(normal)
    return normal if normal @ up > np.cos(np.radians(12)) else up


def rotation_onto_y(up):
    """Rotate a unit vector onto +y using Rodrigues' formula."""
    v, c = np.cross(up, [0, 1, 0]), float(up[1])
    if c <= -1.0 + 1e-8:
        return Y_UP
    skew = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + skew + skew @ skew / (1 + c)


def downsample(points, colors):
    """Average positions and colors within occupied voxels."""
    voxel_size = 0.02  # Metres.
    while True:
        cells = np.floor(points / voxel_size).astype(np.int64)
        _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        if len(counts) <= 300_000:
            break
        voxel_size *= 1.25
    xyz = np.stack([np.bincount(inverse, weights=axis) for axis in points.T], axis=1) / counts[:, None]
    rgb = np.stack([np.bincount(inverse, weights=axis) for axis in colors.T], axis=1) / counts[:, None]
    return xyz.astype(np.float32), np.rint(rgb).astype(np.uint8), voxel_size


def scene_points(run, name, centers, rotations):
    """Place keyframe point maps with their insertion poses and FootAnchor scale."""
    with np.load(run / "footanchor" / f"{name}.npz") as trace:
        scale = trace["scale_state"]
    points, colors = [], []
    with np.load(run / "scene" / "keyframes.npz") as scene:
        frames, sim3 = scene["frame_ids"], scene["sim3"]
        if not len(frames):
            return np.empty((0, 3)), np.empty((0, 3))
        if np.any(frames < 0) or np.any(frames >= len(centers)):
            raise ValueError("Scene keyframes fall outside the camera trajectory")
        if np.max(np.abs(quaternion_to_matrix(sim3[:, 3:7]) - rotations[frames])) > 1e-4:
            raise ValueError("Scene keyframe rotations do not match the camera rows")
        grids, confidence, rgb, human = (scene[key] for key in ("points", "conf", "colors", "human"))
        for row, frame in enumerate(frames):
            xyz = grids[row].reshape(-1, 3).astype(np.float64)
            # The initial keyframe uses the first locked baseline when available.
            metres = scale[min(max(frame, 1), len(scale) - 1)] * sim3[row, 7]
            dark = rgb[row].max(axis=2) <= 16
            padding = (dark.mean(axis=1) > 0.95)[:, None] | (dark.mean(axis=0) > 0.95)[None, :]
            keep = ((confidence[row] > 1.5) & ~human[row] & ~padding).reshape(-1)
            keep &= (xyz[:, 2] > 0) & (xyz[:, 2] * metres < 20.0)
            points.append(centers[frame] + metres * xyz[keep] @ rotations[frame].T)
            colors.append(rgb[row].reshape(-1, 3)[keep])
    return np.concatenate(points), np.concatenate(colors)


def load_run(run: Path, smpl_root: Path) -> DemoRun:
    config = json.loads((run / "run_config.json").read_text())
    name, width, height, fps = (config["input"][key] for key in ("name", "width", "height", "fps"))
    with np.load(run / "human" / f"{name}.npz") as archive:
        human = {key: archive[key] for key in ("frame_ids", "pred_rotmat", "pred_shape", "pred_trans")}
    cameras = np.loadtxt(run / "final_global_pose" / f"{name}{CAMERA_SUFFIX}", ndmin=2)
    count = len(human["frame_ids"])
    if not count or not np.array_equal(human["frame_ids"], np.arange(count)):
        raise ValueError("Human frame IDs must be contiguous from source frame 0")
    if cameras.shape != (count, 8) or not np.all(cameras[:, 0] == 1) or not np.isfinite(cameras).all():
        raise ValueError(f"Final camera poses must contain {count} finite rows with scale 1")
    centers, rotations = cameras[:, 1:4], quaternion_to_matrix(cameras[:, 4:8])

    vertices, joints, faces = smpl_camera(human, smpl_root)
    rotation, center = rotations.astype(np.float32), centers[:, None].astype(np.float32)
    vertices = np.einsum("fij,fvj->fvi", rotation, vertices) + center
    joints = np.einsum("fij,fkj->fki", rotation, joints) + center
    vertices, joints = smooth_root(vertices, joints)
    level = rotation_onto_y(display_up(joints.astype(np.float64) @ Y_UP.T)) @ Y_UP
    vertices = vertices @ level.T.astype(np.float32)
    pelvis = joints[0, 0] @ level.T
    origin = np.array([pelvis[0], np.quantile(vertices[..., 1], 0.002), pelvis[2]])
    vertices -= origin.astype(np.float32)

    scene = None
    if (run / "scene" / "keyframes.npz").is_file():
        points, colors = scene_points(run, name, centers, rotations)
        if len(points):
            scene = downsample(points @ level.T - origin, colors)
    return DemoRun(name, float(fps), float(config["intrinsics"]["focal"]), int(width), int(height), vertices,
                   faces, centers @ level.T - origin, level @ rotations, scene)
