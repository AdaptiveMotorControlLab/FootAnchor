"""Load aligned EMDB-2 inputs and replay the causal camera correction."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch

from ..models.geometry import quaternion_to_matrix
from ..models.smpl import SMPL
from ..observer import LEGACY_OBSERVATION_CLIP, RELEASE_CONFIG, FootAnchor


CAMERA_SUFFIX = "_images_incremental_all.txt"
FOOT_JOINTS = (19, 20, 21, 22, 23, 24)  # Toes and heels in the extended SMPL joint layout.
OBSERVER_PRESETS = {
    "release": (None, "weighted_arithmetic"),
    "clipped": (LEGACY_OBSERVATION_CLIP, "weighted_arithmetic"),
    "historical": (LEGACY_OBSERVATION_CLIP, "weighted_geometric"),
}


def discover_sequences(emdb_root: Path, selected: list[str] | None) -> list[tuple[str, Path]]:
    found = {}
    for path in sorted(emdb_root.glob("P*/*/*_data.pkl")):
        name = f"{path.parent.parent.name}_{path.parent.name}"
        if selected and name not in selected:
            continue
        with path.open("rb") as handle:
            annotation = pickle.load(handle)
        if annotation.get("emdb2"):
            if name in found:
                raise ValueError(f"duplicate EMDB-2 annotation for {name}")
            found[name] = path

    if selected is None:
        if len(found) != 25:
            raise ValueError(f"expected 25 EMDB-2 annotations in {emdb_root}, found {len(found)}")
        return list(found.items())
    if len(set(selected)) != len(selected):
        raise ValueError("each --sequence entry must be unique")
    missing = set(selected) - found.keys()
    if missing:
        raise ValueError(f"EMDB-2 annotations not found: {', '.join(sorted(missing))}")
    return [(name, found[name]) for name in selected]


def load_human(path: Path, frames: int | None) -> dict[str, np.ndarray]:
    keys = ("frame_ids", "pred_rotmat", "pred_shape", "pred_trans")
    with np.load(path, allow_pickle=False) as archive:
        missing = set(keys) - set(archive.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {', '.join(sorted(missing))}")
        human = {key: archive[key] for key in keys}
    frame_ids = human["frame_ids"]
    if frames is None:
        frames = frame_ids.size
    if frame_ids.dtype.kind not in "iu" or not np.array_equal(frame_ids, np.arange(frames)):
        raise ValueError(f"{path}: frame_ids must be consecutive source frames 0..{frames - 1}")
    for key, shapes in (
        ("pred_rotmat", ((frames, 24, 3, 3),)),
        ("pred_shape", ((frames, 10),)),
        ("pred_trans", ((frames, 3), (frames, 1, 3))),
    ):
        value = human[key]
        if value.shape not in shapes or not np.isfinite(value).all():
            raise ValueError(f"{path}: {key} must be finite with shape in {shapes}")
    return human


def load_camera(path: Path, frames: int) -> np.ndarray:
    """Read C2W rows with scale, translation, and quaternion in xyzw order."""
    camera = np.loadtxt(path, dtype=np.float64, comments=None, ndmin=2)
    if camera.shape != (frames, 8):
        raise ValueError(f"{path}: expected {frames} rows of scale tx ty tz qx qy qz qw")
    if not np.isfinite(camera).all() or np.any(camera[:, 0] <= 0):
        raise ValueError(f"{path}: poses must be finite with positive scales")
    if np.any(np.abs(np.linalg.norm(camera[:, 4:8], axis=1) - 1.0) > 5e-3):
        raise ValueError(f"{path}: camera quaternions must have unit length")
    return camera


def load_predictions(
    human_path: Path, camera_path: Path, source_frames: int, max_frames: int | None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Validate the saved pair before selecting the requested source prefix."""
    human = load_human(human_path, source_frames if max_frames is None else None)
    saved_frames = len(human["frame_ids"])
    camera = load_camera(camera_path, saved_frames)
    if max_frames is None:
        return human, camera

    frames = min(max_frames, source_frames)
    if not frames <= saved_frames <= source_frames:
        raise ValueError(
            f"{human_path}: expected {frames} to {source_frames} aligned saved frames, got {saved_frames}"
        )
    return {name: values[:frames] for name, values in human.items()}, camera[:frames]


def camera_rotations(camera: np.ndarray) -> torch.Tensor:
    return quaternion_to_matrix(torch.as_tensor(camera[:, [7, 4, 5, 6]], dtype=torch.float32))


@torch.inference_mode()
def reconstruct_feet(human: dict[str, np.ndarray], smpl: SMPL, chunk_size: int = 64) -> np.ndarray:
    feet = np.empty((len(human["frame_ids"]), len(FOOT_JOINTS), 3), dtype=np.float32)
    for start in range(0, len(feet), chunk_size):
        end = min(start + chunk_size, len(feet))
        pose = torch.as_tensor(human["pred_rotmat"][start:end], dtype=torch.float32)
        shape = torch.as_tensor(human["pred_shape"][start:end], dtype=torch.float32)
        translation = torch.as_tensor(human["pred_trans"][start:end], dtype=torch.float32).reshape(-1, 3)
        output = smpl(
            body_pose=pose[:, 1:], global_orient=pose[:, [0]],
            betas=shape, transl=translation, pose2rot=False,
        )
        feet[start:end] = output.joints[:, FOOT_JOINTS].numpy()
    return feet


def replay(camera: np.ndarray, rotations: torch.Tensor, feet: np.ndarray, preset: str) -> tuple[np.ndarray, dict]:
    observation_clip, group_mean = OBSERVER_PRESETS[preset]
    initial_scale = float(camera[0, 0])
    observer = FootAnchor(initial_scale, observation_clip=observation_clip, group_mean=group_mean)
    final = camera.copy()
    final[:, 0] = 1.0
    confirmed = clipped = 0
    for frame, (row, rotation, landmarks) in enumerate(zip(camera, rotations.numpy(), feet, strict=True)):
        if frame == 1:
            observer.lock_baseline((initial_scale + float(row[0])) / 2.0)
        _, center, diagnostic = observer.update(row[1:4], rotation, landmarks, frame)
        final[frame, 1:4] = center
        confirmed += int(diagnostic["fusion"]["confirmed"])
        clipped += int(diagnostic["fusion"]["observation_clipped"])
    return final, {
        "preset": preset,
        "observer": {**RELEASE_CONFIG, "observation_clip": observation_clip, "group_mean": group_mean},
        "first_depth_scale": initial_scale,
        "baseline": observer.baseline,
        "confirmed_rows": confirmed,
        "clipped_rows": clipped,
    }
