"""DigiDogs conventions, ground-truth logs and the prepared per-sequence inputs.

DigiDogs (Shooter et al., WACV-W 2024) renders dogs in Grand Theft Auto V at
30 fps. Frames are exported at 960x540, where the dataset's 50 degree vertical
field of view gives a focal length of 579.375 px. The game camera has +y up
and -z forward; joints are converted to OpenCV camera axes. The game world is
metric and z-up.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

FPS = 30.0
WIDTH, HEIGHT = 960, 540
FOCAL = 579.375
GAME_TO_OPENCV = np.diag([1.0, -1.0, -1.0])
# Sequence IDs of the dataset's pose splits (split/{train,val,test}pose.pickle).
SPLITS = Path(__file__).resolve().with_name("splits")
STATIC_CAMERA_M = 0.5
"""A sequence whose camera never moves this far from its start has an unobservable scale and is left out."""

# Ground-truth paws in PAW_ORDER: the mean of the two toe joints of each paw.
GT_PAWS = (("SKEL_L_Finger00", "SKEL_L_Finger01"), ("SKEL_R_Finger00", "SKEL_R_Finger01"),
           ("SKEL_L_Toe0", "SKEL_L_Toe1"), ("SKEL_R_Toe0", "SKEL_R_Toe1"))
# Joints of the left and right shoulders and hips, which define the body frame for stance detection.
FRAME_JOINTS = ("SKEL_L_UpperArm", "SKEL_R_UpperArm", "SKEL_L_Thigh", "SKEL_R_Thigh")
# The 14 joints every dog input provides, root first, and their SMAL joint indices.
EVAL_JOINTS = ("SKEL_Pelvis", "SKEL_Head", "SKEL_L_UpperArm", "SKEL_L_Forearm", "SKEL_L_Hand", "SKEL_R_UpperArm",
               "SKEL_R_Forearm", "SKEL_R_Hand", "SKEL_L_Thigh", "SKEL_L_Calf", "SKEL_L_Foot", "SKEL_R_Thigh",
               "SKEL_R_Calf", "SKEL_R_Foot")
SMAL_EVAL_JOINTS = (0, 16, 7, 8, 9, 11, 12, 13, 17, 18, 19, 21, 22, 23)
SMAL_NECK = 15


# Ground-truth logs.

def joint_names(path: Path) -> list[str]:
    """Joint names in the order of the first frame of ``2DCoordinates.log``."""
    names = []
    for line in Path(path).read_text().splitlines():
        match = re.match(r'\s*"([^"]+)"\s*:', line)
        if match:
            names.append(match.group(1))
        elif line.strip().startswith("Frame") and names:
            break
    return names


def read_joints_3d(path: Path) -> list[np.ndarray]:
    """Per-frame game-camera joints from ``3DCoordinates.log``; a missing joint is logged as -1."""
    frames, current = [], None
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith("Frame"):
            current = []
            frames.append(current)
        elif current is not None and re.match(r"^-?[\d.]", line) and "," in line:
            current.append([float(value) for value in line.split(",")])
    return [np.asarray(frame, dtype=float) for frame in frames]


def read_cameras(path: Path) -> np.ndarray:
    """Camera-to-world poses (T, 4, 4) in OpenCV camera axes from ``CameraInfo.log``.

    Each line holds the camera centre and an extrinsic xyz Euler triple in degrees.
    """
    poses = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        values = np.array(line.split()[:6], dtype=float)
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler("xyz", values[3:6], degrees=True).as_matrix() @ GAME_TO_OPENCV
        pose[:3, 3] = values[:3]
        poses.append(pose)
    return np.stack(poses)


def find_sequence(dataset_root: Path, sequence: str) -> Path:
    """Locate ``<date>/<sequence>`` in the extracted dataset, e.g. ``09_26_2022/00109``."""
    matches = sorted(Path(dataset_root).glob(f"*/{sequence}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one folder for sequence {sequence} under {dataset_root}, found {len(matches)}")
    return matches[0]


# Prepared inputs.

def sequence_name(sequence: str) -> str:
    """``00109`` and ``dd00109`` both name the file prefix ``dd00109``."""
    return sequence if sequence.startswith("dd") else f"dd{sequence}"


def load_inputs(inputs: Path, frames: Path, sequence: str) -> dict:
    """Read the four prepared inputs of a sequence and its mask areas."""
    name = sequence_name(sequence)
    data = {key: dict(np.load(Path(inputs) / f"{name}_{key}.npz"))
            for key in ("gt", "prima", "digidogs_model", "camera")}
    stems = [str(stem) for stem in data["gt"]["stems"]]
    for key in ("prima", "digidogs_model"):
        if [str(stem) for stem in data[key]["stems"]] != stems:
            raise ValueError(f"{name}: {key} frames differ from the ground truth")
    if len(data["camera"]["rows"]) != len(stems):
        raise ValueError(f"{name}: the camera covers {len(data['camera']['rows'])} of {len(stems)} frames")
    data["mask_area"] = mask_areas(Path(frames) / name / "masks", stems)
    return data


def mask_areas(masks: Path, stems: list[str]) -> np.ndarray:
    import cv2

    areas = []
    for stem in stems:
        mask = cv2.imread(str(masks / f"{stem}_mask.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(masks / f"{stem}_mask.png")
        areas.append(float((mask > 127).sum()))
    return np.asarray(areas)


def read_split(splits: Path, split: str) -> list[str]:
    """Sequence names of a split; ``unseen`` is val and test together."""
    parts = ("val", "test") if split == "unseen" else (split,)
    names = []
    for part in parts:
        names += [sequence_name(line.strip()) for line in (Path(splits) / f"{part}.txt").read_text().split()]
    return sorted(names)


def is_static(gt: dict) -> bool:
    centers = gt["T_c2w"][:, :3, 3]
    return float(np.linalg.norm(centers - centers[0], axis=1).max()) < STATIC_CAMERA_M


def body_orientation(joints: np.ndarray, neck: int, pelvis: int, left_hip: int, right_hip: int) -> np.ndarray:
    """Dog body frame per frame: x from pelvis to neck, y towards the left hip, z completing a right-handed frame."""
    forward = joints[:, neck] - joints[:, pelvis]
    lateral = joints[:, left_hip] - joints[:, right_hip]
    x = forward / np.maximum(np.linalg.norm(forward, axis=-1, keepdims=True), 1e-9)
    y = lateral - (lateral * x).sum(-1, keepdims=True) * x
    y /= np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9)
    return np.stack([x, y, np.cross(x, y)], -1)
