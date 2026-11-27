"""Load prepared 16-frame video windows with the reference training augmentation."""

from contextlib import redirect_stdout

import cv2
import numpy as np
import torch
from smplx import SMPL
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Normalize, ToTensor

from ..models.geometry import axis_angle_to_matrix
from .augmentation import JOINT_FLIP, SMPL_ROTATION_FLIP, add_occluders, crop_crop, rot_aa, transform

WINDOW = 16
WARMUP_FRAMES = 2
DATASETS = {
    "3dpw": ("3dpw/3dpw_vid_train.npz", "3dpw/crops"),
    "human36m": ("h36m/h36m_train.npz", "h36m/crops"),
    "bedlam": ("bedlam_vid.npz", "bedlam_30fps/crops"),
    "3dpw_test": ("3dpw/3dpw_vid_test.npz", "3dpw/crops_test"),
}


def sample_augmentation():
    occlude = np.random.uniform() <= 0.30
    flip = np.random.uniform() <= 0.5
    angle = 0 if np.random.uniform() <= 0.6 else np.clip(np.random.randn() * 30, -60, 60)
    scale = np.clip(np.random.randn() * 0.2 + 1, 0.8, 1.2)
    color = np.random.uniform(0.8, 1.2, 3)
    return flip, angle, scale, color, occlude


def window_starts(sequence_names, invalid):
    starts = np.sort(np.unique(sequence_names, return_index=True)[1])
    ends = np.r_[starts[1:], len(sequence_names)]
    per_sequence = []
    for start, end in zip(starts, ends):
        candidates = np.arange(start, end - WINDOW + 1, WINDOW)
        used = invalid[start:start + len(candidates) * WINDOW].reshape(-1, WINDOW)
        per_sequence.append(candidates[~used.any(axis=1)])
    return np.concatenate(per_sequence) if per_sequence else np.empty(0, dtype=int)


class PreparedVideos(Dataset):
    def __init__(self, dataset_root, name, *, occluders=None, smpl_root=None, validation_windows=None):
        annotation, crop_dir = DATASETS[name]
        self.crop_dir = dataset_root / crop_dir
        if not self.crop_dir.is_dir():
            raise FileNotFoundError(f"Missing prepared video crops: {self.crop_dir}")
        self.occluders = occluders
        self.validation = validation_windows is not None
        self.normalize = Compose([ToTensor(), Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        with np.load(dataset_root / annotation, allow_pickle=False) as data:
            self.scale = data["scale"]
            self.centers = data["center"]
            self.pose = data["pose"].astype(float, copy=False)
            self.shape = data["shape"].astype(float, copy=False)
            self.joints_2d = data["part"]
            self.joints_3d = data["S"]
            self.focal = data["img_focal"]
            self.principal_point = data["img_center"]
            self.original_shape = data["orig_shape"] if "orig_shape" in data else None
            self.has_smpl = data["has_smpl"].astype(bool) if "has_smpl" in data else np.ones(len(self.scale), dtype=bool)
            if name == "human36m":
                sequence_names = np.array([item[:-11] for item in data["imgname"].astype(np.string_)])
                invalid = np.zeros(len(self.scale), dtype=bool)
            else:
                sequence_names = data["seqname"]
                if name == "bedlam":
                    invalid = data["invalid"]
                else:
                    half_size = self.scale[:, None] * 100
                    invalid = (
                        ((self.centers + half_size) < 0).any(axis=1)
                        | ((self.centers - half_size) > data["img_shape"]).any(axis=1)
                        | (data["valid"] != 1)
                    )
            self.starts = window_starts(sequence_names, invalid)
            if self.validation:
                self.starts = self.starts[:validation_windows]
                self.gender = data["gender"]
        if not len(self.starts):
            raise ValueError(f"No complete {WINDOW}-frame windows in {annotation}")
        if self.validation:
            self.regressor = torch.from_numpy(np.load(smpl_root / "J_regressor_h36m.npy")).float()
            with redirect_stdout(None):
                self.body_models = {
                    gender: SMPL(
                        str(smpl_root / f"SMPL_{gender.upper()}.pkl"), gender=gender,
                        create_body_pose=False, create_betas=False,
                        create_global_orient=False, create_transl=False,
                    )
                    for gender in ("neutral", "male", "female")
                }

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        augmentation = sample_augmentation() if self.occluders is not None else (False, 0, 1.0, np.ones(3), False)
        frames = [self.get_frame(frame, augmentation) for frame in range(start, start + WINDOW)]
        return {key: torch.stack([frame[key] for frame in frames]) for key in frames[0]}

    def get_frame(self, index, augmentation):
        flip, angle, crop_scale, color, _ = augmentation
        # The reference draws a second augmentation per frame for the occlusion decision.
        occlude = sample_augmentation()[-1] if self.occluders is not None else False
        crop_file = self.crop_dir / f"{index:08d}.jpg"
        bgr = cv2.imread(str(crop_file), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read prepared video crop: {crop_file}")
        rgb = bgr[:, :, ::-1].copy().astype(float)
        original_shape = self.original_shape[index] if self.original_shape is not None else rgb.shape[:2]
        rgb = crop_crop(rgb, [128, 128], 256 / 200 * crop_scale, (256, 256), rot=angle)
        if flip:
            rgb = np.fliplr(rgb)
        if occlude:
            rgb = add_occluders(rgb, self.occluders)
        rgb = np.clip(rgb * color, 0, 255).astype(np.uint8)

        center = self.centers[index].copy()
        scale = crop_scale * self.scale[index]
        joint_2d = self.joints_2d[index].copy()
        for joint in joint_2d:
            joint[:2] = transform(joint[:2] + 1, center, scale, (256, 256), rot=angle)
        joint_2d[:, :2] = 2 * joint_2d[:, :2] / 256 - 1

        pose = self.pose[index].copy() if self.has_smpl[index] else np.zeros(72)
        pose[:3] = rot_aa(pose[:3], angle)
        shape = self.shape[index] if self.has_smpl[index] else np.zeros(10)
        joint_3d = self.joints_3d[index].copy()
        if angle:
            sine, cosine = np.sin(-angle * np.pi / 180), np.cos(-angle * np.pi / 180)
            rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
            joint_3d[:, :3] = np.einsum("ij,kj->ki", rotation, joint_3d[:, :3])
        if flip:
            joint_2d = joint_2d[list(JOINT_FLIP)]
            joint_2d[:, 0] *= -1
            joint_3d = joint_3d[list(JOINT_FLIP)]
            joint_3d[:, 0] *= -1
            pose = pose[SMPL_ROTATION_FLIP]
            pose[1::3] *= -1
            pose[2::3] *= -1

        midpoint = np.asarray(original_shape[::-1]) / 2
        if flip:
            angle = -angle
            center = center - midpoint
            center[0] = -center[0]
            center = center + midpoint
        sine, cosine = np.sin(np.deg2rad(-angle)), np.cos(np.deg2rad(-angle))
        center = np.array([[cosine, -sine], [sine, cosine]]) @ (center - midpoint) + midpoint

        frame = {"img": self.normalize(rgb), "pose": pose, "betas": shape, "pose_3d": joint_3d,
                 "keypoints": np.concatenate((np.zeros((25, 3)), joint_2d)),
                 "center": center, "scale": scale, "img_focal": self.focal[index],
                 "img_center": self.principal_point[index], "has_smpl": float(self.has_smpl[index])}
        frame = {key: torch.as_tensor(value, dtype=torch.float32) for key, value in frame.items()}
        if self.validation:
            labels = {"m": "male", "male": "male", "f": "female", "female": "female"}
            gender = labels.get(str(self.gender[index]), "neutral")
            rotation = axis_angle_to_matrix(frame["pose"].reshape(1, 24, 3))
            vertices = self.body_models[gender](
                global_orient=rotation[:, :1], body_pose=rotation[:, 1:],
                betas=frame["betas"][None], pose2rot=False,
            ).vertices[0]
            joints = self.regressor @ vertices
            pelvis = joints[:1]
            frame["pose_3d"] = torch.cat((joints - pelvis, torch.ones(len(joints), 1)), dim=1)
            frame["vertices"] = vertices - pelvis
        return frame


class MixedVideos(Dataset):
    def __init__(self, datasets):
        self.datasets = datasets
        self.partition = np.cumsum((0.165, 0.165, 0.67))

    def __len__(self):
        return max(map(len, self.datasets))

    def __getitem__(self, index):
        source = self.datasets[np.searchsorted(self.partition, np.random.rand(), side="left")]
        return source[index % len(source)]
