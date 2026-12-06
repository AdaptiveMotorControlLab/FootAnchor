"""Camera-space dog bodies and the FootAnchor replay over one video.

Every dog input, a SMAL mesh or a skeleton, is stored in the vertex layout of
the SMAL dog mesh, relative to its root joint. The paws are the means of four
vertices at each paw, and the body length that normalizes the stance and fit
thresholds is twice the 90th percentile vertex distance from the root. A
skeleton fills the vertex slots by cycling through its joints, scaled by
:data:`SPAN_RATIO` so that its body length matches a mesh of the same dog, and
puts its four paw points in the paw slots.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .observer import ObserverConfig, QuadrupedFootAnchor
from .stance import StanceDetector

PAW_ORDER = ("left_front", "right_front", "left_back", "right_back")
SMAL_VERTEX_COUNT = 3889
# Four SMAL vertices at the sole of each paw, in PAW_ORDER.
PAW_VERTICES = np.array([(360, 1203, 1235, 1230), (3188, 3156, 2327, 3183),
                         (1976, 1974, 1980, 856), (3854, 2820, 3852, 3858)])
# SMAL joints of the left and right shoulders (upper arms) and hips (thighs).
SMAL_FRAME_JOINTS = (7, 11, 17, 21)
# Body length of a SMAL dog mesh over the same length measured on its joints.
SPAN_RATIO = 1.37


@dataclass(frozen=True)
class DogBody:
    """A dog per frame: SMAL-layout points and body-frame joints relative to the root, and the camera-space root."""

    points: np.ndarray        # (T, 3889, 3) metres, relative to the root
    frame_joints: np.ndarray  # (T, 4, 3) left/right shoulder, left/right hip, relative to the root
    root: np.ndarray          # (T, 3) camera coordinates, metres
    valid: np.ndarray         # (T,) bool

    def __post_init__(self) -> None:
        frames = len(self.valid)
        if (self.points.shape != (frames, SMAL_VERTEX_COUNT, 3) or self.frame_joints.shape != (frames, 4, 3)
                or self.root.shape != (frames, 3)):
            raise ValueError("inconsistent dog body shapes")

    @classmethod
    def from_smal(cls, vertices, joints, translation, valid) -> "DogBody":
        """Build from camera-space SMAL vertices and joints, given relative to ``translation``."""
        valid = np.asarray(valid, dtype=bool).copy()
        vertices, joints = np.asarray(vertices, dtype=np.float64), np.asarray(joints, dtype=np.float64)
        root = joints[:, :1]
        points = vertices - root
        frame_joints = (joints - root)[:, list(SMAL_FRAME_JOINTS)]
        root_camera = np.asarray(translation, dtype=np.float64) + root[:, 0]
        return cls._zero_invalid(points, frame_joints, root_camera, valid)

    @classmethod
    def from_skeleton(cls, joints, paws, frame_joint_indices, valid) -> "DogBody":
        """Build from camera-space joints, with joint 0 as the root, and four paws in PAW_ORDER."""
        valid = np.asarray(valid, dtype=bool).copy()
        joints = np.asarray(joints, dtype=np.float64)
        root = joints[:, :1]
        relative = joints - root
        repeats = SMAL_VERTEX_COUNT // joints.shape[1] + 1
        points = np.tile(relative * SPAN_RATIO, (1, repeats, 1))[:, :SMAL_VERTEX_COUNT].copy()
        paws_relative = np.nan_to_num(np.asarray(paws, dtype=np.float64)) - root
        for paw, slots in enumerate(PAW_VERTICES):
            points[:, slots] = paws_relative[:, paw, None]
        return cls._zero_invalid(points, relative[:, list(frame_joint_indices)], root[:, 0].copy(), valid)

    @classmethod
    def _zero_invalid(cls, points, frame_joints, root, valid) -> "DogBody":
        points[~valid], frame_joints[~valid], root[~valid] = 0.0, 0.0, 0.0
        return cls(points, frame_joints, root, valid)

    def with_valid(self, valid) -> "DogBody":
        return replace(self, valid=self.valid & np.asarray(valid, dtype=bool))

    def smoothed(self, alpha: float | None) -> "DogBody":
        """Causal exponential moving average over runs of consecutive valid frames."""
        if alpha is None:
            return self
        both = self.valid[1:] & self.valid[:-1]
        arrays = []
        for x in (self.points, self.frame_joints, self.root):
            y = x.copy()
            for t in np.flatnonzero(both) + 1:
                y[t] = alpha * x[t] + (1 - alpha) * y[t - 1]
            arrays.append(y)
        return replace(self, points=arrays[0], frame_joints=arrays[1], root=arrays[2])

    def body_scale(self) -> np.ndarray:
        """Body length per valid frame (NaN elsewhere): twice the 90th percentile point distance from the root."""
        scale = np.full(len(self.valid), np.nan)
        if self.valid.any():
            scale[self.valid] = 2.0 * np.quantile(np.linalg.norm(self.points[self.valid], axis=-1), 0.90, axis=1)
        return scale

    def paws_local(self) -> np.ndarray:
        return self.points[:, PAW_VERTICES].mean(axis=2)

    def paws_camera(self) -> np.ndarray:
        return (self.points[:, PAW_VERTICES] + self.root[:, None, None]).mean(axis=2)


def run_footanchor(body: DogBody, raw_centers, rotations, initial_scale: float, fps: float,
                   config: ObserverConfig | None = None) -> dict[str, np.ndarray]:
    """Replay FootAnchor causally over one video; frame ``t`` is source frame ``t + 1`` at time ``t / fps``."""
    config = config or ObserverConfig()
    raw_centers, rotations = np.asarray(raw_centers, dtype=float), np.asarray(rotations, dtype=float)
    frames = len(body.valid)
    if raw_centers.shape != (frames, 3) or rotations.shape != (frames, 3, 3):
        raise ValueError("camera arrays must cover every body frame")
    scales = body.body_scale()
    paws_local, paws_camera = body.paws_local(), body.paws_camera()
    stance = StanceDetector(fps, config.stance, gap_time_factor=config.gap_time_factor)
    observer = QuadrupedFootAnchor(initial_scale, fps, config)
    result = {"scale": np.zeros(frames), "center": np.zeros((frames, 3)), "confirmed": np.zeros(frames, dtype=bool)}
    for t in range(frames):
        valid = bool(body.valid[t])
        timestamp = t / fps
        flags = stance.update(paws_local[t], body.frame_joints[t], frame_id=t + 1, timestamp=timestamp,
                              body_scale=float(scales[t]), valid=valid)
        row = observer.update(frame_id=t + 1, timestamp=timestamp, raw_center=raw_centers[t], rotation=rotations[t],
                              paws=paws_camera[t] if valid else None, body_scale=float(scales[t]) if valid else None,
                              stance=flags)
        result["scale"][t], result["center"][t], result["confirmed"][t] = row["scale"], row["center"], row["confirmed"]
    return result
