"""Causal stance detection from camera-space paws.

A paw is in stance when it is the lowest paw (within a margin) and does not
move forward or vertically in the dog's own body frame. The test uses only the
current and previous frame, so it never looks ahead. It is a geometric proxy
for contact, not a contact classifier: two paws that move together can still
pass it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StanceConfig:
    """Stance thresholds, in body lengths and seconds."""

    height_ratio_max: float = 0.03
    """Paw height above the lowest paw, in body lengths."""
    forward_speed_max: float = 0.20
    """Forward paw speed in the body frame, in body lengths per second."""
    vertical_speed_max: float = 0.20
    """Absolute vertical paw speed in the body frame, in body lengths per second."""
    min_duration: float = 0.08
    """Seconds a paw must pass both tests before it counts as in stance."""

    def __post_init__(self) -> None:
        for name in ("height_ratio_max", "forward_speed_max", "vertical_speed_max", "min_duration"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")


class StanceDetector:
    """Per-paw stance flags for one contiguous video.

    ``paws`` are the four paws and ``frame_joints`` the left and right
    shoulders and hips, all in camera coordinates relative to any common
    origin. ``body_scale`` is a metric body length that normalizes heights and
    speeds. A frame that is invalid, follows a gap, or has a degenerate body
    frame resets every paw.
    """

    def __init__(self, fps: float, config: StanceConfig | None = None, gap_time_factor: float = 1.5) -> None:
        self.fps = float(fps)
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("fps must be positive and finite")
        self.config = config or StanceConfig()
        self.gap_time_factor = float(gap_time_factor)
        self.warmup = max(1, int(math.ceil(self.config.min_duration * self.fps - 1e-10)))
        self._reset()

    def _reset(self) -> None:
        self._previous: np.ndarray | None = None
        self._previous_frame: int | None = None
        self._previous_time: float | None = None
        self._streak = np.zeros(4, dtype=np.int64)

    def update(self, paws: np.ndarray, frame_joints: np.ndarray, *, frame_id: int, timestamp: float,
               body_scale: float, valid: bool) -> np.ndarray:
        """Return the stance flags (0 or 1) of the four paws at this frame."""
        none = np.zeros(4)
        if not valid:
            self._reset()
            return none
        if not math.isfinite(timestamp) or not math.isfinite(body_scale) or body_scale <= 0:
            raise ValueError("a valid frame needs a finite timestamp and a positive body scale")
        if self._previous_frame is not None and (frame_id <= self._previous_frame or timestamp <= self._previous_time):
            raise ValueError("frames and timestamps must increase strictly")
        coordinates = self._body_frame_coordinates(paws, frame_joints, body_scale)
        if coordinates is None:
            self._reset()
            return none
        contiguous = (self._previous_frame is not None and frame_id == self._previous_frame + 1
                      and timestamp - self._previous_time <= self.gap_time_factor / self.fps + 1e-9)
        if contiguous:
            height = (coordinates[:, 1] - coordinates[:, 1].min()) / body_scale
            velocity = (coordinates - self._previous) / (timestamp - self._previous_time) / body_scale
            still = ((height <= self.config.height_ratio_max)
                     & (velocity[:, 0] <= self.config.forward_speed_max)
                     & (np.abs(velocity[:, 1]) <= self.config.vertical_speed_max))
            self._streak = np.where(still, self._streak + 1, 0)
            flags = (self._streak >= self.warmup).astype(float)
        else:
            self._streak[:] = 0
            flags = none
        self._previous = coordinates
        self._previous_frame, self._previous_time = frame_id, timestamp
        return flags

    @staticmethod
    def _body_frame_coordinates(paws: np.ndarray, joints: np.ndarray, body_scale: float) -> np.ndarray | None:
        """Forward and up coordinates of each paw in the body frame, or None if the frame is degenerate."""
        left_shoulder, right_shoulder, left_hip, right_hip = joints
        fore, hind = (left_shoulder + right_shoulder) * 0.5, (left_hip + right_hip) * 0.5
        origin = (fore + hind) * 0.5
        forward = fore - hind
        lateral = (left_shoulder - right_shoulder + left_hip - right_hip) * 0.5
        norm = np.linalg.norm(forward)
        if norm <= 1e-8 * body_scale:
            return None
        forward /= norm
        lateral -= np.dot(lateral, forward) * forward
        norm = np.linalg.norm(lateral)
        if norm <= 1e-8 * body_scale:
            return None
        lateral /= norm
        up = np.cross(forward, lateral)
        # Up points from the paws towards the torso.
        towards_torso = float(np.dot(up, origin - paws.mean(axis=0)))
        if abs(towards_torso) <= 1e-8 * body_scale:
            return None
        if towards_torso < 0:
            up *= -1
        return np.column_stack(((paws - origin) @ forward, (paws - origin) @ up))
