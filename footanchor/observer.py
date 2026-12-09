"""NumPy-only causal FootAnchor with a history of one third of a second (W10 at 30 fps).

Frame 0 uses its own depth scale. At frame 1 the caller locks the arithmetic
mean of the first two scales without changing the previous output. Returned
camera centers include metric scale on each successive raw camera increment.
"""

from __future__ import annotations

import math
from collections import deque
from numbers import Integral
from typing import Any

import numpy as np


FOOT_ORDER = (
    "OP LBigToe", "OP LSmallToe", "OP LHeel",
    "OP RBigToe", "OP RSmallToe", "OP RHeel",
)
GROUPS = (
    ("left_heel", (2,)), ("left_toe", (0, 1)),
    ("right_heel", (5,)), ("right_toe", (3, 4)),
)
REFERENCE_FPS = 30.0  # The next four settings count frames at this rate.
WINDOW = 10  # One third of a second.
FUSION_ALPHA = 0.05
HOLD_ROWS = 30  # One second.
DECAY_ALPHA = 0.01
MIN_WINDOW = 4  # Shortest window at low frame rates, in frames.
CAMERA_RMS_MIN = 0.04  # Meters after applying the fixed depth baseline.
SCALE_RATIO = (0.5, 2.0)
RMSE_MAX = 0.05  # Meters.
P90_MAX = 0.08  # Meters.
RELATIVE_SE_MAX = 0.25
GROUP_AGREEMENT_RATIO = 1.15
CONFIRMATION_RATIO = 1.10
LEGACY_OBSERVATION_CLIP = (0.70, 1.45)  # Relative to the initial metric scale.
GROUP_MEANS = ("weighted_arithmetic", "weighted_geometric")

# Settings recorded with released camera trajectories.
RELEASE_CONFIG = {
    "enabled": True,
    "fps": REFERENCE_FPS,
    "window": WINDOW,
    "foot_groups": "heel_toe",
    "group_weighting": "inverse_se", "group_mean": GROUP_MEANS[0],
    "fusion_alpha": FUSION_ALPHA,
    "hold_rows": HOLD_ROWS,
    "decay_alpha": DECAY_ALPHA,
    "camera_rms_min": CAMERA_RMS_MIN,
    "scale_ratio": SCALE_RATIO,
    "rmse_max": RMSE_MAX,
    "p90_max": P90_MAX,
    "relative_se_max": RELATIVE_SE_MAX,
    "group_agreement_ratio": GROUP_AGREEMENT_RATIO,
    "confirmation_ratio": CONFIRMATION_RATIO,
    "observation_clip": None,
}


def frame_settings(fps: float = REFERENCE_FPS, fusion_alpha: float = FUSION_ALPHA) -> dict[str, Any]:
    """Convert the frame-counted settings from 30 fps to another frame rate.

    The window and the hold keep their duration, and the two gains keep their
    effect per second. At 30 fps the values are returned unchanged.
    """
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be finite and strictly positive")
    settings = {"fps": fps, "window": WINDOW, "fusion_alpha": fusion_alpha,
                "hold_rows": HOLD_ROWS, "decay_alpha": DECAY_ALPHA}
    if fps != REFERENCE_FPS:
        rate = fps / REFERENCE_FPS
        settings.update(
            window=max(MIN_WINDOW, round(WINDOW * rate)),
            fusion_alpha=1.0 - (1.0 - fusion_alpha) ** (1.0 / rate),
            hold_rows=round(HOLD_ROWS * rate),
            decay_alpha=1.0 - (1.0 - DECAY_ALPHA) ** (1.0 / rate),
        )
    return settings


def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return np.array(result, copy=True)


def _rejected_fit(reason: str, **values: Any) -> dict[str, Any]:
    return {
        "accepted": False, "reason": reason, "z": None,
        "denominator": None, "camera_rms": None, "rmse": None,
        "p90_residual": None, "relative_se": None, **values,
    }


def _fit_group(camera_centers: Any, rotated_points: Any) -> dict[str, Any]:
    """Fit one shared scalar and an independent constant anchor per landmark.

    Camera centers are in raw SLAM units; the rotated foot landmarks are in
    meters. Each landmark has its own fixed world anchor within the window.
    """
    rows, landmarks, _ = rotated_points.shape
    common = {"rows_in_window": rows, "landmark_count": landmarks}
    centered_camera = camera_centers - camera_centers.mean(axis=0, keepdims=True)
    centered_points = rotated_points - rotated_points.mean(axis=0, keepdims=True)
    camera_sum_squares = float(np.sum(centered_camera**2))
    denominator = float(landmarks * camera_sum_squares)
    camera_rms = float(np.sqrt(np.mean(np.sum(centered_camera**2, axis=-1)))) # RMS of the camera center deviations in raw SLAM units.
    numeric = {**common, "denominator": denominator, "camera_rms": camera_rms}
    if not np.isfinite(denominator) or not np.isfinite(camera_rms):
        return _rejected_fit("nonfinite_denominator", **numeric)
    if denominator < 1e-12:
        return _rejected_fit("degenerate_camera_window", **numeric)
    numerator = float(-np.einsum("ti,tli->", centered_camera, centered_points))
    z = float(numerator / denominator) # least-squares scale factor from raw SLAM units to meters.
    numeric.update(normal_numerator=numerator, z=z)
    if not np.isfinite(z):
        return _rejected_fit("nonfinite_scale", **numeric)
    if z <= 0.0:
        return _rejected_fit("nonpositive_scale", **numeric)
    if z < 1e-8 or z > 1e3:
        return _rejected_fit("scale_outside_broad_numeric_range", **numeric)
    residual_vectors = centered_points + z * centered_camera[:, None, :]
    residual_norms = np.linalg.norm(residual_vectors, axis=-1)
    squared_error = float(np.sum(residual_vectors**2))  # Sum of squared residuals, in m².
    rmse = float(np.sqrt(np.mean(residual_norms**2)))  # Root-mean-square residual, in meters.
    p90_residual = float(np.percentile(residual_norms, 90))  # In meters.
    degrees_of_freedom = 3 * rows * landmarks - 3 * landmarks - 1
    residual_variance = squared_error / degrees_of_freedom
    scale_se = float(np.sqrt(residual_variance / denominator))  # Standard error in meters per SLAM unit.
    relative_se = float(scale_se / abs(z))  # Dimensionless relative standard error.
    final = {
        **numeric, "rmse": rmse, "p90_residual": p90_residual,
        "relative_se": relative_se, "scale_se": scale_se,
        "degrees_of_freedom": degrees_of_freedom,
    }
    if not all(np.isfinite(final[name]) for name in ("rmse", "p90_residual", "relative_se", "scale_se")):
        return _rejected_fit("nonfinite_fit_diagnostic", **final)
    return {"accepted": True, "reason": "accepted", **final}


class FootAnchor:
    """Causal source-frame-zero observer; First2 is locked at frame 1.

    ``fusion_alpha`` is the weight per frame at 30 fps. ``fps`` is the frame
    rate of the sequence; see :func:`frame_settings`.
    """

    def __init__(
        self,
        initial_scale: float,
        fusion_alpha: float = FUSION_ALPHA,
        *,
        fps: float = REFERENCE_FPS,
        observation_clip: tuple[float, float] | None = None,
        group_mean: str = GROUP_MEANS[0],
    ) -> None:
        self.baseline = float(initial_scale)
        if not math.isfinite(self.baseline) or self.baseline <= 0.0:
            raise ValueError("baseline must be finite and strictly positive")
        fusion_alpha = float(fusion_alpha)
        if not math.isfinite(fusion_alpha) or not 0.0 <= fusion_alpha <= 1.0:
            raise ValueError("fusion_alpha must be finite and in [0, 1]")
        settings = frame_settings(fps, fusion_alpha)
        self.window, self.hold_rows = settings["window"], settings["hold_rows"]
        self.fusion_alpha, self.decay_alpha = settings["fusion_alpha"], settings["decay_alpha"]
        if group_mean not in GROUP_MEANS:
            raise ValueError(f"unsupported group mean: {group_mean}")
        self.group_mean = group_mean
        self.observation_clip = observation_clip
        self.baseline_locked = False
        self._row_count = 0
        self._previous_frame_id: int | None = None
        self._centers: deque[np.ndarray] = deque(maxlen=self.window)
        self._rotated_feet: deque[np.ndarray] = deque(maxlen=self.window)
        self._previous_observation: dict[str, Any] | None = None
        self._log_state = float(math.log(self.baseline))
        self._ever_confirmed = False
        self._stale_rows = 0
        self._previous_raw_center = np.zeros(3, dtype=np.float64)
        self._composed_center = np.zeros(3, dtype=np.float64)
        self._scale_state = self.baseline

    def lock_baseline(self, baseline: float) -> None:
        """Lock First2 after frame 0, preserving its output and window history."""
        if self._row_count != 1 or self.baseline_locked:
            raise ValueError("lock_baseline must be called once between frames 0 and 1")
        value = float(baseline)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("baseline must be finite and strictly positive")
        self.baseline = value
        self.baseline_locked = True

    def _consensus(self) -> dict[str, Any]:
        centers = np.asarray(self._centers, dtype=np.float64)
        points = np.asarray(self._rotated_feet, dtype=np.float64)
        decisions: dict[str, Any] = {}
        accepted: list[dict[str, Any]] = []
        lower, upper = SCALE_RATIO
        for group, indices in GROUPS:
            raw = _fit_group(centers, points[:, list(indices)])
            # An accepted fit has a finite, positive scale and finite diagnostics; a rejected fit keeps its own reason.
            reason: str | None = None if raw["accepted"] else raw["reason"]
            camera_rms = raw["camera_rms"]  # RMS of the camera center deviations in raw SLAM units.
            camera_rms_metric = camera_rms * self.baseline
            if reason is None:
                if camera_rms_metric < CAMERA_RMS_MIN:  # The camera must move.
                    reason = "camera_metric_rms_below_minimum"
                elif not lower <= raw["z"] / self.baseline <= upper:
                    reason = "z_over_baseline_outside_range"
                elif raw["rmse"] > RMSE_MAX:
                    reason = "rmse_exceeds_limit"
                elif raw["p90_residual"] > P90_MAX:
                    reason = "p90_residual_exceeds_limit"
                elif raw["relative_se"] > RELATIVE_SE_MAX:
                    reason = "relative_se_exceeds_limit"
            decision = {
                "accepted": reason is None,
                "reason": "accepted" if reason is None else reason,
                "z": raw["z"],
                "camera_rms_unscaled": camera_rms,
                "camera_rms_metric": camera_rms_metric,
                "rmse": raw["rmse"],
                "p90_residual": raw["p90_residual"],
                "relative_se": raw["relative_se"],
                "raw_fit": raw,
                "landmark_indices": list(indices),
            }
            decisions[group] = decision
            if reason is None:
                accepted.append({"group": group, **decision})
        common = {"group_decisions": decisions, "window": self.window}
        if not accepted: # No groups passed the acceptance criteria.
            return {"accepted": False, "reason": "no_group_passed", "z": None,
                    "physical_feet": [], "accepted_groups": [], **common}
        logs = np.log([item["z"] for item in accepted])
        if float(np.max(logs) - np.min(logs)) > math.log(GROUP_AGREEMENT_RATIO): # Accepted groups disagree on the scale by more than the allowed ratio.
            return {"accepted": False, "reason": "accepted_groups_disagree", "z": None,
                    "physical_feet": [], "accepted_groups": [item["group"] for item in accepted], **common}
        relative_se = np.asarray([float(item["relative_se"]) for item in accepted], dtype=np.float64)
        accepted_z = np.asarray([float(item["z"]) for item in accepted], dtype=np.float64)
        zero = relative_se == 0.0
        weights = zero.astype(np.float64) if np.any(zero) else 1.0 / np.square(relative_se)
        if self.group_mean == "weighted_geometric":
            z_mean = math.exp(float(np.sum(weights * logs) / np.sum(weights)))
        else:
            z_mean = float(np.sum(weights * accepted_z) / np.sum(weights))
        return {
            "accepted": True, "reason": "accepted", "z": z_mean,
            "physical_feet": sorted({"left" if item["group"].startswith("left_") else "right" for item in accepted}),
            "accepted_groups": [item["group"] for item in accepted],
            "group_weights": [float(weight) for weight in weights],
            "group_weighting": "inverse_se", **common,
        }

    def _observation(self, frame_id: int) -> dict[str, Any]:
        base = {"row_index": self._row_count, "source_frame": frame_id, "baseline": self.baseline}
        if len(self._centers) < self.window:
            reason = "insufficient_fresh_contiguous_valid_rows"
        else:
            consensus = self._consensus()
            return {**base, **consensus, "windows": {str(self.window): consensus}}
        return {**base, "accepted": False, "reason": reason, "z": None,
                "physical_feet": [], "accepted_groups": [], "group_decisions": {}, "windows": {}}

    def _confirmation(self, observation: dict[str, Any], frame_id: int) -> dict[str, Any]:
        reason: str | None = None
        feet: list[str] = []
        z: float | None = None
        previous = self._previous_observation
        if previous is None:
            reason = "no_previous_row"
        elif not previous["accepted"] or not observation["accepted"]:
            reason = "one_or_both_adjacent_rows_rejected"
        else:
            feet = sorted(set(previous["physical_feet"]) & set(observation["physical_feet"]))
            if not feet:
                reason = "adjacent_rows_do_not_share_physical_foot"
            elif abs(math.log(float(previous["z"]) / float(observation["z"]))) > math.log(CONFIRMATION_RATIO):
                reason = "adjacent_row_scales_disagree"
            else:
                z = float(math.sqrt(float(previous["z"]) * float(observation["z"])))
        return {"row_index": self._row_count, "source_frame": frame_id,
                "accepted": reason is None, "reason": "accepted" if reason is None else reason,
                "z": z, "physical_feet": feet if reason is None else []}

    def _fuse(self, confirmation: dict[str, Any], frame_id: int) -> dict[str, Any]:
        log_baseline = float(math.log(self.baseline))
        target: float | None = None
        observation_clipped = False
        if confirmation["accepted"]:
            target = float(confirmation["z"])
            if self.observation_clip is not None:
                low, high = self.observation_clip
                target = min(max(target, low * self.baseline), high * self.baseline)
                observation_clipped = target != float(confirmation["z"])
            if not self._ever_confirmed:
                self._log_state = log_baseline
            self._log_state = (1.0 - self.fusion_alpha) * self._log_state + self.fusion_alpha * math.log(target)
            self._ever_confirmed = True
            self._stale_rows = 0
            update = "confirmed_observation"
        elif not self._ever_confirmed:
            self._log_state = log_baseline
            update = "baseline_before_first_confirmation"
        else:
            self._stale_rows += 1
            if self._stale_rows > self.hold_rows:
                self._log_state = (1.0 - self.decay_alpha) * self._log_state + self.decay_alpha * log_baseline
                update = "decay_toward_baseline"
            else:
                update = "hold"
        observer_scale_state = float(math.exp(self._log_state))
        # Preserve the exact baseline until the first confirmation, avoiding
        # exp(log(baseline)) roundoff at initialization.
        self._scale_state = observer_scale_state if self._ever_confirmed else self.baseline
        return {
            "row_index": self._row_count, "source_frame": frame_id, "baseline": self.baseline,
            "confirmed": bool(confirmation["accepted"]), "confirmed_z": confirmation["z"],
            "clipped_target": target, "observation_clipped": observation_clipped,
            "update": update, "stale_rows": self._stale_rows,
            "scale_state": self._scale_state, "observer_scale_state": observer_scale_state,
        }

    def update(self, raw_center: Any, R_c2w: Any, feet: Any,
               frame_id: int) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Consume source frame 0..N-1 and scale its current camera increment.

        ``R_c2w`` rotates camera coordinates into world orientation. ``feet``
        contains six camera-coordinate landmarks in :data:`FOOT_ORDER`, in
        meters. Use a new observer for each dense, contiguous sequence.
        """
        center = _array(raw_center, (3,), "raw_center")
        rotation = _array(R_c2w, (3, 3), "R_c2w")
        if isinstance(frame_id, (bool, np.bool_)) or not isinstance(frame_id, Integral):
            raise ValueError("frame_id must be an integer")
        frame = int(frame_id)
        expected = 0 if self._previous_frame_id is None else self._previous_frame_id + 1
        if frame != expected:
            raise ValueError(f"frame_id must be consecutive from 0 (expected {expected}, got {frame}); start a new observer at a boundary")
        if frame == 1 and not self.baseline_locked:
            raise ValueError("lock_baseline must be called before frame 1")
        foot_array = _array(feet, (6, 3), "feet")
        rotated_feet = np.einsum("ij,fj->fi", rotation, foot_array)
        if not np.isfinite(rotated_feet).all():
            raise ValueError("rotated feet contain NaN or infinity")
        self._centers.append(center.copy())
        self._rotated_feet.append(rotated_feet)
        observation = self._observation(frame)
        confirmation = self._confirmation(observation, frame)
        fusion = self._fuse(confirmation, frame)
        raw_increment = center - self._previous_raw_center
        self._composed_center = self._composed_center + self._scale_state * raw_increment
        composed = self._composed_center.copy()
        diagnostics = {
            "row_index": self._row_count, "source_frame": frame, "baseline": self.baseline,
            "enabled": True, "feet_missing": False,
            "fresh_contiguous_valid_rows": len(self._centers),
            "observation": observation, "confirmation": confirmation, "fusion": fusion,
            "scale_state": self._scale_state, "raw_increment": raw_increment.copy(),
            "composed_center": composed.copy(),
        }
        # Retain only values needed for the next confirmation, not a diagnostic
        # object a caller may mutate after it has been returned.
        self._previous_observation = {"accepted": observation["accepted"], "z": observation["z"],
                                      "physical_feet": list(observation["physical_feet"])}
        self._previous_raw_center = center
        self._previous_frame_id = frame
        self._row_count += 1
        return self._scale_state, composed, diagnostics


__all__ = [
    "FOOT_ORDER", "GROUPS", "REFERENCE_FPS", "WINDOW", "FUSION_ALPHA", "RELEASE_CONFIG",
    "LEGACY_OBSERVATION_CLIP", "frame_settings", "FootAnchor",
]
