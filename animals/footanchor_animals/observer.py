"""Causal camera-scale refinement from the paws of a quadruped.

The human FootAnchor fits one scale per short window in which a foot is
assumed to be planted. A swing paw of a quadruped moves at a nearly constant
velocity relative to the camera, which also fits that model, so the window
test cannot reject it. Here a paw contributes only while it is in stance (see
:mod:`footanchor_animals.stance`), and each uninterrupted stance episode has
its own world anchor. With ``q`` a paw rotated into world axes and ``C`` the
unscaled camera centre, every stance sample satisfies ``q + s C = anchor``,
so the scale ``s`` is the weighted least-squares slope over all samples after
centring them within their episode. Episodes of the last few seconds are
pooled. An accepted estimate updates the scale state by a bounded step in log
space, and each camera increment is integrated with the current scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .stance import StanceConfig

# Sample weights are expressed in frames of a 25 fps reference clock.
WEIGHT_RATE = 25.0


@dataclass(frozen=True)
class ObserverConfig:
    """Settings of the released dog observer, chosen on the DigiDogs training split."""

    horizon: float = 12.0
    """Seconds of stance samples kept in the pool."""
    max_episode_weight: float = 0.5
    """Weight cap of one stance episode, in seconds."""
    max_paw_weight: float = 2.0
    """Weight cap of all episodes of one paw, in seconds."""
    min_samples: int = 3
    """Samples an episode needs before it enters the fit."""
    excitation_min: float = 0.02
    """Minimum metric camera motion within the pooled episodes, in body lengths."""
    residual_ratio_max: float = 0.20
    """Maximum fit residual, in body lengths."""
    candidate_ratio_bounds: tuple[float, float] = (0.25, 4.0)
    """A fitted scale outside these multiples of the initial scale is rejected."""
    scale_ratio_bounds: tuple[float, float] = (0.5, 1.45)
    """Observations and the scale state are clipped to these multiples of the initial scale."""
    fusion_alpha: float = 0.5
    """Log-space gain of one update at the reference frame rate."""
    max_log_step: float = 0.08
    """Largest change of the log scale in one update at the reference frame rate."""
    fusion_reference_fps: float = 25.0
    confidence_min: float = 0.2
    """Minimum stance confidence for a paw sample."""
    gap_time_factor: float = 1.5
    """A step longer than this many frame periods ends every episode."""
    log_innovation_min: float = 1e-6
    stance: StanceConfig = field(default_factory=StanceConfig)

    def __post_init__(self) -> None:
        if not 0 < self.max_episode_weight <= self.max_paw_weight <= self.horizon:
            raise ValueError("require 0 < max_episode_weight <= max_paw_weight <= horizon")
        if self.min_samples < 2:
            raise ValueError("min_samples must be at least 2")
        for name in ("candidate_ratio_bounds", "scale_ratio_bounds"):
            low, high = getattr(self, name)
            if not 0 < low <= 1 <= high or low == high:
                raise ValueError(f"{name} must be ordered positive bounds around 1")
        if not 0 < self.fusion_alpha <= 1 or self.max_log_step <= 0:
            raise ValueError("fusion_alpha must be in (0, 1] and max_log_step positive")
        if self.gap_time_factor <= 1:
            raise ValueError("gap_time_factor must exceed 1")


@dataclass
class _Episode:
    paw: int
    rows: list[dict] = field(default_factory=list)
    closed: bool = False


class QuadrupedFootAnchor:
    """Streaming observer for one video, fed every frame in order.

    ``initial_scale`` converts SLAM units to metres (First2 in the paper). Call
    :meth:`update` once per frame, including frames without a dog.
    """

    def __init__(self, initial_scale: float, fps: float, config: ObserverConfig | None = None) -> None:
        self.baseline, self.fps = float(initial_scale), float(fps)
        if not (math.isfinite(self.baseline) and self.baseline > 0 and math.isfinite(self.fps) and self.fps > 0):
            raise ValueError("initial_scale and fps must be positive and finite")
        self.config = config or ObserverConfig()
        self.scale = self.baseline
        self.center = np.zeros(3)
        self._active: list[_Episode | None] = [None] * 4
        self._episodes: list[_Episode] = []
        self._previous_frame: int | None = None
        self._previous_time: float | None = None
        self._previous_raw_center: np.ndarray | None = None
        self.updates = 0

    def update(self, *, frame_id: int, timestamp: float, raw_center: np.ndarray, rotation: np.ndarray,
               paws: np.ndarray | None, body_scale: float | None, stance: np.ndarray) -> dict:
        """Consume one frame and return its scale and metric camera centre.

        ``raw_center`` is the unscaled SLAM camera centre and ``rotation`` the
        camera-to-world rotation. ``paws`` are the four metric camera-space
        paws in the order of :data:`footanchor_animals.body.PAW_ORDER` (None
        when no dog is visible), and ``stance`` their stance confidence.
        """
        config = self.config
        frame, time = int(frame_id), float(timestamp)
        if self._previous_frame is not None and (frame <= self._previous_frame or time <= self._previous_time):
            raise ValueError("frames and timestamps must increase strictly")
        c = np.asarray(raw_center, dtype=float)
        r = np.asarray(rotation, dtype=float)
        if c.shape != (3,) or r.shape != (3, 3) or not np.isfinite(c).all() or not np.isfinite(r).all():
            raise ValueError("camera centre and rotation must be finite (3,) and (3, 3) arrays")
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-5, rtol=0) or not np.isclose(np.linalg.det(r), 1.0, atol=1e-5, rtol=0):
            raise ValueError("rotation must be a proper rotation matrix")
        points = np.full((4, 3), np.nan) if paws is None else np.asarray(paws, dtype=float)
        available = np.isfinite(points).all(axis=1)
        size = float(body_scale) if available.any() else 1.0
        if not math.isfinite(size) or size <= 0:
            raise ValueError("a visible dog needs a positive body scale")
        confidence = np.asarray(stance, dtype=float)

        dt = 1 / self.fps if self._previous_time is None else time - self._previous_time
        if self._previous_frame is not None and (frame != self._previous_frame + 1
                                                 or dt > config.gap_time_factor / self.fps + 1e-9):
            for paw in range(4):
                self._close(paw)
        world_paws = points @ r.T
        new_samples = self._add_samples(frame, time, dt, c, world_paws, size, available, confidence)
        pool = self._pool(time)

        information = self.baseline * self.baseline * pool["denominator"]
        excitation = math.sqrt(max(0.0, information))
        raw_scale = candidate = None
        accepted = False
        if pool["denominator"] > 1e-20 and excitation >= config.excitation_min:
            raw_scale = -pool["cross"] / pool["denominator"]
            low, high = config.candidate_ratio_bounds
            if math.isfinite(raw_scale) and raw_scale > 0 and low <= raw_scale / self.baseline <= high:
                low, high = config.scale_ratio_bounds
                candidate = float(np.clip(raw_scale, self.baseline * low, self.baseline * high))
                squared = max(0.0, pool["point_variance"] + 2 * candidate * pool["cross"]
                              + candidate * candidate * pool["denominator"])
                residual = math.sqrt(squared / max(pool["temporal_weight"], 1e-20))
                accepted = residual <= config.residual_ratio_max
        confirmed = bool(accepted and new_samples
                         and abs(math.log(candidate / self.scale)) > config.log_innovation_min)
        if confirmed:
            frame_period = min(dt, 1 / self.fps)
            alpha = 1 - (1 - config.fusion_alpha) ** (frame_period * config.fusion_reference_fps)
            step = config.max_log_step * frame_period * config.fusion_reference_fps
            self.scale *= math.exp(float(np.clip(alpha * math.log(candidate / self.scale), -step, step)))
            low, high = config.scale_ratio_bounds
            self.scale = float(np.clip(self.scale, self.baseline * low, self.baseline * high))
            self.updates += 1
        increment = c if self._previous_raw_center is None else c - self._previous_raw_center
        self.center = self.center + self.scale * increment
        self._previous_frame, self._previous_time, self._previous_raw_center = frame, time, c.copy()
        return {"scale": self.scale, "center": self.center.copy(), "observed": accepted, "confirmed": confirmed,
                "candidate": candidate, "raw_scale": raw_scale}

    def _close(self, paw: int) -> None:
        if self._active[paw] is not None:
            self._active[paw].closed = True
            self._active[paw] = None

    def _add_samples(self, frame, time, dt, center, world_paws, size, available, confidence) -> int:
        """Append the stance paws of this frame; return how many add camera motion within their episode."""
        config = self.config
        informative = 0
        for paw in range(4):
            if not (available[paw] and confidence[paw] >= config.confidence_min):
                self._close(paw)
                continue
            if self._active[paw] is None:
                self._active[paw] = _Episode(paw)
                self._episodes.append(self._active[paw])
            weight = float(confidence[paw]) * min(dt, 1 / self.fps) * WEIGHT_RATE
            history = [row for row in self._active[paw].rows if row["time"] >= time - config.horizon - 1e-12]
            if len(history) + 1 >= config.min_samples:
                old_weights = np.asarray([row["weight"] / row["body_scale"] ** 2 for row in history])
                old_centers = np.asarray([row["center"] for row in history])
                new_weight = weight / (size * size)
                old_sum = float(old_weights.sum())
                old_mean = np.sum(old_weights[:, None] * old_centers, axis=0) / old_sum
                gain = new_weight * old_sum / (new_weight + old_sum) * float(np.sum((center - old_mean) ** 2))
                if gain * self.baseline * self.baseline > 1e-20:
                    informative += 1
            self._active[paw].rows.append({"frame": frame, "time": time, "center": center.copy(),
                                           "paw": world_paws[paw].copy(), "body_scale": size, "weight": weight})
        return informative

    def _pool(self, time: float) -> dict:
        """Weighted, episode-centred normal equations of all retained stance samples."""
        config = self.config
        cutoff = time - config.horizon
        kept = []
        for episode in self._episodes:
            episode.rows = [row for row in episode.rows if row["time"] >= cutoff - 1e-12]
            if episode.rows or not episode.closed:
                kept.append(episode)
        self._episodes = kept
        terms, paw_weight = [], np.zeros(4)
        for episode in self._episodes:
            rows = episode.rows
            if len(rows) < config.min_samples:
                continue
            c = np.asarray([row["center"] for row in rows])
            q = np.asarray([row["paw"] for row in rows])
            temporal = np.asarray([row["weight"] for row in rows])
            size = np.asarray([row["body_scale"] for row in rows])
            cap = min(1.0, config.max_episode_weight * WEIGHT_RATE / float(temporal.sum()))
            w = temporal / (size * size)
            w *= cap
            dc = c - np.sum(w[:, None] * c, axis=0) / w.sum()
            dq = q - np.sum(w[:, None] * q, axis=0) / w.sum()
            capped = float(temporal.sum()) * cap
            terms.append((episode.paw, {
                "denominator": float(np.sum(w * np.sum(dc * dc, axis=1))),
                "cross": float(np.sum(w * np.sum(dc * dq, axis=1))),
                "point_variance": float(np.sum(w * np.sum(dq * dq, axis=1))),
                "temporal_weight": capped,
            }))
            paw_weight[episode.paw] += capped
        pool = dict.fromkeys(("denominator", "cross", "point_variance", "temporal_weight"), 0.0)
        for paw, term in terms:
            cap = min(1.0, config.max_paw_weight * WEIGHT_RATE / paw_weight[paw])
            for key in pool:
                pool[key] += term[key] * cap
        return pool
