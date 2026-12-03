"""World-frame metrics, computed as in TRAM's ``scripts/emdb/run_eval.py``."""

from __future__ import annotations

import numpy as np

SEGMENT = 100


def align(target: np.ndarray, source: np.ndarray, fixed_scale: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    """Similarity (or rigid) transform with ``s R source + t`` closest to ``target``; both are (N, 3)."""
    target_mean, source_mean = target.mean(0), source.mean(0)
    y, x = target - target_mean, source - source_mean
    u, d, vh = np.linalg.svd(y.T @ x / len(target))
    sign = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vh.T) < 0:
        sign[2, 2] = -1
    rotation = u @ sign @ vh
    scale = 1.0 if fixed_scale else float(np.trace(np.diag(d) @ sign) / ((x**2).sum() / len(target)))
    return scale, rotation, target_mean - scale * rotation @ source_mean


def world_metrics(gt: np.ndarray, pred: np.ndarray, gt_orientation: np.ndarray,
                  pred_orientation: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame W-MPJPE100, WA-MPJPE100 and ERVE in millimetres and RTE in percent.

    ``gt`` and ``pred`` are (T, J, 3) world joints with the root first, and the
    orientations (T, 3, 3) body frames in the world. W-MPJPE100 aligns each
    100-frame segment on its first two frames, WA-MPJPE100 on the whole
    segment. RTE is the root error after a rigid fit over the sequence,
    relative to the ground-truth path length. ERVE is the root velocity error
    after rotating the predicted velocity by the orientation difference.
    """
    frames = len(gt)
    first_two, whole = [], []
    for start in range(0, frames - SEGMENT, SEGMENT):
        end = frames - 1 if start + 2 * SEGMENT > frames else start + SEGMENT
        g, p = gt[start:end], pred[start:end]
        s, r, t = align(g[:2].reshape(-1, 3), p[:2].reshape(-1, 3))
        first_two.append(np.linalg.norm(g - (s * p @ r.T + t), axis=-1).mean(-1))
        s, r, t = align(g.reshape(-1, 3), p.reshape(-1, 3))
        whole.append(np.linalg.norm(g - (s * p @ r.T + t), axis=-1).mean(-1))
    _, r, t = align(gt[:, 0], pred[:, 0], fixed_scale=True)
    path = np.linalg.norm(np.diff(gt[:, 0], axis=0), axis=-1).sum()
    rte = np.linalg.norm(gt[:, 0] - (pred[:, 0] @ r.T + t), axis=-1) / path * 100
    relative = gt_orientation @ np.transpose(pred_orientation, (0, 2, 1))
    velocity = np.einsum("tij,tj->ti", relative[:-1], np.diff(pred[:, 0], axis=0))
    erve = np.linalg.norm(velocity - np.diff(gt[:, 0], axis=0), axis=-1)
    return {"w_mpjpe": np.concatenate(first_two) * 1e3, "wa_mpjpe": np.concatenate(whole) * 1e3,
            "rte": rte, "erve": erve * 1e3}


def camera_ate(gt_centers: np.ndarray, centers: np.ndarray) -> float:
    """RMSE of camera centres after a rigid fit without scale, in the units of the input."""
    _, r, t = align(gt_centers, centers, fixed_scale=True)
    return float(np.sqrt(np.mean(np.sum((centers @ r.T + t - gt_centers) ** 2, axis=1))))


def trajectory_scale(source: np.ndarray, target: np.ndarray) -> float:
    """Umeyama scale that best maps the ``source`` trajectory onto ``target``."""
    x, y = source - source.mean(0), target - target.mean(0)
    u, sigma, vt = np.linalg.svd(y.T @ x / len(x))
    sign = np.eye(3)
    sign[2, 2] = np.sign(np.linalg.det(u @ vt))
    return float(np.trace(np.diag(sigma) @ sign) / (x**2).sum() * len(x))
