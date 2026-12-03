"""Evaluate FootAnchor on DigiDogs with three dog inputs and identical cameras.

Every dog input is placed in the world with the same SLAM camera, the same
initial scale and the same frames; only FootAnchor is switched on or off.

  prima           PRIMA SMAL meshes rescaled to the DigiDogs model's metric size
  digidogs_model  joints predicted by the DigiDogs model
  gt              ground-truth joints in the camera

A frame is scored when the dog mask is at least half of its median area over
the sequence, PRIMA and the DigiDogs model both return a dog, and SLAM is
tracking. Scores use the 14 joints every input provides. Sequences whose
camera moves less than 0.5 m are left out because their scale is unobservable.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import digidogs
from .body import DogBody, run_footanchor
from .metrics import SEGMENT, camera_ate, trajectory_scale, world_metrics
from .observer import ObserverConfig

INPUTS = {"prima": "PRIMA mesh", "digidogs_model": "DigiDogs model", "gt": "Ground truth"}
ARMS = ("without", "with")
METRICS = ("wa_mpjpe", "w_mpjpe", "rte", "erve")
# Causal smoothing of the dog before scale estimation, per input (EMA weight of the new frame, chosen on train).
PAW_SMOOTHING = {"prima": 0.1, "digidogs_model": 0.3, "gt": None}
MIN_MASK_RATIO = 0.5
SIZE_FRAMES = 30


class TooFewFrames(ValueError):
    """A sequence with too few scored frames for one 100-frame segment."""


def prima_size_ratio(prima: dict, model: dict, valid: np.ndarray) -> np.ndarray:
    """Rescale factor that gives the PRIMA dog the DigiDogs model's metric size, causally and without ground truth.

    A single image leaves size and depth ambiguous. The ratio of the model's
    pelvis depth to PRIMA's root depth is taken as the running median over
    the first 30 valid frames (1 s) and then kept constant. Scaling about the
    camera centre leaves the image projection unchanged.
    """
    names = [str(name) for name in model["names"]]
    model_depth = model["joints_cam"][:, names.index("SKEL_Pelvis"), 2]
    prima_depth = prima["joints_smal35"][:, 0, 2] + prima["translation_true_focal"][:, 2]
    usable = valid & model["valid"].astype(bool) & np.isfinite(model_depth) & (prima_depth > 0)
    ratio, seen = np.full(len(prima_depth), np.nan), []
    for t in range(len(prima_depth)):
        if usable[t] and len(seen) < SIZE_FRAMES:
            seen.append(model_depth[t] / prima_depth[t])
        if seen:
            ratio[t] = np.median(seen)
    return ratio


def build_inputs(data: dict, valid: np.ndarray) -> dict[str, tuple[DogBody, np.ndarray, np.ndarray]]:
    """Per input: the dog body, its 14 evaluation joints in the camera, and its body orientation in the camera."""
    gt, prima, model = data["gt"], data["prima"], data["digidogs_model"]
    inputs = {}

    ratio = prima_size_ratio(prima, model, valid)
    if not np.isfinite(ratio[valid]).all():
        raise ValueError("the PRIMA size ratio is undefined on a scored frame")
    s = np.nan_to_num(ratio)
    vertices, joints = prima["vertices"] * s[:, None, None], prima["joints_smal35"] * s[:, None, None]
    translation = prima["translation_true_focal"] * s[:, None]
    camera_joints = joints + translation[:, None]
    raw_joints = prima["joints_smal35"].astype(np.float64) + prima["translation_true_focal"].astype(np.float64)[:, None]
    raw_joints = np.where(valid[:, None, None], raw_joints, np.nan)
    orientation = digidogs.body_orientation(raw_joints, digidogs.SMAL_NECK, 0, 17, 21)
    orientation[~valid] = np.eye(3)
    inputs["prima"] = (DogBody.from_smal(vertices, joints, translation, valid),
                       camera_joints[:, list(digidogs.SMAL_EVAL_JOINTS)], orientation)

    names = [str(name) for name in model["names"]]
    if names[0] != "SKEL_Pelvis":
        raise ValueError("the DigiDogs model's first joint must be the pelvis")
    joints = np.nan_to_num(model["joints_cam"].astype(np.float64))
    usable = valid & model["valid"].astype(bool) & np.isfinite(model["joints_cam"]).all((1, 2))
    index = {name: k for k, name in enumerate(names)}
    inputs["digidogs_model"] = (
        DogBody.from_skeleton(joints, model["paws_cam"], [index[n] for n in digidogs.FRAME_JOINTS], usable),
        joints[:, [index[n] for n in digidogs.EVAL_JOINTS]],
        digidogs.body_orientation(joints, index["SKEL_Neck2"], 0, index["SKEL_L_Thigh"], index["SKEL_R_Thigh"]))

    names = [str(name) for name in gt["names"]]
    pelvis = names.index("SKEL_Pelvis")
    logged = np.isfinite(gt["joints_cam"]).all((0, 2))
    order = [pelvis] + [k for k in np.flatnonzero(logged) if k != pelvis]
    joints = gt["joints_cam"][:, order]
    index = {names[k]: i for i, k in enumerate(order)}
    paws_logged = np.isfinite(gt["paws_cam"]).all((1, 2))
    inputs["gt"] = (
        DogBody.from_skeleton(joints, gt["paws_cam"], [index[n] for n in digidogs.FRAME_JOINTS], valid & paws_logged),
        gt["joints_cam"][:, [names.index(n) for n in digidogs.EVAL_JOINTS]],
        digidogs.body_orientation(joints, index["SKEL_Neck1"], 0, index["SKEL_L_Thigh"], index["SKEL_R_Thigh"]))
    return inputs


def evaluate_sequence(inputs_dir: Path, frames_dir: Path, sequence: str, config: ObserverConfig | None = None,
                      gt_camera_scale: float | None = None) -> tuple[dict, dict]:
    """Score one sequence; return per-arm summaries and per-frame errors keyed ``input/arm/metric``.

    With ``gt_camera_scale``, the ground-truth camera replaces SLAM and starts
    at that multiple of its true scale: a control that isolates the scale
    estimate from SLAM errors.
    """
    data = digidogs.load_inputs(inputs_dir, frames_dir, sequence)
    gt, camera = data["gt"], data["camera"]
    area = data["mask_area"]
    valid = (data["prima"]["valid"].astype(bool) & (area >= MIN_MASK_RATIO * np.median(area))
             & camera["tracking_valid"].astype(bool) & data["digidogs_model"]["valid"].astype(bool))
    if valid.sum() <= SEGMENT:
        raise TooFewFrames(f"{sequence}: {int(valid.sum())} scored frames, more than {SEGMENT} are needed")

    centers = camera["rows"][:, 1:4].astype(float)
    rotations = Rotation.from_quat(camera["rows"][:, 4:]).as_matrix()
    estimates = camera["scale_estimates"][camera["scale_estimate_valid"].astype(bool)]
    initial_scale = float(estimates[:2].mean())
    gt_rotations, gt_centers = gt["T_c2w"][:, :3, :3], gt["T_c2w"][:, :3, 3]
    true_scale = trajectory_scale(centers, gt_centers)
    if gt_camera_scale is not None:
        centers, rotations, initial_scale, true_scale = gt_centers, gt_rotations, float(gt_camera_scale), 1.0
    frames = np.flatnonzero(valid)
    consecutive = np.diff(frames) == 1
    inputs = build_inputs(data, valid)
    _, gt_joints, gt_body_orientation = inputs["gt"]
    gt_world = np.einsum("tij,tnj->tni", gt_rotations, gt_joints) + gt_centers[:, None]
    gt_orientation = gt_rotations @ gt_body_orientation

    summary, errors = {}, {}
    for name, (body, joints, orientation) in inputs.items():
        replay = run_footanchor(body.smoothed(PAW_SMOOTHING[name]), centers, rotations, initial_scale,
                                digidogs.FPS, config)
        arms = {"without": (centers * initial_scale, np.full(len(centers), initial_scale), None),
                "with": (replay["center"], replay["scale"], int(replay["confirmed"].sum()))}
        for arm, (composed, scale, updates) in arms.items():
            world = np.einsum("tij,tnj->tni", rotations, joints) + composed[:, None]
            m = world_metrics(gt_world[frames], world[frames], gt_orientation[frames], (rotations @ orientation)[frames])
            m["erve"] = m["erve"][consecutive]
            for metric, values in m.items():
                errors[f"{name}/{arm}/{metric}"] = values
            summary[f"{name}/{arm}"] = {
                **{metric: float(values.mean()) for metric, values in m.items()},
                "updates": updates,
                "final_scale_over_true": float(scale[valid][-1] / true_scale),
                "camera_ate_m": camera_ate(gt_centers[valid], composed[valid]),
            }
    return summary, errors


def aggregate(results: dict[str, tuple[dict, dict]]) -> dict:
    """Pool per-frame errors over sequences; average camera ATE and take the median scale error per sequence."""
    table = {}
    for name in INPUTS:
        for arm in ARMS:
            key = f"{name}/{arm}"
            row = {metric: float(np.concatenate([errors[f"{key}/{metric}"] for _, errors in results.values()]).mean())
                   for metric in METRICS}
            ate = np.array([summary[key]["camera_ate_m"] for summary, _ in results.values()])
            scale_error = np.abs(np.array([summary[key]["final_scale_over_true"] for summary, _ in results.values()]) - 1)
            row.update(camera_ate_m=float(ate.mean()), camera_ate_m_median=float(np.median(ate)),
                       scale_error_pct_median=float(np.median(scale_error) * 100))
            table[key] = row
    return table


def format_table(table: dict, title: str) -> str:
    lines = [f"### {title}", "",
             "| Dog input | FootAnchor | WA-MPJPE100 (mm) | W-MPJPE100 (mm) | RTE (%) | ERVE (mm/frame) "
             "| Camera ATE (m) | Scale error (median) |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, label in INPUTS.items():
        for arm in ARMS:
            row = table[f"{name}/{arm}"]
            lines.append(f"| {label} | {'yes' if arm == 'with' else 'no'} | {row['wa_mpjpe']:.1f} | {row['w_mpjpe']:.1f} "
                         f"| {row['rte']:.2f} | {row['erve']:.1f} | {row['camera_ate_m']:.2f} "
                         f"| {row['scale_error_pct_median']:.0f}% |")
    return "\n".join(lines) + "\n"


def _evaluate(task):
    inputs, frames, sequence, gt_camera_scale = task
    try:
        return sequence, evaluate_sequence(inputs, frames, sequence, gt_camera_scale=gt_camera_scale)
    except TooFewFrames as error:
        print(f"Skipping {error}", flush=True)
        return sequence, None


def main(argv=None, *, prog=None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True, help="folder with <sequence>_{gt,prima,digidogs_model,camera}.npz")
    parser.add_argument("--frames", type=Path, required=True, help="folder with <sequence>/masks from the frames step")
    parser.add_argument("--splits", type=Path, default=digidogs.SPLITS, help="folder with {train,val,test}.txt")
    parser.add_argument("--split", choices=("train", "val", "test", "unseen"), default="unseen",
                        help="unseen is val and test together, as reported in the paper")
    parser.add_argument("--sequences", nargs="+", metavar="ID", help="evaluate these sequences instead of a split")
    parser.add_argument("--gt-camera-scale", type=float, metavar="FACTOR",
                        help="control: use the ground-truth camera, starting at FACTOR times its true scale")
    parser.add_argument("--out", type=Path, required=True, help="new output folder")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    if args.sequences:
        selection, label = sorted(digidogs.sequence_name(s) for s in args.sequences), "selected sequences"
    else:
        selection, label = digidogs.read_split(args.splits, args.split), args.split
    moving, static = [], []
    for sequence in selection:
        gt = np.load(args.inputs / f"{sequence}_gt.npz")
        (static if digidogs.is_static(gt) else moving).append(sequence)
    print(f"{label}: {len(moving)} sequences, {len(static)} static-camera sequences left out", flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    tasks = [(args.inputs, args.frames, sequence, args.gt_camera_scale) for sequence in moving]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = {sequence: result for sequence, result in pool.map(_evaluate, tasks) if result is not None}

    (args.out / "sequences").mkdir()
    for sequence, (summary, errors) in sorted(results.items()):
        (args.out / "sequences" / f"{sequence}.json").write_text(json.dumps(summary, indent=1) + "\n")
        np.savez_compressed(args.out / "sequences" / f"{sequence}_errors.npz", **errors)
    table = aggregate(results)
    camera = "SLAM camera" if args.gt_camera_scale is None else f"ground-truth camera at {args.gt_camera_scale:g}x its scale"
    text = format_table(table, f"DigiDogs {label}, {len(results)} moving-camera sequences, {camera}")
    (args.out / "table.md").write_text(text)
    (args.out / "table.json").write_text(json.dumps({"selection": label, "gt_camera_scale": args.gt_camera_scale,
                                                     "sequences": sorted(results),
                                                     "static_left_out": static, "table": table}, indent=1) + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
