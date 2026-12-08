"""Run causal single-person video inference and save camera and body trajectories."""

import argparse
import csv
import json
import time
from collections import Counter
from datetime import datetime
from itertools import chain
from pathlib import Path

from .assets import checkout_root, default_assets_root


RESOURCES = Path(__file__).resolve().with_name("resources")
SLAM_PRESETS = {"standard": "base.yaml", "24gb": "base_4090.yaml"}
MOTION_WEIGHTS = Path("models/HMR_MotionAdapter_60k.pth")
DEFAULT_DETECTOR = (
    "https://dl.fbaipublicfiles.com/detectron2/ViTDet/COCO/"
    "cascade_mask_rcnn_vitdet_h/f328730692/model_final_f05665.pkl"
)
MAST3R_NAME = "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
HUMAN_KEYS = ("pred_cam", "pred_pose", "pred_shape", "pred_rotmat")
CAMERA_SUFFIX = "_images_incremental_all.txt"


def build_parser(*, prog=None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="path to a single-person video")
    parser.add_argument("--run-dir", type=Path, required=True, help="new output directory")
    add_inference_options(parser)
    parser.add_argument("--fusion-alpha", type=float,
                        help="FootAnchor fusion weight per frame at 30 fps (default: 0.05)")
    return parser


def add_inference_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-frames", type=int, help="process at most this many source frames")
    parser.add_argument("--save-scene", action="store_true", help="save the SLAM keyframe pointmaps")
    parser.add_argument("--device", choices=("cuda", "cuda:0"), default="cuda:0",
                        help="first visible GPU (select a physical GPU with CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--assets-root", type=Path, help="root containing models/, data/, and checkpoints/")
    parser.add_argument("--checkpoint", type=Path, help="MotionAdapter checkpoint")
    parser.add_argument("--motion-config", type=Path, help="custom MotionAdapter configuration")
    parser.add_argument("--smpl-root", type=Path, help="directory containing the SMPL assets")
    parser.add_argument("--detector-checkpoint", default=DEFAULT_DETECTOR, help="ViTDet checkpoint path or URL")
    parser.add_argument("--sam-checkpoint", type=Path, help="SAM ViT-H checkpoint")
    parser.add_argument("--depth-checkpoint", type=Path, help="MoGe-v2 depth checkpoint")
    slam = parser.add_mutually_exclusive_group()
    slam.add_argument("--slam-preset", choices=SLAM_PRESETS, help="bundled SLAM configuration (default: standard)")
    slam.add_argument("--slam-config", type=Path, help="custom SLAM configuration")
    parser.add_argument("--mast3r-checkpoint", type=Path, help="MASt3R checkpoint")
    parser.add_argument("--retrieval-checkpoint", type=Path, help="MASt3R-SLAM retrieval checkpoint")


def _resolve_paths(args) -> None:
    args.assets_root = Path(args.assets_root or default_assets_root()).expanduser().resolve()
    checkpoint = args.assets_root / MOTION_WEIGHTS
    if args.checkpoint is None and not checkpoint.is_file():
        source = checkout_root()
        if source is not None and (source / MOTION_WEIGHTS).is_file():
            checkpoint = source / MOTION_WEIGHTS
    if args.slam_config is None:
        args.slam_preset = args.slam_preset or "standard"
        args.slam_config = RESOURCES / SLAM_PRESETS[args.slam_preset]
    args.motion_config = args.motion_config or RESOURCES / "motion_adapter.yaml"
    paths = {
        "checkpoint": checkpoint,
        "smpl_root": args.assets_root / "data/smpl",
        "sam_checkpoint": args.assets_root / "data/pretrain/sam_vit_h_4b8939.pth",
        "depth_checkpoint": args.assets_root / "data/pretrain/mogev2_model.pt",
        "mast3r_checkpoint": args.assets_root / "checkpoints" / f"{MAST3R_NAME}.pth",
        "retrieval_checkpoint": args.assets_root / "checkpoints" / f"{MAST3R_NAME}_retrieval_trainingfree.pth",
    }
    for name, default in paths.items():
        setattr(args, name, Path(getattr(args, name) or default).expanduser().resolve())
    for name in ("run_dir", "motion_config", "slam_config"):
        setattr(args, name, Path(getattr(args, name)).expanduser().resolve())
    args.detector_checkpoint = str(args.detector_checkpoint)
    if "://" not in args.detector_checkpoint:
        args.detector_checkpoint = str(Path(args.detector_checkpoint).expanduser().resolve())
    for name in (*paths, "motion_config", "slam_config"):
        path = getattr(args, name)
        if not (path.is_dir() if name == "smpl_root" else path.is_file()):
            raise FileNotFoundError(f"{name.replace('_', ' ')}: {path}")
    codebook = args.retrieval_checkpoint.with_name(args.retrieval_checkpoint.name.rsplit("_", 1)[0] + "_codebook.pkl")
    if not codebook.is_file():
        raise FileNotFoundError(f"MASt3R-SLAM retrieval codebook: {codebook}")


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _first_two_update(anchor, frame_id, scales, center, rotation, feet, fps, fusion_alpha):
    from .observer import FootAnchor

    if frame_id == 0:
        anchor = FootAnchor(scales[0], fusion_alpha, fps=fps)
    elif frame_id == 1:
        anchor.lock_baseline((scales[0] + scales[1]) / 2)
    scale, corrected, diagnostics = anchor.update(center, rotation, feet, frame_id)
    return anchor, scale, corrected, diagnostics


def run_frames(
    args, first_frame, frames, *, name, input_path, fps, fusion_alpha=None, intrinsics=None, gt_boxes=None,
    predictions_root=None,
) -> None:
    import numpy as np
    import torch
    from moge.model.v2 import MoGeModel
    from segment_anything import SamPredictor, sam_model_registry

    from .depth import initial_scale
    from .models import load_motion_adapter
    from .models.geometry import quaternion_to_matrix
    from .observer import FUSION_ALPHA, RELEASE_CONFIG, frame_settings
    from .slam import StreamingSLAM, resize_image, write_scene
    from .video_io import heuristic_intrinsics
    from .vision import PersonDetector, fade_person, motion_batch, segment_person, select_person, soften_mask

    setup_started = time.perf_counter()
    if fusion_alpha is None:
        fusion_alpha = FUSION_ALPHA
    device = args.device
    torch.backends.cuda.matmul.allow_tf32 = True
    height, width = first_frame[1].shape[:2]
    if intrinsics is None:
        focal, principal_point = heuristic_intrinsics(width, height)
    else:
        native = np.asarray(intrinsics, dtype=np.float32)
        focal = float((native[0, 0] + native[1, 1]) / 2.0)
        principal_point = native[:2, 2]
    intrinsics_info = {"focal": focal, "center": principal_point.tolist(),
                       "rule": "0.8 * max(W, H)" if intrinsics is None else "EMDB native intrinsics"}
    detector = PersonDetector(RESOURCES / "cascade_mask_rcnn_vitdet_h_75ep.py", args.detector_checkpoint, device)
    sam = SamPredictor(sam_model_registry["vit_h"](checkpoint=str(args.sam_checkpoint)).to(device).eval())
    depth_model = MoGeModel.from_pretrained(str(args.depth_checkpoint)).to(device).eval()
    model = load_motion_adapter(args.checkpoint, args.motion_config, device, smpl_root=args.smpl_root)
    slam = StreamingSLAM(
        args.slam_config, first_frame[1].shape, args.mast3r_checkpoint, args.retrieval_checkpoint, device,
        intrinsics=intrinsics,
    )
    torch.cuda.synchronize(device)
    setup_seconds = time.perf_counter() - setup_started

    if intrinsics is not None:
        intrinsics_info["native_matrix"] = intrinsics.tolist()
        intrinsics_info["slam_frame_matrix"] = slam.intrinsics.cpu().tolist()
    config = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "input": {"name": name, "path": str(input_path), "width": width, "height": height, "fps": fps},
        "hmr": {"model": "MotionAdapter", "checkpoint": str(args.checkpoint), "checkpoint_step": model.checkpoint_step,
                "config": str(args.motion_config), "first_frame": 0, "initial_state": "empty"},
        "intrinsics": intrinsics_info,
        "footanchor": {**RELEASE_CONFIG, **frame_settings(fps, fusion_alpha), "startup_lookahead_rows": 0},
        "scale": "MoGe-v2 and SLAM depth on frames 0 and 1. Frame 0 uses s0, then baseline = (s0 + s1) / 2.",
        "device": torch.cuda.get_device_name(device),
    }
    _write_json(args.run_dir / "run_config.json", config)

    human = {key: [] for key in (*HUMAN_KEYS, "pred_trans")}
    boxes, raw_rows, final_rows, feet_rows, diagnostics, frame_rows, scene_frames = [], [], [], [], [], [], []
    scales, counts = [], Counter()
    previous_box = anchor = state = None
    loop_started = time.perf_counter()
    frame_started = loop_started
    try:
        with torch.no_grad():
            for index, rgb in chain((first_frame,), frames):
                detected, scores = detector(rgb)
                gt_box = gt_boxes[index] if gt_boxes is not None else None
                box, source, prompts = select_person(detected, scores, previous_box, index, gt_box=gt_box)
                previous_box = box
                mask = segment_person(sam, rgb, prompts, device)
                tracked = slam.step(index, fade_person(rgb, mask))
                camera = tracked["camera"]

                if index < 2:
                    scales.append(initial_scale(depth_model, rgb, tracked["depth"], mask, device))
                    if index == 1:
                        del depth_model
                        torch.cuda.empty_cache()

                batch = motion_batch(rgb, box, focal, principal_point, device)
                with torch.inference_mode():
                    out, joints, state = model.inference_step(batch, state)
                    translation = out["trans_full"]
                    # SMPL joints 19 through 24 are the left and right toes and heels in observer order.
                    feet = (joints + translation)[0, 19:25].float().cpu().numpy()
                    for key in HUMAN_KEYS:
                        human[key].append(out[key][0].cpu().numpy())
                    human["pred_trans"].append(translation[0].cpu().numpy())

                rotation = quaternion_to_matrix(torch.tensor(camera[[6, 3, 4, 5]], dtype=torch.float32)).numpy()
                anchor, scale, center, diagnostic = _first_two_update(
                    anchor, index, scales, camera[:3], rotation, feet, fps, fusion_alpha)
                raw_rows.append([scales[index] if index < 2 else anchor.baseline, *camera])
                final_rows.append([1.0, *center, *camera[3:]])
                feet_rows.append(feet)
                boxes.append((box, source))
                diagnostics.append((scale, diagnostic["observation"]["accepted"], diagnostic["confirmation"]["accepted"],
                                    diagnostic["fusion"]["update"]))
                if args.save_scene and tracked["keyframe"]:
                    faded_pixels = np.repeat(np.uint8(soften_mask(mask) > 0)[..., None] * 255, 3, axis=2)
                    pose = tracked["frame"].T_WC.data.cpu().numpy().reshape(8)
                    scene_frames.append((index, pose, resize_image(faded_pixels)[..., 0] > 0))

                now = time.perf_counter()
                counts.update((source, f"slam_{tracked['mode']}"))
                frame_rows.append((index, (now - frame_started) * 1000, tracked["mode"], int(tracked["keyframe"]), source))
                if index % 50 == 0:
                    print(f"Frame {index} | SLAM {tracked['mode']} | scale {scale:.4f}", flush=True)
                frame_started = now
        slam.stop()
        slam.check_backend()
        if args.save_scene:
            write_scene(args.run_dir / "scene/keyframes.npz", slam.keyframes, scene_frames)
    finally:
        slam.close()
    loop_seconds = frame_started - loop_started

    run_dir = args.run_dir
    predictions_root = predictions_root or run_dir
    for folder in ("human", "raw_global_pose", "final_global_pose"):
        (predictions_root / folder).mkdir(exist_ok=True)
    for folder in ("boxes", "footanchor", "timing"):
        (run_dir / folder).mkdir()
    count = len(raw_rows)
    frame_ids = np.arange(count, dtype=np.int64)
    np.savez(predictions_root / "human" / f"{name}.npz", frame_ids=frame_ids,
             **{key: np.stack(values) for key, values in human.items()})
    box_array = np.stack([box for box, _ in boxes])
    np.savez(run_dir / "boxes" / f"{name}.npz", sequence=np.asarray(name), frame_ids=frame_ids,
             boxes_xyxy=box_array[:, :4], scores=box_array[:, 4], sources=np.asarray([source for _, source in boxes]))
    np.savetxt(predictions_root / "raw_global_pose" / f"{name}{CAMERA_SUFFIX}", raw_rows, fmt="%.17g")
    np.savetxt(predictions_root / "final_global_pose" / f"{name}{CAMERA_SUFFIX}", final_rows, fmt="%.17g")
    scale_trace, observed, confirmed, updates = zip(*diagnostics)
    np.savez(run_dir / "footanchor" / f"{name}.npz", frame_ids=frame_ids, feet_camera=np.stack(feet_rows),
             scale_state=scale_trace, observation_accepted=observed, confirmation_accepted=confirmed,
             fusion_update=updates, first2_scales=scales, baseline=anchor.baseline)
    with (run_dir / "timing/frames.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("frame", "frame_ms", "slam_mode", "keyframe", "box_source"))
        writer.writerows(frame_rows)
    _write_json(run_dir / "timing/summary.json", {
        "frames": count, "device": config["device"], "setup_seconds": setup_seconds, "loop_seconds": loop_seconds,
        "fps": count / loop_seconds, "fps_including_setup": count / (setup_seconds + loop_seconds),
        "first2_scales": scales, "baseline": anchor.baseline, "counts": dict(counts),
        "peak_cuda_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30, "slam_keyframes": slam.keyframe_count,
    })
    print(f"Saved {count} frames to {run_dir}")


def predict_video(
    video: str | Path,
    run_dir: str | Path,
    *,
    max_frames: int | None = None,
    save_scene: bool = False,
    device: str = "cuda:0",
    assets_root: str | Path | None = None,
    checkpoint: str | Path | None = None,
    motion_config: str | Path | None = None,
    smpl_root: str | Path | None = None,
    detector_checkpoint: str | Path = DEFAULT_DETECTOR,
    sam_checkpoint: str | Path | None = None,
    depth_checkpoint: str | Path | None = None,
    slam_preset: str | None = None,
    slam_config: str | Path | None = None,
    mast3r_checkpoint: str | Path | None = None,
    retrieval_checkpoint: str | Path | None = None,
    fusion_alpha: float | None = None,
) -> Path:
    """Run single-person video inference on the first visible GPU and return the output directory."""
    args = argparse.Namespace(**locals())
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive")
    if device not in {"cuda", "cuda:0"}:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to select a GPU, then use device='cuda:0'")
    if slam_preset is not None and (slam_preset not in SLAM_PRESETS or slam_config is not None):
        raise ValueError("Use either a valid slam_preset or a custom slam_config")
    if fusion_alpha is not None and not 0.0 <= fusion_alpha <= 1.0:
        raise ValueError("fusion_alpha must be in [0, 1]")
    args.video = Path(video).expanduser().resolve()
    if not args.video.is_file():
        raise FileNotFoundError(f"video: {args.video}")
    _resolve_paths(args)

    import torch

    from .video_io import VideoStream

    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError("Video inference requires a CUDA-enabled GPU")
    with VideoStream(args.video, args.max_frames) as video, torch.cuda.device(device):
        first_frame = next(video, None)
        if first_frame is None:
            raise ValueError(f"No frames could be decoded from {args.video}")
        args.run_dir.mkdir(parents=True, exist_ok=False)
        run_frames(args, first_frame, video, name=args.video.stem, input_path=args.video, fps=video.fps,
                   fusion_alpha=fusion_alpha)
    return args.run_dir


def main(argv=None, *, prog=None) -> int:
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    try:
        predict_video(**vars(args))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
    return 0
