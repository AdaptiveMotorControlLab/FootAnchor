"""Frame-by-frame tracking with the MASt3R-SLAM frontend and loop backend."""

import threading
import time
from pathlib import Path

import lietorch
import numpy as np
import torch
import torch.multiprocessing as mp
from PIL import Image
from mast3r_slam.config import config, load_config
from mast3r_slam.frame import Frame, Mode, SharedKeyframes, SharedStates
from mast3r_slam.global_opt import FactorGraph
from mast3r_slam.lietorch_utils import as_SE3
from mast3r_slam.mast3r_utils import (
    ImgNorm,
    _resize_pil_image,
    load_mast3r,
    load_retriever,
    mast3r_inference_mono,
)
from mast3r_slam.tracker import FrameTracker


def resize_image(rgb: np.ndarray) -> np.ndarray:
    """Apply MASt3R's resize and centre crop to a uint8 RGB image."""
    image = _resize_pil_image(Image.fromarray(rgb), 512)
    width, height = image.size
    cx, cy = width // 2, height // 2
    half_width, half_height = (2 * cx // 16) * 8, (2 * cy // 16) * 8
    if width == height:
        half_height = 3 * half_width / 4
    return np.array(image.crop((cx - half_width, cy - half_height, cx + half_width, cy + half_height)))


def _relocalize(frame, keyframes, graph, retrieval) -> bool:
    settings = config["retrieval"]
    with keyframes.lock:
        matches = retrieval.update(frame, add_after_query=False, k=settings["k"], min_thresh=settings["min_thresh"])
        if not matches:
            return False
        keyframes.append(frame)
        index = len(keyframes) - 1
        accepted = graph.add_factors(
            [index] * len(matches), list(matches), config["reloc"]["min_match_frac"],
            is_reloc=config["reloc"]["strict"],
        )
        if not accepted:
            keyframes.pop_last()
            return False
        retrieval.update(frame, add_after_query=True, k=settings["k"], min_thresh=settings["min_thresh"])
        keyframes.T_WC[index] = keyframes.T_WC[matches[0]].clone()
        if config["use_calib"]:
            graph.solve_GN_calib()
        else:
            graph.solve_GN_rays()
        return True


class StreamingSLAM:
    def __init__(
        self, config_path: Path, image_shape, weights: Path, retrieval_weights: Path, device: str,
        *, intrinsics=None,
    ) -> None:
        load_config(str(config_path))
        if config["dataset"]["img_downsample"] != 1:
            raise ValueError("FootAnchor requires img_downsample: 1")
        if config["use_calib"] and intrinsics is None:
            raise ValueError("Calibrated SLAM requires native camera intrinsics")
        config["use_calib"] = intrinsics is not None
        self.intrinsics = None
        if intrinsics is not None:
            from mast3r_slam.dataloader import Intrinsics

            image_height, image_width = image_shape[:2]
            calibration = [intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]]
            calibration = Intrinsics.from_calib(512, image_width, image_height, calibration)
            self.intrinsics = torch.as_tensor(calibration.K_frame, dtype=torch.float32, device=device)
        self.device = device
        self.model = load_mast3r(path=str(weights), device=device).eval()
        height, width = resize_image(np.zeros(image_shape, dtype=np.uint8)).shape[:2]
        self.manager = mp.get_context("spawn").Manager()
        self.keyframes = SharedKeyframes(
            self.manager, height, width, buffer=config["tracking"]["max_keyframes"], device=device
        )
        if self.intrinsics is not None:
            self.keyframes.set_intrinsics(self.intrinsics)
        self.states = SharedStates(self.manager, height, width, device=device)
        self.tracker = FrameTracker(self.model, self.keyframes, device)
        self.keyframe_count = 0
        self.backend_error = None
        self.stop_requested = threading.Event()
        self.backend = threading.Thread(target=self._run_backend, args=(retrieval_weights,), daemon=True)
        self.backend.start()

    def _run_backend(self, weights: Path) -> None:
        try:
            with torch.no_grad(), torch.cuda.device(self.device):
                self._optimize(weights)
        except Exception as error:
            self.backend_error = error

    def _optimize(self, weights: Path) -> None:
        states, keyframes = self.states, self.keyframes
        graph = FactorGraph(self.model, keyframes, self.intrinsics, self.device)
        retrieval = load_retriever(self.model, retriever_path=str(weights), device=self.device)
        settings = config["retrieval"]
        while not self.stop_requested.is_set():
            mode = states.get_mode()
            if mode == Mode.INIT or states.is_paused():
                time.sleep(0.01)
                continue
            if mode == Mode.RELOC:
                if _relocalize(states.get_frame(), keyframes, graph, retrieval):
                    states.set_mode(Mode.TRACKING)
                states.dequeue_reloc()
                continue
            with states.lock:
                index = states.global_optimizer_tasks[0] if states.global_optimizer_tasks else None
            if index is None:
                time.sleep(0.01)
                continue
            matches = retrieval.update(
                keyframes[index], add_after_query=True, k=settings["k"], min_thresh=settings["min_thresh"]
            )
            neighbors = set([index - 1] if index > 0 else [])
            neighbors.update(matches)
            neighbors.discard(index)
            if neighbors:
                graph.add_factors(list(neighbors), [index] * len(neighbors), config["local_opt"]["min_match_frac"])
            with states.lock:
                states.edges_ii[:] = graph.ii.cpu().tolist()
                states.edges_jj[:] = graph.jj.cpu().tolist()
            if self.intrinsics is not None:
                graph.solve_GN_calib()
            else:
                graph.solve_GN_rays()
            with states.lock:
                if states.global_optimizer_tasks:
                    states.global_optimizer_tasks.pop(0)

    def check_backend(self) -> None:
        if self.backend_error is not None:
            raise RuntimeError("SLAM backend failed") from self.backend_error

    def step(self, frame_id: int, image: np.ndarray) -> dict:
        self.check_backend()
        mode = self.states.get_mode()
        pose = lietorch.Sim3.Identity(1, device=self.device) if frame_id == 0 else self.states.get_frame().T_WC
        rgb = resize_image(image)
        shape = torch.tensor([rgb.shape[:2]], device=self.device, dtype=torch.int32)
        frame = Frame(
            frame_id, ImgNorm(Image.fromarray(rgb))[None].to(self.device),
            shape, shape.clone(), torch.from_numpy(rgb) / 255.0, pose,
        )

        add_keyframe = mode == Mode.INIT
        if mode in (Mode.INIT, Mode.RELOC):
            frame.update_pointmap(*mast3r_inference_mono(self.model, frame))
        if mode == Mode.INIT:
            self.keyframes.append(frame)
            self.keyframe_count += 1
            self.states.queue_global_optimization(len(self.keyframes) - 1)
            self.states.set_mode(Mode.TRACKING)
            self.states.set_frame(frame)
        elif mode == Mode.TRACKING:
            add_keyframe, _, try_relocate = self.tracker.track(frame)
            if try_relocate:
                self.states.set_mode(Mode.RELOC)
            self.states.set_frame(frame)
        elif mode == Mode.RELOC:
            self.states.set_frame(frame)
            self.states.queue_reloc()
            while config["single_thread"]:
                self.check_backend()
                with self.states.lock:
                    if self.states.reloc_sem.value == 0:
                        break
                time.sleep(0.01)
        else:
            raise RuntimeError(f"Invalid SLAM mode: {mode}")

        depth = None if frame.X_canon is None else frame.X_canon[:, 2].cpu().numpy().reshape(rgb.shape[:2])
        camera = as_SE3(frame.T_WC).data.numpy().reshape(-1).astype(np.float64)
        if add_keyframe and mode != Mode.INIT:
            self.keyframes.append(frame)
            self.states.queue_global_optimization(len(self.keyframes) - 1)
            self.keyframe_count += 1
            while config["single_thread"]:
                self.check_backend()
                with self.states.lock:
                    if not self.states.global_optimizer_tasks:
                        break
                time.sleep(0.01)
        self.check_backend()
        return {"mode": mode.name.lower(), "keyframe": add_keyframe, "frame": frame, "depth": depth, "camera": camera}

    def stop(self) -> None:
        self.stop_requested.set()
        self.backend.join(timeout=30)
        if self.backend.is_alive():
            raise RuntimeError("SLAM backend did not stop within 30 seconds")

    def close(self) -> None:
        try:
            if not self.stop_requested.is_set():
                self.stop()
        finally:
            self.manager.shutdown()


def write_scene(path: Path, keyframes, inserts) -> None:
    """Export camera-frame keyframe pointmaps on a strided image grid."""
    with keyframes.lock:
        count, height, width = len(keyframes), keyframes.h, keyframes.w
        slots = {frame_id: i for i, frame_id in enumerate(keyframes.dataset_idx[:count].tolist())}
        rows = [slots[frame_id] for frame_id, _, _ in inserts]
        points = keyframes.X[rows].reshape(-1, height, width, 3)
        confidence = (keyframes.C[rows, :, 0] / keyframes.N[rows, None]).reshape(-1, height, width)
        colors = keyframes.uimg[rows]
    stride = 2
    path.parent.mkdir()
    np.savez_compressed(
        path,
        frame_ids=np.asarray([frame_id for frame_id, _, _ in inserts], dtype=np.int64),
        sim3=np.stack([pose for _, pose, _ in inserts]).astype(np.float64),
        points=points[:, ::stride, ::stride].cpu().numpy(),
        conf=confidence[:, ::stride, ::stride].cpu().numpy().astype(np.float16),
        colors=np.rint(colors[:, ::stride, ::stride].numpy() * 255).astype(np.uint8),
        human=np.stack([mask for _, _, mask in inserts])[:, ::stride, ::stride],
        stride=np.asarray(stride),
    )
