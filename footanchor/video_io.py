"""Sequential RGB video decoding and intrinsics estimation."""

from pathlib import Path

import numpy as np


class VideoStream:
    def __init__(self, path: Path, max_frames: int | None = None) -> None:
        import cv2

        if not path.is_file():
            raise FileNotFoundError(path)
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Cannot open video: {path}")
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if np.isfinite(fps) and fps > 0 else 30.0
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.max_frames = max_frames
        self._cv2 = cv2
        self._frame_id = 0

    def __iter__(self):
        return self

    def __next__(self) -> tuple[int, np.ndarray]:
        if self.max_frames is not None and self._frame_id >= self.max_frames:
            raise StopIteration
        ok, bgr = self.capture.read()
        if not ok:
            raise StopIteration
        frame_id = self._frame_id
        self._frame_id += 1
        return frame_id, self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.capture.release()


def heuristic_intrinsics(width: int, height: int) -> tuple[float, np.ndarray]:
    """Estimate a focal length and principal point in pixels."""
    return 0.8 * max(width, height), np.asarray([width / 2, height / 2], dtype=np.float32)
