"""Person detection, masking, and the MotionAdapter image crop."""

from pathlib import Path

import numpy as np

CROP_SIZE = 256
BOX_DILATION = 1.2


class PersonDetector:
    """ViTDet-H person detections using the original camera pipeline's color order."""

    def __init__(self, config: Path, checkpoint: str, device: str) -> None:
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import LazyConfig, instantiate

        cfg = LazyConfig.load(str(config))
        self.model = instantiate(cfg.model)
        DetectionCheckpointer(self.model).load(checkpoint)
        self.model.to(device).eval()
        self.augmentation = instantiate(cfg.augmentation)

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch
        from detectron2.data.transforms import AugInput

        height, width = rgb.shape[:2]
        image = rgb[:, :, ::-1]
        resized = self.augmentation(AugInput(image)).apply_image(image)
        tensor = torch.as_tensor(resized.astype(np.float32).transpose(2, 0, 1))
        with torch.inference_mode(), torch.autocast("cuda"):
            instances = self.model([{"image": tensor, "height": height, "width": width}])[0]["instances"]
            keep = (instances.pred_classes == 0) & (instances.scores > 0.5)
            return instances.pred_boxes.tensor[keep].cpu().numpy(), instances.scores[keep].cpu().numpy()


def select_person(boxes: np.ndarray, scores: np.ndarray, previous_box, frame_id: int, *, gt_box=None):
    """Return the largest eligible box, its source, and the SAM prompts."""
    widths, heights = (boxes[:, 2:] - boxes[:, :2]).T
    ranked = np.argsort(widths * heights)[::-1]
    ranked = ranked[np.maximum(widths[ranked], heights[ranked]) > 100]
    if len(ranked):
        index = ranked[0]
        return np.r_[boxes[index], scores[index]].astype(np.float32), "detector", boxes
    if gt_box is not None:
        if np.any(gt_box[2:] <= gt_box[:2]):
            raise ValueError(f"Frame {frame_id}: no eligible detection and the EMDB fallback box is empty")
        fallback = np.r_[gt_box, 1.0].astype(np.float32)
        return fallback, "gt_fallback", fallback[None, :4]
    if previous_box is None:
        raise RuntimeError(f"Frame {frame_id}: no person detected in the first frame")
    return previous_box, "previous_box", previous_box[None, :4]


def segment_person(sam, rgb: np.ndarray, prompts: np.ndarray, device: str) -> np.ndarray:
    import torch

    with torch.inference_mode(), torch.autocast("cuda"):
        # Keep the channel order used when preparing the reference SLAM trajectories.
        sam.set_image(rgb, image_format="BGR")
        prompt_boxes = sam.transform.apply_boxes_torch(torch.tensor(prompts, device=device), rgb.shape[:2])
        masks, _, _ = sam.predict_torch(
            point_coords=None, point_labels=None, boxes=prompt_boxes, multimask_output=False
        )
        return (masks.cpu().squeeze(1).sum(dim=0) > 0).numpy()


def soften_mask(mask: np.ndarray) -> np.ndarray:
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilated = cv2.dilate(mask.astype(np.float32), kernel, iterations=3)
    return cv2.GaussianBlur(dilated, (15, 15), 5.0)


def fade_person(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    image = rgb.astype(np.float32) / 255.0
    if mask.any():
        image = image * (1.0 - soften_mask(mask)[..., None])
    return np.uint8(image * 255)


def _crop(rgb: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    """Apply the reference square crop, including zero padding beyond the image."""
    from skimage.transform import resize

    side = 200 * scale + 1e-6
    transform = np.eye(3)
    transform[0, 0] = CROP_SIZE / side
    transform[1, 1] = CROP_SIZE / side
    transform[0, 2] = CROP_SIZE * (-float(center[0]) / side + 0.5)
    transform[1, 2] = CROP_SIZE * (-float(center[1]) / side + 0.5)
    inverse = np.linalg.inv(transform)
    left, top = (inverse @ [0, 0, 1])[:2].astype(int)
    right, bottom = (inverse @ [CROP_SIZE, CROP_SIZE, 1])[:2].astype(int)
    crop = np.zeros((bottom - top, right - left, 3))
    x0, x1 = max(0, left), min(rgb.shape[1], right)
    y0, y1 = max(0, top), min(rgb.shape[0], bottom)
    crop[y0 - top:y1 - top, x0 - left:x1 - left] = rgb[y0:y1, x0:x1]
    return resize(crop, (CROP_SIZE, CROP_SIZE)).astype(np.uint8)


def motion_batch(rgb, box, focal, principal_point, device):
    import torch
    from torchvision.transforms import Compose, Normalize, ToTensor

    x, y, right, bottom = box[:4]
    width, height = right - x, bottom - y
    center = np.asarray([x + width / 2, y + height / 2], dtype=np.float32)
    scale = np.float32(max(width, height) / 200) * BOX_DILATION
    crop = _crop(rgb, center, scale)
    normalize = Compose([ToTensor(), Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    return {
        "img": normalize(crop)[None].to(device),
        "center": torch.tensor(center, dtype=torch.float32, device=device)[None],
        "scale": torch.tensor(scale, dtype=torch.float32, device=device)[None],
        "img_focal": torch.tensor(focal, dtype=torch.float32, device=device)[None],
        "img_center": torch.tensor(principal_point, dtype=torch.float32, device=device)[None],
    }
