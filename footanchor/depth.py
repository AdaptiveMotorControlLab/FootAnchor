"""Estimate the initial metric camera scale from unmasked scene depth."""

import numpy as np


def _resize_mask(mask, shape):
    import torch
    import torch.nn.functional as F

    if mask.shape == tuple(shape):
        return mask
    value = torch.from_numpy(mask).float()[None, None]
    resized = F.interpolate(value, size=shape, mode="bilinear", align_corners=False)
    return resized[0, 0].numpy() > 1e-4


def initial_scale(model, rgb, slam_depth, mask, device) -> float:
    import cv2
    import torch
    from torchmin import minimize

    if slam_depth is None:
        raise RuntimeError("SLAM did not estimate depth for an initial frame")
    image = torch.from_numpy(rgb.astype(np.float32) / 255.0).to(device).permute(2, 0, 1)
    with torch.inference_mode():
        metric = model.infer(image)["depth"].squeeze().cpu().numpy().copy()
    slam = slam_depth.copy()
    slam[_resize_mask(mask, slam.shape)] = 0.0
    metric[_resize_mask(mask, metric.shape)] = np.inf
    slam = cv2.resize(slam, metric.shape[::-1], interpolation=cv2.INTER_LINEAR)

    epsilon = np.finfo(slam.dtype).eps
    ratios = metric / np.where(slam > 0, slam, epsilon)
    valid_metric = (metric > epsilon) & (metric < 10)
    scale = np.median(ratios[valid_metric])
    for _ in range(10):
        scaled = slam * scale
        valid = valid_metric & (slam > epsilon) & (scaled > epsilon) & (scaled < 10)
        if not valid.any():
            raise RuntimeError("Unable to align initial scene depths. Use a video with a visible background.")
        scale = np.median(ratios[valid])

    measured = torch.from_numpy(metric[valid])
    estimated = torch.from_numpy(slam[valid])

    def loss(value):
        squared = (estimated * value - measured).square()
        return (0.25 * squared / (0.25 + squared)).mean()

    with torch.enable_grad():
        fitted = minimize(loss, torch.tensor([scale]), method="bfgs").x.item()
    if not np.isfinite(fitted) or fitted <= 0:
        raise RuntimeError(f"Invalid initial camera scale: {fitted}")
    return fitted
