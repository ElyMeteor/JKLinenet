"""Whole-page sliding-window inference (FP32, Hann-window blending)."""
from __future__ import annotations

import numpy as np
import torch

from .geometry import compute_roi_box, page_scale_and_pad
from .model import JKLinenet


def _hann_window_2d(size: int = 512) -> np.ndarray:
    w1d = np.hanning(size + 2)[1:-1].astype(np.float32)
    return np.outer(w1d, w1d)


def _sliding_positions(length: int, win: int = 512, stride: int = 384) -> list[int]:
    if length <= win:
        return [0]
    pos = list(range(0, length - win + 1, stride))
    if pos[-1] != length - win:
        pos.append(length - win)
    return pos


@torch.no_grad()
def infer_whole_page(
    model: JKLinenet,
    img_hwc_u8: np.ndarray,
    device: str | torch.device = "cuda:0",
    win: int = 512,
    stride: int = 384,
    style: float = 0.0,
    window_batch: int = 1,
) -> np.ndarray:
    """Run JKLinenet over a whole page; returns an ink probability map (H, W) in [0, 1].

    The page stream (E_sem_page) is encoded once at long side 320; the high-resolution
    stream is evaluated in 512x512 windows with Hann blending. ``style`` 0.0 selects the
    default selective line style, 1.0 the exhaustive style.
    """
    if win % 32 or stride <= 0:
        raise ValueError("win must be a multiple of 32 and stride must be positive")
    model.eval()
    dev = torch.device(device)
    H, W = img_hwc_u8.shape[:2]

    x_page, _ = page_scale_and_pad(img_hwc_u8, long_side=320, fixed_square=320)
    x_page = x_page.unsqueeze(0).to(device=dev, dtype=torch.float32)
    page_feat = model.e_sem_page.encode_page(x_page)

    img_f = torch.from_numpy(np.ascontiguousarray(img_hwc_u8)).permute(2, 0, 1).float() / 255.0
    hann = _hann_window_2d(win)
    prob_sum = np.zeros((H, W), dtype=np.float32)
    weight_sum = np.zeros((H, W), dtype=np.float32)

    positions = [(y0, x0) for y0 in _sliding_positions(H, win, stride) for x0 in _sliding_positions(W, win, stride)]
    style_t = torch.full((1, 1), float(style), device=dev, dtype=torch.float32)

    for start in range(0, len(positions), max(1, int(window_batch))):
        group = positions[start : start + max(1, int(window_batch))]
        crops = torch.ones((len(group), 3, win, win), device=dev, dtype=torch.float32)
        rois = []
        for i, (y0, x0) in enumerate(group):
            x1, y1 = x0 + win, y0 + win
            vh, vw = min(y1, H) - y0, min(x1, W) - x0
            crops[i, :, :vh, :vw] = img_f[:, y0 : y0 + vh, x0 : x0 + vw].to(dev)
            rois.append(compute_roi_box((x0, y0, x1, y1), (H, W), long_side=320, feat_stride=8))
        rois_t = torch.tensor([[i, *r] for i, r in enumerate(rois)], device=dev, dtype=torch.float32)
        logits = model(
            crops,
            rois=rois_t,
            page_feat=page_feat.expand(len(group), -1, -1, -1),
            style=style_t.expand(len(group), 1),
        )
        probs = torch.sigmoid(logits[:, 0]).cpu().numpy()
        for i, (y0, x0) in enumerate(group):
            x1, y1 = x0 + win, y0 + win
            vh, vw = min(y1, H) - y0, min(x1, W) - x0
            prob_sum[y0 : y0 + vh, x0 : x0 + vw] += probs[i, :vh, :vw] * hann[:vh, :vw]
            weight_sum[y0 : y0 + vh, x0 : x0 + vw] += hann[:vh, :vw]

    return np.clip(prob_sum / weight_sum, 0.0, 1.0)


def prob_to_lineart_u8(prob: np.ndarray) -> np.ndarray:
    """Convert an ink probability map to an 8-bit grayscale lineart image."""
    return np.rint((1.0 - np.clip(prob, 0.0, 1.0)) * 255.0).astype(np.uint8)