"""Page resize / white padding / original-pixel to feature-map RoI mapping."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def page_scaled_hw(orig_hw: tuple[int, int], long_side: int) -> tuple[int, int]:
    """Unpadded pixel dimensions of the resized page."""
    h, w = orig_hw
    scale = long_side / max(h, w)
    return max(1, round(h * scale)), max(1, round(w * scale))


def page_scale_and_pad(
    img_hwc_u8: np.ndarray,
    long_side: int,
    pad_multiple: int | None = None,
    fixed_square: int | None = None,
) -> tuple[torch.Tensor, float]:
    """Aspect-preserving resize to ``long_side`` + bottom-right paper-white (1.0) padding."""
    H, W = img_hwc_u8.shape[:2]
    scale = float(long_side) / float(max(H, W))
    nh, nw = page_scaled_hw((H, W), long_side)
    t = torch.from_numpy(np.ascontiguousarray(img_hwc_u8)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    t = F.interpolate(t, size=(nh, nw), mode="bilinear", align_corners=False)

    if fixed_square is not None:
        th = tw = fixed_square
    elif pad_multiple is not None:
        th = int(math.ceil(nh / pad_multiple) * pad_multiple)
        tw = int(math.ceil(nw / pad_multiple) * pad_multiple)
    else:
        th, tw = nh, nw

    pad_h, pad_w = max(0, th - nh), max(0, tw - nw)
    if pad_h or pad_w:
        t = F.pad(t, (0, pad_w, 0, pad_h), mode="constant", value=1.0)
    return t.squeeze(0), scale


def compute_roi_box(
    box_xyxy: tuple[float, float, float, float],
    orig_hw: tuple[int, int],
    long_side: int,
    feat_stride: int,
) -> list[float]:
    """Map an original-pixel box [x1, y1, x2, y2] to feature-map RoI coordinates."""
    H, W = orig_hw
    scale = float(long_side) / float(max(H, W))
    x1, y1, x2, y2 = box_xyxy
    return [
        float(x1) * scale / float(feat_stride),
        float(y1) * scale / float(feat_stride),
        float(x2) * scale / float(feat_stride),
        float(y2) * scale / float(feat_stride),
    ]