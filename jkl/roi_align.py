"""Minimal dependency-free RoIAlign (aligned=True) used by the page-semantic stream.

Reimplements ``torchvision.ops.roi_align`` in pure PyTorch so that JKLinenet
requires only ``torch`` at inference time. Numerically identical to torchvision
on the exact configuration used by the model (output_size=(16, 16),
spatial_scale=1.0, aligned=True).
"""
from __future__ import annotations

import math

import torch


def _bilinear(feat: torch.Tensor, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Bilinear sample ``feat`` (C, H, W) at float coords (y, x) -> (N, C).

    Mirrors torchvision's CUDA ``bilinear_interpolate``: samples outside
    [-1, H] x [-1, W] read as zero, edge pixels are clamped.
    """
    H, W = feat.shape[-2:]
    out = torch.zeros((y.numel(), feat.shape[0]), dtype=feat.dtype, device=feat.device)
    valid = (y >= -1.0) & (y <= H) & (x >= -1.0) & (x <= W)
    if not bool(valid.any()):
        return out
    yy = y[valid].clamp(min=0.0)
    xx = x[valid].clamp(min=0.0)
    y_low = yy.floor().long()
    x_low = xx.floor().long()
    y_high = y_low + 1
    x_high = x_low + 1

    y_ovf = y_low >= H - 1
    x_ovf = x_low >= W - 1
    y_low = torch.where(y_ovf, torch.full_like(y_low, H - 1), y_low)
    y_high = torch.where(y_ovf, torch.full_like(y_high, H - 1), y_high)
    x_low = torch.where(x_ovf, torch.full_like(x_low, W - 1), x_low)
    x_high = torch.where(x_ovf, torch.full_like(x_high, W - 1), x_high)

    ly = torch.where(y_ovf, torch.zeros_like(yy), yy - y_low.float())
    lx = torch.where(x_ovf, torch.zeros_like(xx), xx - x_low.float())
    hy, hx = 1.0 - ly, 1.0 - lx

    flat = feat.reshape(feat.shape[0], -1)

    def gather(yi: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return flat[:, yi * W + xi].permute(1, 0)

    v1 = gather(y_low, x_low)
    v2 = gather(y_low, x_high)
    v3 = gather(y_high, x_low)
    v4 = gather(y_high, x_high)
    value = (
        (hy * hx).unsqueeze(1) * v1
        + (hy * lx).unsqueeze(1) * v2
        + (ly * hx).unsqueeze(1) * v3
        + (ly * lx).unsqueeze(1) * v4
    )
    out[valid] = value
    return out


def roi_align(
    feat: torch.Tensor,
    rois: torch.Tensor,
    output_size: tuple[int, int] = (16, 16),
    spatial_scale: float = 1.0,
    aligned: bool = True,
) -> torch.Tensor:
    """RoIAlign over ``feat`` (B, C, H, W) for boxes ``rois`` (K, 5) = [batch, x1, y1, x2, y2]."""
    oh, ow = output_size
    offset = 0.5 if aligned else 0.0
    outs: list[torch.Tensor] = []
    for roi in rois:
        b = int(roi[0].item())
        x1, y1, x2, y2 = (float(v) * spatial_scale - offset for v in roi[1:5])
        roi_w, roi_h = x2 - x1, y2 - y1
        if not aligned:
            roi_w, roi_h = max(roi_w, 1.0), max(roi_h, 1.0)
        bin_h, bin_w = roi_h / oh, roi_w / ow
        grid_h = max(int(math.ceil(roi_h / oh)), 1)
        grid_w = max(int(math.ceil(roi_w / ow)), 1)

        ys = (
            y1
            + torch.arange(oh, dtype=torch.float32, device=feat.device).view(oh, 1) * bin_h
            + (torch.arange(grid_h, dtype=torch.float32, device=feat.device).view(1, grid_h) + 0.5)
            * bin_h
            / grid_h
        )
        xs = (
            x1
            + torch.arange(ow, dtype=torch.float32, device=feat.device).view(ow, 1) * bin_w
            + (torch.arange(grid_w, dtype=torch.float32, device=feat.device).view(1, grid_w) + 0.5)
            * bin_w
            / grid_w
        )
        y_flat = ys.view(oh, 1, grid_h, 1).expand(oh, ow, grid_h, grid_w).reshape(-1)
        x_flat = xs.view(1, ow, 1, grid_w).expand(oh, ow, grid_h, grid_w).reshape(-1)

        sampled = _bilinear(feat[b], y_flat, x_flat)
        pooled = sampled.reshape(oh, ow, grid_h, grid_w, -1).mean(dim=(2, 3)).permute(2, 0, 1)
        outs.append(pooled)
    return torch.stack(outs, dim=0)