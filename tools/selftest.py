"""JKLinenet self-test: weight loading, parameter budget, RoIAlign equivalence, determinism, end-to-end inference."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jkl import JKLinenet, infer_whole_page, load_jkl, prob_to_lineart_u8
from jkl.roi_align import roi_align

WEIGHTS = ROOT / "model" / "jkl_v1.pt"
PARAM_BUDGET = 10_000_000


def test_weights_and_budget() -> None:
    assert WEIGHTS.is_file(), f"missing weights: {WEIGHTS}"
    model = load_jkl(WEIGHTS, device="cpu")
    total = sum(p.numel() for p in model.parameters())
    assert total <= PARAM_BUDGET, f"{total:,} params exceeds {PARAM_BUDGET:,}"
    assert not any(p.requires_grad for p in model.parameters()), "inference model must be frozen"
    print(f"[PASS] weights load strictly; params = {total:,} (<= {PARAM_BUDGET:,}).")


def test_roi_align_equivalence() -> None:
    try:
        from torchvision.ops import roi_align as tv_roi_align
    except ImportError:
        print("[SKIP] torchvision not installed; RoIAlign equivalence test skipped.")
        return
    torch.manual_seed(0)
    feat = torch.randn(1, 4, 40, 40)
    rois = torch.tensor(
        [[0.0, 0.0, 0.0, 40.0, 40.0], [0.0, 3.2, 5.7, 22.9, 31.3], [0.0, 0.0, 0.0, 8.0, 8.0]]
    )
    expected = tv_roi_align(feat, rois, output_size=(16, 16), spatial_scale=1.0, aligned=True)
    actual = roi_align(feat, rois, output_size=(16, 16), spatial_scale=1.0, aligned=True)
    diff = float((expected - actual).abs().max())
    assert diff <= 1e-6, f"RoIAlign mismatch: {diff:.3e}"
    print(f"[PASS] pure-torch RoIAlign matches torchvision (max_abs_diff={diff:.1e}).")


def test_determinism_and_end_to_end() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = load_jkl(WEIGHTS, device=device)
    rng = np.random.default_rng(0)
    img = (rng.random((640, 480, 3)) * 255).astype(np.uint8)
    img[:32, :, :] = 255

    first = infer_whole_page(model, img, device)
    second = infer_whole_page(model, img, device)
    diff = float(np.abs(first - second).max())
    assert diff == 0.0, f"non-deterministic inference: {diff:.3e}"
    assert first.shape == img.shape[:2]
    assert 0.0 <= float(first.min()) and float(first.max()) <= 1.0

    lineart = prob_to_lineart_u8(first)
    assert lineart.dtype == np.uint8 and lineart.shape == img.shape[:2]
    print(f"[PASS] end-to-end inference on {device} is deterministic ({first.shape[1]}x{first.shape[0]}).")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    test_weights_and_budget()
    test_roi_align_equivalence()
    test_determinism_and_end_to_end()
    print("ALL JKLinenet SELFTESTS PASSED.")