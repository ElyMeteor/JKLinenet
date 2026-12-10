"""Shared I/O helpers for the JKLinenet command-line tools."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

JKL_ROOT = Path(__file__).resolve().parents[1]
if str(JKL_ROOT) not in sys.path:
    sys.path.insert(0, str(JKL_ROOT))

DEFAULT_WEIGHTS = JKL_ROOT / "model" / "jkl_v1.pt"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def load_rgb(path: Path) -> np.ndarray:
    """Read an image as RGB, compositing transparency onto white paper."""
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return np.array(Image.alpha_composite(white, rgba).convert("RGB"))


def save_png(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, format="PNG")


def side_by_side(original: np.ndarray, lineart_gray: np.ndarray) -> np.ndarray:
    """Horizontally concatenate the original image and the lineart at native resolution."""
    if original.shape[:2] != lineart_gray.shape[:2]:
        raise ValueError("original and lineart must share the same height/width")
    lineart_rgb = np.stack([lineart_gray] * 3, axis=-1)
    return np.concatenate([original, lineart_rgb], axis=1)


def list_images(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)