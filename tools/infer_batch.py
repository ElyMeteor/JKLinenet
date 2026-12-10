"""Batch-run JKLinenet over a directory of illustrations.

Examples
--------
    python tools/infer_batch.py --input images/ --output results/
    python tools/infer_batch.py --input images/ --output results/ --compare
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from _common import DEFAULT_WEIGHTS, list_images, load_rgb, save_png, side_by_side


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Directory (searched recursively)")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default=None, help="Defaults to cuda:0 when available")
    parser.add_argument("--style", type=float, default=0.0, choices=[0.0, 1.0])
    parser.add_argument("--window-batch", type=int, default=1)
    parser.add_argument("--compare", action="store_true", help="Write original|lineart panels instead of lineart-only")
    args = parser.parse_args()

    import torch

    from jkl import infer_whole_page, load_jkl, prob_to_lineart_u8

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_jkl(args.weights, device=device)

    images = list_images(args.input)
    if not images:
        raise SystemExit(f"No images found under {args.input}")
    args.output.mkdir(parents=True, exist_ok=True)

    total = 0.0
    for src in images:
        rgb = load_rgb(src)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        prob = infer_whole_page(model, rgb, device, style=args.style, window_batch=args.window_batch)
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize()
        seconds = perf_counter() - start
        total += seconds
        lineart = prob_to_lineart_u8(prob)
        payload = side_by_side(rgb, lineart) if args.compare else lineart
        suffix = "_orig_jkl.png" if args.compare else "_lineart.png"
        save_png(payload, args.output / f"{src.stem}{suffix}")
        print(f"[{len(images)}] {src.name}: {rgb.shape[1]}x{rgb.shape[0]} ({seconds:.2f} s)", flush=True)

    print(f"Done: {len(images)} images, {total:.1f} s total -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())