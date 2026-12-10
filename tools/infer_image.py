"""Run JKLinenet on a single image and write a grayscale lineart PNG.

Examples
--------
    python tools/infer_image.py --input illustration.jpg --output lineart.png
    python tools/infer_image.py --input illustration.jpg --output lineart.png --compare
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

from _common import DEFAULT_WEIGHTS, load_rgb, save_png, side_by_side


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Input illustration")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cuda:0" if __import__("torch").cuda.is_available() else "cpu")
    parser.add_argument("--style", type=float, default=0.0, choices=[0.0, 1.0],
                        help="0.0 = selective (default), 1.0 = exhaustive line drawing")
    parser.add_argument("--window-batch", type=int, default=1, help="Windows evaluated per forward (speed only)")
    parser.add_argument("--compare", action="store_true", help="Write a full-resolution original|lineart panel")
    args = parser.parse_args()

    import torch

    from jkl import infer_whole_page, load_jkl, prob_to_lineart_u8

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_jkl(args.weights, device=args.device)
    rgb = load_rgb(args.input)

    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    prob = infer_whole_page(model, rgb, args.device, style=args.style, window_batch=args.window_batch)
    if torch.device(args.device).type == "cuda":
        torch.cuda.synchronize()
    seconds = perf_counter() - start

    lineart = prob_to_lineart_u8(prob)
    payload = side_by_side(rgb, lineart) if args.compare else lineart
    save_png(payload, args.output)
    print(f"{args.input.name}: {rgb.shape[1]}x{rgb.shape[0]} -> {args.output} ({seconds:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())