# JKLinenet

**English** | [简体中文](README.zh-CN.md)

A lightweight anime lineart extraction model (~8.85M parameters, ~34 MB weights) that turns illustrations into clean lineart at their original resolution.

![JKLinenet](examples/cover.png)

## Features

- **Lightweight & standalone**: 8.85M parameters, single `jkl_v1.pt` weight file, no external pretrained models required.
- **Full-resolution output**: processes arbitrary image sizes cleanly and preserves fine details without downsampling.
- **Two line styles**: `--style 0.0` (default) keeps clean, selective contours; `--style 1.0` traces denser details.
- **Minimal dependencies**: only `torch`, `numpy`, and `pillow`. Works on both GPU and CPU.

## Installation

```bash
git clone https://github.com/ElyMeteor/JKLinenet.git
cd JKLinenet
pip install -e .
```

Then download `jkl_v1.pt` from the [latest release](https://github.com/ElyMeteor/JKLinenet/releases/latest) and place it in the `model/` folder:

```text
JKLinenet/
└── model/
    └── jkl_v1.pt
```

The CLI tools and the Python API look for `model/jkl_v1.pt` by default; pass `--weights` or a custom path if you keep it elsewhere.

## Quick Start

### Command Line

```bash
# Extract lineart from a single image
python tools/infer_image.py --input illustration.jpg --output lineart.png

# Save a side-by-side comparison (original | lineart)
python tools/infer_image.py --input illustration.jpg --output compare.png --compare

# Batch process a folder
python tools/infer_batch.py --input images/ --output results/

# Use the denser line style
python tools/infer_image.py --input illustration.jpg --output lineart.png --style 1.0
```

Tip: add `--window-batch 4` or `8` on GPU for faster inference on large images.

### Python API

```python
import numpy as np
from PIL import Image
from jkl import load_jkl, infer_whole_page, prob_to_lineart_u8

model = load_jkl("model/jkl_v1.pt", device="cuda:0")  # or "cpu"

with Image.open("illustration.jpg") as src:
    rgba = src.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = np.array(Image.alpha_composite(white, rgba).convert("RGB"))

prob = infer_whole_page(model, rgb, device="cuda:0")
lineart = prob_to_lineart_u8(prob)
Image.fromarray(lineart).save("lineart.png")
```

## Showcase

Left: original illustration. Right: extracted lineart. Click a panel for the full-resolution lineart.

<table>
  <tr>
    <td width="50%" align="center"><a href="examples/lineart/4EE_lineart.png"><img src="examples/showcase/4EE_compare.png" width="480"></a></td>
    <td width="50%" align="center"><a href="examples/lineart/148999_lineart.png"><img src="examples/showcase/148999_compare.png" width="480"></a></td>
  </tr>
  <tr>
    <td width="50%" align="center"><a href="examples/lineart/colorful_lineart.png"><img src="examples/showcase/colorful_compare.png" width="480"></a></td>
    <td width="50%" align="center"><a href="examples/lineart/link_lineart.png"><img src="examples/showcase/link_compare.png" width="480"></a></td>
  </tr>
  <tr>
    <td width="50%" align="center"><a href="examples/lineart/151787316_p0-Untitled_lineart.png"><img src="examples/showcase/151787316_p0-Untitled_compare.png" width="480"></a></td>
    <td width="50%" align="center"><a href="examples/lineart/260_lineart.png"><img src="examples/showcase/260_compare.png" width="480"></a></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><a href="examples/lineart/D1_lineart.png"><img src="examples/showcase/D1_compare.png" width="900"></a></td>
  </tr>
</table>

## Architecture Overview

JKLinenet is a compact encoder–decoder that looks at an illustration in two ways at once: up close, to keep the strokes sharp, and at a glance, to understand what those strokes represent.

<p align="center"><img src="examples/architecture.png" width="860" alt="JKLinenet architecture"></p>

- **Detail branch** — a high-resolution convolutional backbone preserves stroke-level detail down to 1/4 scale.
- **Semantic branches** — one stream reads the local crop, another reads the whole page at low resolution, so the model knows both *what* a line is and *where* it sits in the picture.
- **Line prior & modulation** — a small latent prior plus a FiLM-style modulation refine the fused features at 1/4 scale, quietly correcting line placement and strength.
- **Decoder** — merges back to full resolution with RGB skip connections and outputs a per-pixel ink map.
- **Style input** — a single value (0 or 1) is fed into the prior and modulation, so the same weights can draw either selective or exhaustive lineart.

Overall the network has 8.85M parameters and runs as a plain fully convolutional model — no pretrained models, no external data, nothing to download at inference time.

## Directory Layout

```text
jkl/        Model definition and inference utilities
model/      Pretrained weights (jkl_v1.pt)
tools/      CLI inference scripts and selftest
examples/   Cover, sample lineart outputs and original | lineart comparisons
```

## License

This project is released under the [MIT License](LICENSE).