# JKLinenet

**English** | **[简体中文](#中文)**

<p align="center"><img src="examples/cover.png" alt="JKLinenet"></p>

A lightweight anime lineart extraction model (~8.85M parameters, ~34 MB weights) that turns illustrations into clean lineart at their original resolution.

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

## Contributors

<table>
  <tr>
    <td align="center" width="130"><a href="https://github.com/ElyMeteor"><img src="https://github.com/ElyMeteor.png?size=120" width="72" alt="ElyMeteor"><br><sub><b>ElyMeteor</b></sub></a></td>
    <td align="center" width="130"><a href="https://github.com/grade2"><img src="https://github.com/grade2.png?size=120" width="72" alt="grade2"><br><sub><b>grade2</b></sub></a></td>
  </tr>
</table>

Thanks to everyone who has contributed to this project.

## License

This project is released under the [MIT License](LICENSE).

___

<a id="中文"></a>

# JKLinenet

**[English](#jklinenet)** | **简体中文**

<p align="center"><img src="examples/cover.png" alt="JKLinenet"></p>

一个轻量级动漫线稿提取模型（约 8.85M 参数，权重约 34 MB），能够将插画直接转换为原分辨率的干净线稿。

## 特点

- **轻量独立**：仅 8.85M 参数，单个 `jkl_v1.pt` 权重文件，推理时无需任何外部预训练模型。
- **原分辨率输出**：支持任意尺寸输入，保留精细笔触细节，不做下采样损失。
- **双线稿风格**：`--style 0.0`（默认）保留干净、有取舍的主体轮廓；`--style 1.0` 描绘更丰富的细节边缘。
- **极简依赖**：仅需 `torch`、`numpy` 和 `pillow`，支持 GPU 与 CPU 运行。

## 安装

```bash
git clone https://github.com/ElyMeteor/JKLinenet.git
cd JKLinenet
pip install -e .
```

然后前往 [Latest Release](https://github.com/ElyMeteor/JKLinenet/releases/latest) 下载 `jkl_v1.pt`，放入 `model/` 目录：

```text
JKLinenet/
└── model/
    └── jkl_v1.pt
```

命令行工具与 Python API 默认读取 `model/jkl_v1.pt`；如放在其他路径，可通过 `--weights` 或参数指定。

## 快速开始

### 命令行

```bash
# 单张图片提取线稿
python tools/infer_image.py --input illustration.jpg --output lineart.png

# 生成左右对照图（原图 | 线稿）
python tools/infer_image.py --input illustration.jpg --output compare.png --compare

# 批量处理整个文件夹
python tools/infer_batch.py --input images/ --output results/

# 使用更细密的“应描尽描”风格
python tools/infer_image.py --input illustration.jpg --output lineart.png --style 1.0
```

提示：在 GPU 上处理大图时，可加上 `--window-batch 4` 或 `8` 进一步提速。

### Python API

```python
import numpy as np
from PIL import Image
from jkl import load_jkl, infer_whole_page, prob_to_lineart_u8

model = load_jkl("model/jkl_v1.pt", device="cuda:0")  # 或 "cpu"

with Image.open("illustration.jpg") as src:
    rgba = src.convert("RGBA")
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    rgb = np.array(Image.alpha_composite(white, rgba).convert("RGB"))

prob = infer_whole_page(model, rgb, device="cuda:0")
lineart = prob_to_lineart_u8(prob)
Image.fromarray(lineart).save("lineart.png")
```

## 效果展示

左侧为原图，右侧为提取的线稿。点击任意图片可查看原分辨率线稿。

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

## 网络架构简介

JKLinenet 是一个紧凑的编解码网络，同时从“局部特写”和“整体构图”两个视角观察插画：局部视角保持笔触锐利，全局视角理解线条的语义与位置。

<p align="center"><img src="examples/architecture.png" width="860" alt="JKLinenet architecture"></p>

- **细节分支**：高分辨率卷积主干，保留 1/4 尺度以内的笔画细节。
- **语义分支**：一条读取局部裁剪，一条低分辨率读取整页，兼顾“是什么线”与“在画面的哪里”。
- **线条先验与调制**：在 1/4 尺度上通过轻量先验与 FiLM 调制微调融合特征，修正线条位置与强度。
- **解码器**：结合 RGB 跳连逐级上采样回原分辨率，输出逐像素墨线概率图。
- **风格输入**：将单个标量（0 或 1）注入先验与调制模块，使同一套权重可切换“取舍”或“应描尽描”风格。

模型总参数量为 8.85M，推理时为纯卷积前向计算，无外部模型或数据依赖。

## 目录结构

```text
jkl/        模型定义与推理工具
model/      预训练权重 (jkl_v1.pt)
tools/      命令行推理脚本与自检工具
examples/   封面图、示例线稿与原图|线稿对照图
```

## 贡献者

<table>
  <tr>
    <td align="center" width="130"><a href="https://github.com/ElyMeteor"><img src="https://github.com/ElyMeteor.png?size=120" width="72" alt="ElyMeteor"><br><sub><b>ElyMeteor</b></sub></a></td>
    <td align="center" width="130"><a href="https://github.com/grade2"><img src="https://github.com/grade2.png?size=120" width="72" alt="grade2"><br><sub><b>grade2</b></sub></a></td>
  </tr>
</table>

感谢所有为本项目做出贡献的人。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。