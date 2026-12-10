"""JKLinenet: lightweight anime lineart extraction network (deployable, 8.85M params).

Architecture
------------
                x (crop, 512x512)
                     |
        +------------+-------------+
        |                          |
   E_hr (1/1->1/2->1/4)      E_sem_crop (1/4->1/16, FPN->1/4)
        |                          |
        |      x_page (320x320) -> E_sem_page -> RoIAlign -> 1/4 semantic
        |                          |
        +---------> fusion <-------+
                     |
              PSL-FiLM (Gaussian prior + Spatial FiLM)
                     |
              SharedDecoder (1/4 -> 1/2 -> 1/1)
                     |
                   logits (1 x 512 x 512)

Only ``torch`` is required at inference time; no teacher, no cache, no DINOv2.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .roi_align import roi_align


def _gn_groups(c: int) -> int:
    if c == 24:
        return 4
    if c == 48:
        return 8
    if c == 128:
        return 16
    if c % 16 == 0:
        return 16
    if c % 8 == 0:
        return 8
    if c % 4 == 0:
        return 4
    return 1


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        g = _gn_groups(c)
        self.conv1 = nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, c)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(c, c, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(x + h)


class DWConvNeXtBlock(nn.Module):
    def __init__(self, c: int, k: int = 7):
        super().__init__()
        self.dwconv = nn.Conv2d(c, c, kernel_size=k, padding=k // 2, groups=c, bias=True)
        self.norm = nn.GroupNorm(1, c)
        self.pwconv1 = nn.Conv2d(c, 2 * c, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(2 * c, c, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dwconv(x))
        h = self.pwconv2(self.act(self.pwconv1(h)))
        return x + h


class HighResBackbone(nn.Module):
    """E_hr: 1/1 (24ch) -> 1/2 (48ch) -> 1/4 (128ch)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResBlock(24), ResBlock(24))
        self.down12 = nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False)
        self.stage2 = nn.Sequential(ResBlock(48), ResBlock(48))
        self.down24 = nn.Conv2d(48, 128, kernel_size=3, stride=2, padding=1, bias=False)
        self.stage3 = nn.Sequential(*[ResBlock(128) for _ in range(8)])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c1 = self.stage1(self.stem(x))
        c2 = self.stage2(self.down12(c1))
        c4 = self.stage3(self.down24(c2))
        return c1, c2, c4


class CropSemanticStream(nn.Module):
    """E_sem_crop: 1/4 (96) -> 1/8 (192) -> 1/16 (320) -> FPN back to 1/4 (128ch)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 96),
            nn.GELU(),
        )
        self.s1 = nn.Sequential(*[DWConvNeXtBlock(96, k=7) for _ in range(2)])
        self.down12 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 192),
        )
        self.s2 = nn.Sequential(*[DWConvNeXtBlock(192, k=7) for _ in range(4)])
        self.down23 = nn.Sequential(
            nn.Conv2d(192, 320, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 320),
        )
        self.s3 = nn.Sequential(*[DWConvNeXtBlock(320, k=7) for _ in range(8)])

        self.lat3 = nn.Conv2d(320, 128, kernel_size=1, bias=True)
        self.lat2 = nn.Conv2d(192, 128, kernel_size=1, bias=True)
        self.smooth2 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=True)
        self.lat1 = nn.Conv2d(96, 128, kernel_size=1, bias=True)
        self.smooth1 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=True)
        self.out_norm = nn.GroupNorm(16, 128, affine=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.s1(self.stem(x))
        f2 = self.s2(self.down12(f1))
        f3 = self.s3(self.down23(f2))

        p3 = self.lat3(f3)
        p2 = self.smooth2(
            F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False) + self.lat2(f2)
        )
        p1 = self.smooth1(
            F.interpolate(p2, size=f1.shape[-2:], mode="bilinear", align_corners=False) + self.lat1(f1)
        )
        return self.out_norm(p1)


class PageSemanticStream(nn.Module):
    """E_sem_page: x_page (3x320x320) -> 1/8 (40x40) -> RoIAlign(16x16) -> 128x128."""

    def __init__(self):
        super().__init__()
        self.s1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        self.s2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            DWConvNeXtBlock(64, k=5),
            DWConvNeXtBlock(64, k=5),
        )
        self.s3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            *[DWConvNeXtBlock(128, k=5) for _ in range(4)],
        )
        self.proj = nn.Conv2d(128, 128, kernel_size=1, bias=True)
        self.out_norm = nn.GroupNorm(16, 128, affine=False)

    def encode_page(self, x_page: torch.Tensor) -> torch.Tensor:
        return self.proj(self.s3(self.s2(self.s1(x_page))))

    def extract_roi(
        self, page_feat: torch.Tensor, rois: torch.Tensor, out_hw: tuple[int, int] = (128, 128)
    ) -> torch.Tensor:
        pooled = roi_align(page_feat.float(), rois.float(), output_size=(16, 16), spatial_scale=1.0, aligned=True)
        up = F.interpolate(pooled, size=out_hw, mode="bilinear", align_corners=False)
        return self.out_norm(up)

    def forward(self, x_page: torch.Tensor, rois: torch.Tensor, out_hw: tuple[int, int] = (128, 128)) -> torch.Tensor:
        return self.extract_roi(self.encode_page(x_page), rois, out_hw=out_hw)


class SinglePointFusion(nn.Module):
    def __init__(self, init_alpha: float = 0.1):
        super().__init__()
        self.alpha_crop = nn.Parameter(torch.tensor(float(init_alpha)))
        self.alpha_page = nn.Parameter(torch.tensor(float(init_alpha)))

    def forward(
        self, c4: torch.Tensor, f_crop: torch.Tensor, f_page: torch.Tensor, *, p_drop: float = 0.0,
    ) -> torch.Tensor:
        if not self.training or p_drop == 0.0:
            return c4 + self.alpha_crop * f_crop + self.alpha_page * f_page
        crop_draw, page_draw = torch.rand(2, device="cpu").tolist()
        if crop_draw >= p_drop:
            c4 = c4 + self.alpha_crop * f_crop
        if page_draw >= p_drop:
            c4 = c4 + self.alpha_page * f_page
        return c4


class SharedDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
        )
        self.up2_conv = nn.Sequential(
            nn.Conv2d(128 + 48, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(inplace=True),
            ResBlock(48),
        )
        self.up1_conv = nn.Sequential(
            nn.Conv2d(48 + 24 + 16, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(inplace=True),
            ResBlock(24),
        )
        self.head = nn.Conv2d(24, 1, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor, c1: torch.Tensor, c2: torch.Tensor, c4_fused: torch.Tensor) -> torch.Tensor:
        u2 = F.interpolate(c4_fused, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.up2_conv(torch.cat([u2, c2], dim=1))
        u1 = F.interpolate(u2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        rgb = self.rgb_stem(x)
        u1 = self.up1_conv(torch.cat([u1, c1, rgb], dim=1))
        return self.head(u1)


class PSLFiLM(nn.Module):
    """Diagonal-Gaussian line prior + style-conditioned, identity-initialized Spatial FiLM at 1/4 scale."""

    def __init__(self, in_ch: int = 128, latent_ch: int = 16):
        super().__init__()
        self.latent_ch = latent_ch
        self.prior_stem = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, in_ch),
            nn.SiLU(inplace=True),
            ResBlock(in_ch),
        )
        self.style_prior_emb = nn.Linear(1, in_ch, bias=True)
        self.style_film_emb = nn.Linear(1, 64, bias=True)
        self.prior_head = nn.Conv2d(in_ch, latent_ch * 2, kernel_size=1, bias=True)
        self.film_net = nn.Sequential(
            nn.Conv2d(latent_ch, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        self.film_out = nn.Conv2d(64, in_ch * 2, kernel_size=1, bias=True)
        nn.init.zeros_(self.film_out.weight)
        nn.init.zeros_(self.film_out.bias)

    @staticmethod
    def _style_vec(c4_fused: torch.Tensor, style: torch.Tensor | None) -> torch.Tensor:
        if style is None:
            return c4_fused.new_zeros((c4_fused.shape[0], 1))
        s = style.to(device=c4_fused.device, dtype=c4_fused.dtype)
        if s.ndim == 1:
            s = s.unsqueeze(1)
        return s

    def modulate(
        self, c4_fused: torch.Tensor, z: torch.Tensor, style: torch.Tensor | None = None
    ) -> torch.Tensor:
        s = self._style_vec(c4_fused, style)
        z_up = F.interpolate(z, size=c4_fused.shape[-2:], mode="bilinear", align_corners=False)
        h = self.film_net(z_up) + self.style_film_emb(s)[:, :, None, None]
        gamma, beta = self.film_out(h).chunk(2, dim=1)
        return c4_fused * (1.0 + torch.tanh(gamma)) + beta

    def forward(
        self, c4_fused: torch.Tensor, style: torch.Tensor | None = None
    ) -> torch.Tensor:
        s = self._style_vec(c4_fused, style)
        h_x = self.prior_stem(c4_fused) + self.style_prior_emb(s)[:, :, None, None]
        mu_p, _ = self.prior_head(h_x).chunk(2, dim=1)
        return self.modulate(c4_fused, mu_p, style=style)


class JKLinenet(nn.Module):
    """Deployable lineart network, 8,850,435 parameters, zero external model dependencies."""

    MAX_PARAMS = 10_000_000

    def __init__(self):
        super().__init__()
        self.e_hr = HighResBackbone()
        self.e_sem_crop = CropSemanticStream()
        self.e_sem_page = PageSemanticStream()
        self.fusion = SinglePointFusion(init_alpha=0.1)
        self.psl_film = PSLFiLM(in_ch=128, latent_ch=16)
        self.decoder = SharedDecoder()

        total = sum(p.numel() for p in self.parameters())
        assert total <= self.MAX_PARAMS, f"param count {total:,} exceeds {self.MAX_PARAMS:,}"

    def forward(
        self,
        x: torch.Tensor,
        x_page: torch.Tensor | None = None,
        rois: torch.Tensor | None = None,
        page_feat: torch.Tensor | None = None,
        *,
        p_drop: float = 0.0,
        style: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: (B, 3, H, W) normalized crop; rois: (B, 5) in page-feature coordinates.

        ``style``: 0.0 = selective line drawing (default), 1.0 = exhaustive.
        """
        c1, c2, c4 = self.e_hr(x)
        f_crop = self.e_sem_crop(x)
        if page_feat is None:
            assert x_page is not None and rois is not None, "Provide either page_feat or (x_page, rois)"
            f_page = self.e_sem_page(x_page, rois, out_hw=c4.shape[-2:])
        else:
            assert rois is not None, "Provide rois together with page_feat"
            f_page = self.e_sem_page.extract_roi(page_feat, rois, out_hw=c4.shape[-2:])
        c4_fused = self.fusion(c4, f_crop, f_page, p_drop=p_drop)
        return self.decoder(x, c1, c2, self.psl_film(c4_fused, style=style))


def load_jkl(weights: str | Path, device: str | torch.device = "cpu") -> JKLinenet:
    """Load JKLinenet from a state_dict produced by ``torch.save(model.state_dict(), ...)``."""
    model = JKLinenet()
    state = torch.load(Path(weights), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False)
    return model.to(device=device, dtype=torch.float32).eval()