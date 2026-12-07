"""Object-conditioned, multi-scale effect prediction components.

This predicts where the target changes illumination/appearance; it does not
generate pixels and does not update FLUX parameters.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def conv(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1),
                         nn.GroupNorm(8, cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, padding=1),
                         nn.GroupNorm(8, cout), nn.GELU())


class EffectHead(nn.Module):
    def __init__(self, width=384, depth=6):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(1024, width, 1) for _ in range(4))
        self.position = nn.Parameter(torch.zeros(1, 37 * 37, width))
        self.cross_object = nn.MultiheadAttention(width, 8, batch_first=True)
        layer = nn.TransformerEncoderLayer(width, 8, width * 4, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.relation = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.low_geometry = conv(7, 64)
        self.coarse_fusion = conv(width + 64, width)
        self.coarse_logits = nn.Conv2d(width, 1, 1)
        self.detail_stem = nn.Sequential(nn.Conv2d(7, 64, 5, stride=2, padding=2),
                                         nn.GroupNorm(8, 64), nn.GELU(),
                                         nn.Conv2d(64, 96, 3, stride=2, padding=1),
                                         nn.GroupNorm(8, 96), nn.GELU())
        self.detail_fusion = conv(width + 96 + 1, 192)
        self.detail_refine = conv(192, 128)
        self.up = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1),
                                nn.GroupNorm(8, 64), nn.GELU())
        self.effect_logits = nn.Conv2d(64, 1, 1)
        self.light_residual = nn.Conv2d(64, 3, 1)

    @staticmethod
    def geometry(image: torch.Tensor, obj: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = image.shape
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, height, device=image.device),
                                torch.linspace(-1, 1, width, device=image.device), indexing="ij")
        x = xx[None, None].expand(batch, -1, -1, -1)
        y = yy[None, None].expand(batch, -1, -1, -1)
        mass = obj.sum((2, 3), keepdim=True).clamp_min(1)
        cx = (obj * x).sum((2, 3), keepdim=True) / mass
        cy = (obj * y).sum((2, 3), keepdim=True) / mass
        dx, dy = x - cx, y - cy
        return torch.cat([image, obj, dx, dy, (dx.square() + dy.square()).sqrt()], dim=1)

    def forward(self, maps: list[torch.Tensor], image: torch.Tensor, obj: torch.Tensor):
        feature = sum(project(x) for project, x in zip(self.projections, maps)) / len(maps)
        batch, width, height, _ = feature.shape
        obj_grid = F.adaptive_max_pool2d(obj, (height, height))
        tokens = feature.flatten(2).transpose(1, 2)
        selected = obj_grid.flatten(2).squeeze(1) > .05
        # Keep a valid null key for object-free controls.
        keys = torch.cat([tokens, tokens.new_zeros(batch, 1, width)], 1)
        invalid = torch.cat([~selected, selected.new_zeros(batch, 1)], 1)
        matched, _ = self.cross_object(tokens, keys, keys, key_padding_mask=invalid, need_weights=False)
        related = self.relation(tokens + matched + self.position).transpose(1, 2).reshape(batch, width, height, height)
        geometry = self.geometry(image, obj)
        low = self.low_geometry(F.interpolate(geometry, (height, height), mode="bilinear", align_corners=False))
        fused = self.coarse_fusion(torch.cat([related, low], 1))
        coarse = self.coarse_logits(fused)
        detail = self.detail_stem(geometry)
        size = detail.shape[-2:]
        high = self.detail_fusion(torch.cat([F.interpolate(fused, size, mode="bilinear", align_corners=False),
                                             detail, F.interpolate(coarse, size, mode="bilinear", align_corners=False)], 1))
        high = self.detail_refine(high)
        high = F.interpolate(high, size=(259, 259), mode="bilinear", align_corners=False)
        high = self.up(high)
        logits = self.effect_logits(high) + F.interpolate(coarse, (259, 259), mode="bilinear", align_corners=False)
        residual = .5 * torch.tanh(self.light_residual(high))
        return {"effect_logits": logits, "coarse_logits": coarse, "light_residual": residual}
