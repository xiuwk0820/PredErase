"""Frozen DINOv3 encoder and long-range object/scene relations.

The generator is independent and remains frozen. The object mask alone is the input
annotation; shadows and reflections are predicted supervision targets.
"""
from __future__ import annotations
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from eea.base import EffectHead


class DINOv3HPlusEncoder(nn.Module):
    def __init__(self, weight_path: str | Path):
        super().__init__()
        from transformers import DINOv3ViTModel
        self.vision = DINOv3ViTModel.from_pretrained(str(Path(weight_path).parent), torch_dtype=torch.bfloat16,
                                                     local_files_only=True).eval().requires_grad_(False)
        self.register_buffer('mean', torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std', torch.tensor([.229,.224,.225])[None,:,None,None])

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, image):
        # 37x37 patches preserves the learned field head's spatial layout.
        image = F.interpolate(image, size=(592,592), mode='bicubic', align_corners=False)
        states = self.vision(pixel_values=((image-self.mean)/self.std).to(torch.bfloat16),
                             output_hidden_states=True).hidden_states
        maps = []
        for idx in (8,16,24,32):
            patch = states[idx][:, 5:, :]
            if patch.shape[1] != 37*37:
                raise ValueError(f'Unexpected DINOv3 patch tokens: {patch.shape}')
            maps.append(patch.transpose(1,2).reshape(len(image),1280,37,37).float())
        return maps


class LongRangeEffectHead(EffectHead):
    def __init__(self, width=384, depth=6):
        super().__init__(width=width, depth=depth)
        self.projections = nn.ModuleList(nn.Conv2d(1280, width, 1) for _ in range(4))
        # A separate scene-wide relation path sees object-conditioned appearance
        # and its spatial displacement, so distant reflections need not survive
        # a local edit-mask prior.
        self.relation_decode = nn.Sequential(
            nn.Conv2d(6, 64, 3, padding=1), nn.GroupNorm(8,64), nn.GELU(),
            nn.Conv2d(64,64,3,padding=1), nn.GroupNorm(8,64), nn.GELU(),
            nn.Conv2d(64,1,1))
        nn.init.zeros_(self.relation_decode[-1].weight)
        nn.init.zeros_(self.relation_decode[-1].bias)

    def forward(self, maps, image, obj):
        out = super().forward(maps, image, obj)
        feature = F.normalize(maps[-1], dim=1)
        grid_obj = F.adaptive_max_pool2d(obj, feature.shape[-2:])
        mass = grid_obj.sum((2,3), keepdim=True).clamp_min(1)
        prototype = F.normalize((feature * grid_obj).sum((2,3),keepdim=True)/mass, dim=1)
        similarity = (feature*prototype).sum(1,keepdim=True)
        geometry = self.geometry(image,obj)
        relation = torch.cat([similarity, F.interpolate(geometry[:,4:], similarity.shape[-2:], mode='bilinear',align_corners=False),
                              F.interpolate(out['coarse_logits'].sigmoid(), similarity.shape[-2:], mode='bilinear',align_corners=False),
                              grid_obj],1)
        long_logits = self.relation_decode(relation)
        out['long_logits'] = long_logits
        out['effect_logits'] = out['effect_logits'] + F.interpolate(long_logits, out['effect_logits'].shape[-2:], mode='bilinear',align_corners=False)
        return out


class ObjectEffectField(nn.Module):
    def __init__(self, weight_path):
        super().__init__()
        self.backbone = DINOv3HPlusEncoder(weight_path)
        self.head = LongRangeEffectHead()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image, obj):
        with torch.no_grad():
            maps = self.backbone(image)
        return self.head(maps,image,obj)
