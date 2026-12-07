"""EEA effect field with long-range relations and spatial refinement."""
import torch
from torch import nn
import torch.nn.functional as F
from eea.relations import DINOv3HPlusEncoder, LongRangeEffectHead


class EEAHead(LongRangeEffectHead):
    def __init__(self, width=384, depth=6):
        super().__init__(width=width, depth=depth)
        self.shadow_stem = nn.Sequential(
            nn.Conv2d(8, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU())
        self.shadow_context = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(32, 32, 3, padding=d, dilation=d),
                          nn.GroupNorm(8, 32), nn.GELU())
            for d in (1, 2, 4, 8, 16, 32)])
        self.shadow_logits = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.shadow_logits.weight)
        nn.init.zeros_(self.shadow_logits.bias)

    def forward(self, maps, image, obj):
        out = super().forward(maps, image, obj)
        size = out['effect_logits'].shape[-2:]
        geometry = F.interpolate(self.geometry(image, obj), size, mode='bilinear', align_corners=False)
        initial = out['effect_logits'].detach().sigmoid()
        features = self.shadow_stem(torch.cat([geometry, initial], dim=1))
        features = features + self.shadow_context(features)
        correction = self.shadow_logits(features)
        out['effect_logits'] = out['effect_logits'] + correction
        out['shadow_correction'] = correction
        return out


class EffectAttributionModel(nn.Module):
    def __init__(self, weight_path):
        super().__init__()
        self.backbone = DINOv3HPlusEncoder(weight_path)
        self.head = EEAHead()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image, obj):
        with torch.no_grad():
            maps = self.backbone(image)
        return self.head(maps, image, obj)
