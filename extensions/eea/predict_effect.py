"""Predict an EEA external-effect probability map and editing support."""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from eea.model import EffectAttributionModel


def resize_longest(image, limit):
    if max(image.size) <= limit:
        return image
    scale = limit / max(image.size)
    return image.resize(tuple(max(1, round(x * scale)) for x in image.size), Image.Resampling.LANCZOS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', required=True)
    p.add_argument('--mask', required=True, help='White pixels indicate the selected object')
    p.add_argument('--dino', required=True, help='Local DINOv3 ViT-H+ model directory')
    p.add_argument('--checkpoint', required=True, help='EEA attribution head checkpoint')
    p.add_argument('--output', required=True, help='Output directory')
    p.add_argument('--generation-max-side', type=int, default=768)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--margin', type=int, default=12)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for the attribution model.')
    original = Image.open(args.image).convert('RGB')
    source_mask = Image.open(args.mask).convert('L')
    if source_mask.size != original.size:
        raise ValueError('Image and object mask must have the same dimensions')
    image = resize_longest(original, 518)
    mask = source_mask.resize(image.size, Image.Resampling.NEAREST)
    x = torch.from_numpy(np.asarray(image, dtype=np.float32).copy()).permute(2, 0, 1)[None].cuda() / 255
    obj = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32))[None, None].cuda()
    model = EffectAttributionModel(Path(args.dino) / 'model.safetensors')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.head.load_state_dict(state['head'], strict=True)
    model.cuda().eval().requires_grad_(False)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(x, obj)['effect_logits'].float()
    prob = F.interpolate(logits.sigmoid(), image.size[::-1], mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
    probability = Image.fromarray(np.uint8(np.clip(prob, 0, 1) * 255))
    generation = resize_longest(original, args.generation_max_side)
    gm = np.asarray(source_mask.resize(generation.size, Image.Resampling.NEAREST)) > 127
    gp = np.asarray(probability.resize(generation.size, Image.Resampling.BILINEAR)) / 255.0
    support = Image.fromarray(np.uint8(gm | ((gp > args.threshold) & ~gm)) * 255)
    if args.margin:
        support = support.filter(ImageFilter.MaxFilter(2 * args.margin + 1))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    probability.save(out / 'effect_probability.png')
    support.save(out / 'edit_mask.png')


if __name__ == '__main__':
    main()
