"""Reconstruct an image using an EEA edit mask and frozen FLUX.2."""
import argparse
from PIL import Image
import torch
from diffusers import Flux2KleinInpaintPipeline
from eea.composite import preserve_original

PROMPT = ('Seamlessly continue the surrounding background surfaces, colors, textures, '
          'straight edges, and existing lighting through the masked region. Empty scene '
          'with no foreground object. Photorealistic.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', required=True)
    p.add_argument('--edit-mask', required=True)
    p.add_argument('--model', required=True, help='FLUX.2 [klein] 9B model ID or local directory')
    p.add_argument('--output', required=True)
    p.add_argument('--guidance-scale', type=float, default=3.5)
    p.add_argument('--seed', type=int, default=22)
    args = p.parse_args()
    original = Image.open(args.image).convert('RGB')
    mask = Image.open(args.edit_mask).convert('L')
    image = original.resize(mask.size, Image.Resampling.LANCZOS)
    pipe = Flux2KleinInpaintPipeline.from_pretrained(args.model, torch_dtype=torch.bfloat16).to('cuda')
    with torch.inference_mode():
        generated = pipe(prompt=PROMPT, image=image, mask_image=mask, num_inference_steps=14,
                         guidance_scale=args.guidance_scale, strength=1.0,
                         generator=torch.Generator(device='cuda').manual_seed(args.seed)).images[0]
    preserve_original(original, generated, mask, inner_feather_px=6).save(args.output)


if __name__ == '__main__':
    main()
