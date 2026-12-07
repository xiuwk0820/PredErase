"""Preserve unedited full-resolution pixels around a generated inpaint region."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def preserve_original(image: Image.Image, generated: Image.Image,
                      mask: Image.Image, inner_feather_px: int = 6) -> Image.Image:
    original = np.asarray(image.convert("RGB"), dtype=np.float32)
    fill = np.asarray(generated.convert("RGB").resize(image.size, Image.Resampling.LANCZOS), dtype=np.float32)
    binary = np.asarray(mask.convert("L").resize(image.size, Image.Resampling.NEAREST), dtype=np.uint8) > 127
    if inner_feather_px > 0:
        distance = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 3)
        alpha = np.clip(distance / float(inner_feather_px), 0.0, 1.0)
    else:
        alpha = binary.astype(np.float32)
    merged = original * (1.0 - alpha[..., None]) + fill * alpha[..., None]
    return Image.fromarray(np.clip(np.rint(merged), 0, 255).astype(np.uint8), mode="RGB")
