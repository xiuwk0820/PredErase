<div align="center">

# Erasing the Haunt
### Explicit Effect Attribution for Object Removal

**Remove the object. Address the effects it leaves behind.**

Waikit Xiu · Qiang Lu · Junbiao Chen · Ziyu Lin · Zhiwei Chen · Xiying Li · Xinhu Zheng

[**Paper**](https://arxiv.org/abs/2612.10996) · [**🌐 Project Page**](https://xiuwk0820.github.io/EEA/) · [**Code**](https://github.com/xiuwk0820/EEA) · [**Model**](https://github.com/xiuwk0820/EEA/releases/tag/eea-v1)

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?logo=pytorch&logoColor=white)](#installation)
[![Model](https://img.shields.io/badge/EEA-checkpoint-3B82A0)](#model-weights)

[Overview](#overview) · [Installation](#installation) · [Model weights](#model-weights) · [Inference](#inference) · [Project status](#project-status)

<img src="assets/teaser.png" width="100%" alt="EEA object removal examples and comparisons">

<sub>Selected objects are shown in coral and edit support in blue. The upper support overlays are AI-assisted illustrations, not EEA predictions. The lower rows compare removal methods.</sub>

</div>

## Overview

Removing an object also means addressing its visual footprint: shadows and reflections can extend well beyond the object mask. **Explicit Effect Attribution (EEA)** predicts these external effects before reconstruction and turns them into an instance-specific editing region.

Given an image and a selected-object mask, EEA predicts an effect probability map using frozen DINOv3 features. The predicted support is combined with the object mask and passed to a frozen generator; source compositing preserves pixels outside the edit region.

```text
image + object mask → EEA effect map → editing support → frozen generator → result
```

## Installation

The attribution and generation stages use **separate Python 3.10 environments** because they require different Transformers versions. A CUDA GPU and a CUDA-compatible PyTorch installation are required for both stages.

Clone this repository:

```bash
git clone https://github.com/xiuwk0820/EEA.git
cd EEA
```

### 1. Attribution environment

```bash
conda create -n eea-attribution python=3.10 -y
conda activate eea-attribution
# Install PyTorch 2.9.1 for your CUDA environment first.
pip install -r requirements-attribution.txt
```

### 2. Generation environment

```bash
conda create -n eea-generation python=3.10 -y
conda activate eea-generation
# Install PyTorch 2.9.1 for your CUDA environment first.
pip install -r requirements-generation.txt
```

## Model weights

| Component | Location | Purpose |
|:--|:--|:--|
| EEA attribution head | [Download checkpoint](https://github.com/xiuwk0820/EEA/releases/download/eea-v1/eea_head.pt) | Deployed checkpoint, update 1500 |
| DINOv3 ViT-H+ | Obtain from the official provider | Frozen visual encoder |
| FLUX.2 [klein] 9B | Obtain from the official provider | Frozen image reconstruction |

Access and use of third-party weights are subject to their respective terms. The DINOv3 directory passed below must contain the Transformers configuration and `model.safetensors`.

Download `eea_head.pt` to the repository root before running attribution.

## Inference

For each example, provide an image and an object mask:

```text
inputs/
├── image.png
└── object_mask.png
```

### 1. Predict the editing support

Provide an RGB image and a same-sized grayscale mask, with the selected object in white.

```bash
conda activate eea-attribution

python predict_effect.py \
  --image inputs/image.png \
  --mask inputs/object_mask.png \
  --dino /path/to/dinov3-model \
  --checkpoint eea_head.pt \
  --output results
```

This creates `results/effect_probability.png` and `results/edit_mask.png`. The defaults use a 0.50 threshold, a 12-pixel margin, and a maximum generation side of 768 pixels.

### 2. Reconstruct the image

```bash
conda activate eea-generation

python reconstruct.py \
  --image inputs/image.png \
  --edit-mask results/edit_mask.png \
  --model /path/to/FLUX.2-klein-9B \
  --output results/output.png
```

The default setup uses 14 sampling steps, guidance scale 3.5, and a six-pixel inward feather for source compositing.

## Project status

- **2026-12:** Initial attribution and inference code released.
- **Available:** attribution architecture, deployed head checkpoint, support construction, and FLUX.2 inference entry point.
- **Verification:** checkpoint loading has been checked; end-to-end GPU inference has not been verified.
- **Planned:** training and benchmark tooling.

## Citation

```bibtex
@article{xiu2026erasing,
  title   = {Erasing the Haunt: Explicit Effect Attribution for Object Removal},
  author  = {Xiu, Waikit and Lu, Qiang and Chen, Junbiao and Lin, Ziyu and Chen, Zhiwei and Li, Xiying and Zheng, Xinhu},
  journal = {arXiv preprint arXiv:2612.10996},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.10996}
}
```

## Acknowledgements

EEA builds on the [DINOv3](https://github.com/facebookresearch/dinov3), [FLUX](https://github.com/black-forest-labs/flux), and [Diffusers](https://github.com/huggingface/diffusers) ecosystems. We thank their authors for making these resources available.
