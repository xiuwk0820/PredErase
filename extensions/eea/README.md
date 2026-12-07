# Explicit Effect Attribution (EEA)

EEA is an attribution extension provided alongside PredErase. It predicts the spatial footprint of a selected object's effects and uses the resulting edit support with a frozen FLUX.2 generator. The original PredErase pipeline remains available independently.

The checkpoint and full instructions are available in the [EEA repository](https://github.com/xiuwk0820/EEA). Download its `eea_head.pt` into this directory, and obtain DINOv3 ViT-H+ and FLUX.2 [klein] 9B from their official providers under their respective terms.

Attribution and generation require separate Python 3.10 environments. Install PyTorch 2.9.1 for your CUDA system in both environments, then install the appropriate dependencies:

```bash
cd extensions/eea
pip install -r requirements-attribution.txt  # attribution environment
# In a separate environment:
pip install -r requirements-generation.txt
```

Run attribution in the first environment:

```bash
python predict_effect.py --image image.png --mask object_mask.png \
  --dino /path/to/dinov3-model --checkpoint eea_head.pt --output results
```

Run reconstruction in the generation environment:

```bash
python reconstruct.py --image image.png --edit-mask results/edit_mask.png \
  --model /path/to/FLUX.2-klein-9B --output results/output.png
```

The model checkpoint loads successfully. End-to-end GPU verification is still in progress.
