<h1 align="center">Exo2EgoHOI: Hand-Object-Interaction Aware Exocentric-to-Egocentric Video Generation</h1>

<p align="center">
  <a href="https://scholar.google.com/citations?user=alXpF8wAAAAJ">Hongjia Zhai</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=4daSiAwAAAAJ">Xiyu Zhang</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=BrA5fjoAAAAJ">Haoran Zhang</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=EFs5B9IAAAAJ&amp;hl=zh-CN">Zhichao Ye</a><sup>3</sup>,
  <a href="https://scholar.google.com/citations?user=SeErxokAAAAJ&amp;hl=en">Haomin Liu</a><sup>3</sup>,<br>
  <a href="https://scholar.google.com/citations?user=F0xfpXAAAAAJ">Guofeng Zhang</a><sup>2,3</sup>,
  <a href="https://scholar.google.com/citations?user=ATkNLcQAAAAJ">Ian Reid</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=CePv8agAAAAJ">Xingxing Zuo</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup>MBZUAI &nbsp;&nbsp; <sup>2</sup>Zhejiang University &nbsp;&nbsp; <sup>3</sup>InSpatio
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.38615">Paper</a> ·
  <a href="https://rcl-robotics.github.io/Exo2EgoHOI/">Project Page</a>
</p>

![A third-person demonstration, the generated first-person view, and the retargeted robot motion](https://raw.githubusercontent.com/RCL-Robotics/Exo2EgoHOI/ee17911e3bdfb610744d8a9d8ba7080d3024df00/website/assets/teaser.webp)

## Overview

**Exo2EgoHOI** generates a first-person video from a third-person demonstration.
The goal is to preserve which object the person handles, how the hand moves,
and where the fingers make contact as the viewpoint changes.

- **Unified 4D HOI prior.** Scene geometry, articulated hand meshes, and dense hand–object relation fields describe the interaction over time in the target view.
- **Dual-branch residual adapter.** Separate branches encode the hand renderings and relation fields, then fuse their features into the egocentric video tokens.
- **Decomposed Gated Cross-Attention (DGCA).** The model uses separate object and background references together with full-image features to preserve object appearance.

![Exo2EgoHOI pipeline showing the 4D interaction prior, dual-branch adapter, and gated cross-attention in the video transformer](https://raw.githubusercontent.com/RCL-Robotics/Exo2EgoHOI/ee17911e3bdfb610744d8a9d8ba7080d3024df00/website/assets/pipeline.webp)

## Setup

### 1. Install dependencies

Use Python 3.10 or later with CUDA-compatible builds of PyTorch and torchvision.
Run the following commands from the repository root. The `huggingface_hub`
package provides the `hf` download command.

```bash
python -m pip install -r requirements.txt "huggingface_hub==0.36.2"
```

### 2. Download the models

Inference requires both repositories below. The full download is about 93.5 GB.
Both are public and can be downloaded without a Hugging Face account.

| Model | Contents | Local directory |
| --- | --- | --- |
| [Wan2.1-I2V-14B-480P-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) | Wan video backbone and Diffusers components | `checkpoints/Wan2.1-I2V-14B-480P-Diffusers/` |
| [Exo2EgoHOI](https://huggingface.co/ZhaiHongjia/Exo2EgoHOI) | LoRA, HOI adapter, and DGCA gates | `checkpoints/Exo2EgoHOI/` |

```bash
hf download Wan-AI/Wan2.1-I2V-14B-480P-Diffusers \
  --local-dir checkpoints/Wan2.1-I2V-14B-480P-Diffusers

hf download ZhaiHongjia/Exo2EgoHOI \
  --local-dir checkpoints/Exo2EgoHOI
```

### 3. Check the directory layout

The download commands match the defaults in `configs/inference.yaml`.
If you download the files manually, keep the Wan directory structure intact
and place the three Exo2EgoHOI files directly inside `checkpoints/Exo2EgoHOI/`.

```text
checkpoints/
├── Wan2.1-I2V-14B-480P-Diffusers/
│   ├── model_index.json
│   ├── image_encoder/
│   ├── image_processor/
│   ├── scheduler/
│   ├── text_encoder/
│   ├── tokenizer/
│   ├── transformer/
│   └── vae/
└── Exo2EgoHOI/
    ├── pytorch_lora_weights.safetensors
    ├── prior_adapter.safetensors
    └── exo_ca_gate.safetensors
```

If your weights are already on disk, set `model_path` to the directory
containing `model_index.json` and `checkpoint_dir` to the directory containing
the three `.safetensors` files. You can also override both paths on the command line.

## Run the examples

The four clips in `examples/manifest.json` are ordered as follows.

| Index | Clip | Output |
| --- | --- | --- |
| 0 | Notebook | `outputs/inference/notebook.mp4` |
| 1 | Scissors | `outputs/inference/scissors.mp4` |
| 2 | Wooden box | `outputs/inference/box.mp4` |
| 3 | Laptop | `outputs/inference/laptop.mp4` |

Run all four examples on one CUDA GPU with the default paths.

```bash
bash scripts/inference.sh
```

To generate just the first clip using weights stored elsewhere, pass the
directories on the command line. Omit `--idx 0` to process all four.

```bash
bash scripts/inference.sh \
  --model_path /path/to/Wan2.1-I2V-14B-480P-Diffusers \
  --checkpoint_dir /path/to/Exo2EgoHOI \
  --idx 0
```

The script loads the model once per run. The defaults are 49 frames at 30 fps,
50 denoising steps, and guidance scale 5.0. Existing files are skipped by default.
Use `--out outputs/ego` to keep earlier results or `--no-skip_existing` to replace them.

## Acknowledgements

We thank the authors of [EgoX](https://github.com/DAVIAN-Robotics/EgoX) for
their exocentric-to-egocentric video generation code and the
[WAN](https://github.com/Wan-Video/Wan2.1) team for the Wan2.1 backbone.
We also thank the teams behind [WiLoR](https://github.com/rolpotamias/WiLoR)
for 3D hand reconstruction, [DA3](https://github.com/ByteDance-Seed/Depth-Anything-3)
for scene geometry estimation, and [SAM2](https://github.com/facebookresearch/sam2)
for object segmentation.

## Citation

```bibtex
@inproceedings{zhai2027exo2egohoi,
  title     = {{Exo2EgoHOI}: Hand-Object-Interaction Aware Exocentric-to-Egocentric Video Generation},
  author    = {Zhai, Hongjia and Zhang, Xiyu and Zhang, Haoran and Ye, Zhichao and
               Liu, Haomin and Zhang, Guofeng and Reid, Ian and Zuo, Xingxing},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
