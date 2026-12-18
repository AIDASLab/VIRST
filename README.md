<h1 align="center">VIRST: Video-Instructed Reasoning Assistant for SpatioTemporal Segmentation</h1>
<h3 align="center">CVPR 2026</h3>

<p align="center">
  <a href="static/arch_cr_v1.pdf">
    <img src="static/arch_cr_v1.png" alt="VIRST architecture figure" width="100%">
  </a>
</p>

<p align="center">
  Official implementation of <strong>VIRST</strong>, a video-instructed reasoning framework for spatiotemporal segmentation.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.27060">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b.svg">
  </a>
  <a href="https://aidaslab.github.io/VIRST/">
    <img src="https://img.shields.io/badge/Project-Page-4285F4.svg">
  </a>
  <a href="https://github.com/AIDASLab/VIRST">
    <img src="https://img.shields.io/badge/GitHub-Code-black.svg">
  </a>
</p>

## TODO

- [x] release model code
- [x] release checkpoint
- [x] release data code
- [x] release utility scripts
- [x] release eval script
- [x] release training scripts
- [ ] demo script

## Overview

This repository contains the core training and evaluation code for VIRST, including:

- model definition in `model/`
- training entrypoint for all three stages in `train.py` (`scripts/train_stage{1,2,3}.sh`)
- RVOS evaluation in `eval.py`
- dataset handling in `data/`
- utility code in `utils/`

# Installation 
```
git clone https://github.com/AIDASLab/VIRST
cd VIRST
conda create -n virst python=3.10 -y 
conda activate virst
pip install -r requirements.txt
```

The requirements use PyTorch's CUDA 12.8 wheels so the environment works on both
Blackwell GPUs and older supported NVIDIA architectures. VIRST defaults to
PyTorch SDPA, so FlashAttention is optional. If you have a matching CUDA toolkit
with `nvcc`, install it only after PyTorch:

```bash
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

If Conda's default package cache is not writable, point it at a writable directory
before creating the environment:

```bash
export CONDA_PKGS_DIRS="$PWD/.conda-pkgs"
```

## Model assets

Download the VideoChat-Flash source, the exact
[`OpenGVLab/VideoChat-Flash-Qwen2-7B_res448`](https://huggingface.co/OpenGVLab/VideoChat-Flash-Qwen2-7B_res448)
base checkpoint, the SAM2.1 Hiera Large checkpoint, and the VIRST checkpoint
with:

```bash
bash scripts/setup_assets.sh
```

This creates the following ignored local files:

```text
third_party/VideoChat-Flash/
checkpoints/videochat/
checkpoints/sam2.1_hiera_large.pt
checkpoints/virst_checkpoint.pt
```

The two VideoChat-Flash paths serve different purposes:

- `third_party/VideoChat-Flash/` is a clone of the upstream
  [VideoChat-Flash source repository](https://github.com/OpenGVLab/VideoChat-Flash).
- `checkpoints/videochat/` is only the local destination name for the exact
  `OpenGVLab/VideoChat-Flash-Qwen2-7B_res448` Hugging Face model. VIRST loads its
  base weights from this directory.

The setup script performs the model download equivalent to:

```bash
huggingface-cli download OpenGVLab/VideoChat-Flash-Qwen2-7B_res448 \
  --local-dir checkpoints/videochat
```


## Checkpoint

Pretrained checkpoint: [Google Drive](https://drive.google.com/file/d/19PrTMWWzGHBTrZ0JTe1feH205vjHkoNx/view?usp=sharing) (downloaded to `checkpoints/virst_checkpoint.pt` by `scripts/setup_assets.sh`)


## Dataset 
- By default, `data/dataset_config.py` resolves dataset paths to absolute paths under `<repo>/dataset/`.
- You can override the defaults with `VIRST_LISA_ROOT`, `VIRST_RVOS_ROOT`, `VIRST_CHATUNIVI_ROOT`, and `VIRST_VQA_VIDEO_ROOT`.
- Evaluation only needs `RVOS_ROOT`. Training additionally needs the image segmentation data (`LISA`) and the video QA data.

### RVOS (`dataset/RVOS_ROOT`, training and evaluation)
- Download Ref-DAVIS17, Ref-YouTube-VOS, [MeViS](https://github.com/henghuiding/MeViS), and [ReVOS / LV-VIS](https://github.com/cilinyan/VISA) (in the VISA format).

For the documented `mevis_valid` evaluation, download the official MeViS
`valid_u` split from [`FudanCVL/MeViSv2`](https://huggingface.co/datasets/FudanCVL/MeViSv2)
after installing the Python requirements:

```bash
mkdir -p dataset/RVOS_ROOT/mevis/valid_u

huggingface-cli download FudanCVL/MeViSv2 \
  --repo-type dataset \
  --include "valid_u/*" \
  --local-dir dataset/.mevis-download

tar -xf dataset/.mevis-download/valid_u/JPEGImages.tar \
  -C dataset/RVOS_ROOT/mevis/valid_u
cp dataset/.mevis-download/valid_u/mask_dict.json \
  dataset/RVOS_ROOT/mevis/valid_u/mask_dict.json
cp dataset/.mevis-download/valid_u/meta_expressions_v2.json \
  dataset/RVOS_ROOT/mevis/valid_u/meta_expressions.json
```

The filename mapping in the final command is required because VIRST expects the
annotation file to be named `meta_expressions.json`.

Store the datasets in the following directory:

```
RVOS_ROOT
├── ReVOS
│   ├── JPEGImages 
│   ├── mask_dict.json             
│   ├── mask_dict_foreground.json   
│   ├── meta_expressions_train_.json 
│   └── meta_expressions_valid_.json 
├── lvvis
│   └── train
|       ├── JPEGImages
|       ├── mask_dict.json
|       └── meta_expressions.json
├── refytvos
│   ├── meta_expressions
|   |   ├── train/meta_expressions.json
|   |   └── valid/meta_expressions.json
│   ├── train
|   |   ├── JPEGImages
|   |   └── mask_dict.pkl
│   └── valid
|       └── JPEGImages
├── davis17
│   ├── meta_expressions
|   |   ├── train/meta_expressions.json
|   |   └── valid/meta_expressions.json
│   ├── train
|   |   ├── JPEGImages
|   |   └── mask_dict.pkl
│   └── valid
|       ├── JPEGImages
|       └── mask_dict.pkl
└── mevis
    ├── train      # JPEGImages, mask_dict.json, meta_expressions.json
    ├── valid_u    # JPEGImages, mask_dict.json, meta_expressions.json
    └── valid      # JPEGImages, meta_expressions.json
```

### Image segmentation (`dataset/LISA`, training only)
Follow the [LISA dataset instructions](https://github.com/JIA-Lab-research/LISA#training-data-preparation) (semantic segmentation, referring segmentation, and ReasonSeg):

```
LISA
├── sem_seg
│   ├── ade20k        # images/, annotations/
│   ├── cocostuff     # train2017/
│   ├── coco          # train2017/ (images for PACO-LVIS)
│   ├── mapillary     # config_v2.0.json, training/
│   └── vlpart
│       ├── paco      # annotations/
│       └── pascal_part
├── refer_seg
│   ├── images        # mscoco/images/train2014, saiapr_tc-12
│   ├── refclef
│   ├── refcoco
│   ├── refcoco+
│   └── refcocog
└── reason_seg
    ├── train
    ├── val
    └── explanatory/train.json
```

### Video QA (`dataset/LLaVA-Video-178K/0_30_s_academic_v0_1`, training only)
Download the `0_30_s_academic_v0_1` subset of [LLaVA-Video-178K](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K) and extract its videos into frames:

```bash
cd dataset/LLaVA-Video-178K/0_30_s_academic_v0_1
for f in 0_30_s_academic_v0_1_videos_*.tar.gz; do tar -xzf "$f"; done
cd -
python utils/frame_extract.py dataset/LLaVA-Video-178K/0_30_s_academic_v0_1 \
    --dst-root dataset/LLaVA-Video-178K/0_30_s_academic_v0_1/JPEGImages
```

```
0_30_s_academic_v0_1
├── 0_30_s_academic_v0_1_cap_processed.json
└── JPEGImages
```

## Training

VIRST is trained in three stages (Sec. 3.5 of the paper). All stages use `train.py`; `--stage` selects the trainable modules and whether temporal propagation is used.

| Stage | Script | Init | Trainable (+ LoRA on the LLM) | Propagation | LR | Epochs |
|---|---|---|---|---|---|---|
| 1. Alignment | `scripts/train_stage1.sh` | VideoChat-Flash + SAM 2.1 | ST-Fusion, LM head | ✗ | 2e-4 | 100 |
| 2. Few-image prediction | `scripts/train_stage2.sh` | Stage 1 | + VLM projector, SAM2 mask decoder & memory | ✗ | 2e-4 | 160 |
| 3. Propagation | `scripts/train_stage3.sh` | Stage 2 | same as Stage 2 | ✓ | 1e-5 | 240 |

```bash
bash scripts/train_stage1.sh
STAGE1_CHECKPOINT=./output/checkpoints/<stage1_run>/epoch99.pth bash scripts/train_stage2.sh
STAGE2_CHECKPOINT=./output/checkpoints/<stage2_run>/epoch159.pth bash scripts/train_stage3.sh
```

Notes:
- The paper setting is 8 × H100 (80GB), micro-batch 1 per GPU with 16 gradient-accumulation steps (effective batch 128), bf16 and DeepSpeed ZeRO-2. Set `NUM_GPUS` to change the number of GPUs, or `GPU_IDS=0,1,2,3` to pick specific ones (deepspeed ignores `CUDA_VISIBLE_DEVICES` here); the effective batch is `#GPUs × 16`. Extra arguments are passed through to `train.py`, e.g. `bash scripts/train_stage1.sh --steps_per_epoch 32 --num_train_epochs 1` for a quick check.
- One "epoch" is `--steps_per_epoch 1500` samples drawn from the training mixture (semantic seg : referring seg : reasoning seg : RVOS : video QA = 4 : 3 : 1 : 12 : 1), shared across all GPUs.
- After a 100-step linear warmup the learning rate stays practically constant (the decay horizon in `train.py` is counted in samples, not optimizer steps). This is the schedule used for the released checkpoint.
- Logs and checkpoints go to `OUTPUT_DIR` (default `./output`): `logs/<run>/<rank>.txt` lists every trainable/frozen parameter, and checkpoints are saved every 20 epochs as `checkpoints/<run>/epoch<N>.pth` (0-based epoch index).
- Set `USE_WANDB=True` to log to Weights & Biases (`pip install wandb` and `wandb login` first).
- A small validation loss on MeViS `valid_u` and ReVOS `valid` is computed every 10 epochs; pass `--valid_datasets ""` to disable it.

## Evaluation

### MeViS v1

Before running evaluation, make sure both are available:

- the VIRST checkpoint passed through `MODEL_CHECKPOINT`
- the base VideoChat-Flash weights downloaded under `checkpoints/videochat`

Run MeViS evaluation with:

```bash
MODEL_CHECKPOINT=checkpoints/virst_checkpoint.pt \
bash scripts/eval_mevis.sh mevis_valid
```

If your dataset is not stored under the default `<repo>/dataset/RVOS_ROOT`, set `RVOS_ROOT` explicitly:

```bash
MODEL_CHECKPOINT=checkpoints/virst_checkpoint.pt \
RVOS_ROOT=/path/to/RVOS_ROOT \
bash scripts/eval_mevis.sh mevis_valid
```

To use non-default model locations, set `VIDEOCHAT_CHECKPOINT` and
`SAM2_CHECKPOINT` when invoking the evaluation script.

Supported dataset names for the script are:

- `mevis_valid`
- `mevis_test`

Note:
- Predictions are saved under `./eval_results/mevis_valid/` by default.

To compute the MeViS metric after inference:

```bash
python -m utils.evaluation.eval_rvos ./eval_results/mevis_valid/<run_name> --dataset mevis_valid
```


## Notes

- The project page will be updated as the release is polished further.

## Acknowledgements

This project builds upon prior work, including 
[VISA](https://github.com/cilinyan/VISA), 
[LISA](https://github.com/JIA-Lab-research/LISA), 
[VideoChat-Flash](https://github.com/OpenGVLab/VideoChat-Flash), 
and [SAM2](https://github.com/facebookresearch/sam2).

We thank the authors for releasing their code and models.
