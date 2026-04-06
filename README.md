# DiffuRefine-ViT: Image Restoration via ViT-Augmented Score Networks and Mean-Reverting SDEs

> A Final Year Project (FYP) extending [IR-SDE](https://proceedings.mlr.press/v202/luo23b.html) (ICML 2023) with Vision Transformer (ViT) augmented score networks for robust image restoration — including deblurring, denoising, deraining, dehazing, deshadowing, inpainting, and super-resolution.

---

## Proposed Framework Architecture

![Proposed Image Restoration Framework](figs/framework.png)

The system is structured into three tiers:

| Tier | Components |
|---|---|
| **Presentation** | CLI, Configuration Parser, Logging & TensorBoard, Validation & Result Reporting |
| **Logic** | Model Manager, Score Network Backbone (ViT-NAFNet), Loss Function, Optimiser & Scheduler, Training & Inference Engine, EMA Model, Evaluation Module |
| **Data** | Dataset Abstraction, DataLoader Factory, Augmentation Engine, File System Storage, Checkpoint Store |

---

## Overview

This project extends the original IR-SDE framework by replacing the vanilla UNet score network with **ViT-NAFNet** — a hybrid architecture combining Vision Transformer (ViT) attention blocks with NAFNet's simple gate modules. The SDE-based forward diffusion process gradually degrades a clean image toward a degraded observation, while the reverse process (guided by the learned score network) iteratively restores the image to high quality.

**Key contributions:**
- ViT-augmented score network (`ViT-NAFNet`) for richer long-range dependency modelling
- Multi-loss supervision: pixel-wise `L1`, `Charbonnier`, and `FrequencyLoss` (FFT domain)
- Exponential Moving Average (EMA) model for stable inference
- Modular pipeline supporting 8+ restoration tasks from a unified codebase
- TensorBoard logging with per-iteration PSNR/SSIM tracking and automatic validation image saving

---

## Supported Tasks

| Task | Config Directory |
|---|---|
| Image Deblurring | `codes/config/deblurring/` |
| Image Denoising (SDE) | `codes/config/denoising-sde/` |
| Image Deraining | `codes/config/deraining/` |
| Image Deshadowing | `codes/config/deshadow/` |
| Image Inpainting | `codes/config/inpainting/` |
| Single Image Super-Resolution | `codes/config/sisr/` |
| Stereo Super-Resolution | `codes/config/stereo-sr/` |
| Latent Dehazing | `codes/config/latent-dehazing/` |

---

## Dependencies

- **OS:** Ubuntu 20.04 / Windows 10+
- **Python:** 3.8+
- **CUDA:** 11.7 | **cuDNN:** 8.5.0
- **PyTorch:** >= 1.13.0

Install all Python dependencies:

```bash
pip install -r requirements.txt
```

**`requirements.txt` includes:**

```
einops==0.6.0
lmdb==1.3.0
lpips==0.1.4
numpy==1.23.5
opencv-python==4.6.0.66
Pillow==9.3.0
PyYAML==6.0
scipy==1.9.3
tensorboardX==2.5.1
timm==0.6.12
torch==1.13.0
torchsummaryX==1.3.0
torchvision==0.14.0
tqdm
gradio
```

---

## Repository Structure

```
image-restoration-sde-main/
│
├── codes/
│   ├── config/                  # Task-specific training & test configs
│   │   ├── deblurring/          # Deblurring pipeline (ViT-NAFNet)
│   │   │   ├── models/
│   │   │   │   ├── modules/
│   │   │   │   │   ├── DenoisingNAFNet_arch.py   # ViT-NAFNet score network
│   │   │   │   │   ├── DenoisingUNet_arch.py      # Vanilla UNet backbone
│   │   │   │   │   └── loss.py                    # Charbonnier + Frequency Loss
│   │   │   │   ├── denoising_model.py             # Training model wrapper
│   │   │   │   └── networks.py
│   │   │   ├── options/
│   │   │   │   ├── train/ir-sde.yml               # Training YAML config
│   │   │   │   └── test/ir-sde.yml                # Testing YAML config
│   │   │   ├── train.py                           # Main training script
│   │   │   └── test.py                            # Evaluation / inference script
│   │   ├── denoising-sde/       # Denoising pipeline
│   │   ├── deraining/           # Deraining pipeline
│   │   └── ...                  # Other task configs
│   │
│   ├── data/                    # Dataset loaders
│   │   ├── LQGT_dataset.py
│   │   ├── LQ_dataset.py
│   │   └── util.py
│   │
│   └── utils/
│       └── sde_utils.py         # Core SDE forward/reverse process
│
├── figs/                        # Figures for README
├── images/                      # Sample test images
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/image-restoration-sde.git
cd image-restoration-sde
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare Your Dataset

Organise your dataset directory as follows (example for deblurring):

```
datasets/
└── deblur/
    ├── train/
    │   ├── GT/       # Sharp ground-truth images
    │   └── LQ/       # Blurry/degraded input images
    └── test/
        ├── GT/
        └── LQ/
```

Then update the dataset paths in `codes/config/deblurring/options/train/ir-sde.yml`:

```yaml
datasets:
  train:
    dataroot_GT: /path/to/datasets/deblur/train/GT
    dataroot_LQ: /path/to/datasets/deblur/train/LQ
  val:
    dataroot_GT: /path/to/datasets/deblur/test/GT
    dataroot_LQ: /path/to/datasets/deblur/test/LQ
```

---

## Training

Navigate to the task-specific config directory and run the training script.

**Example — Deblurring (single GPU):**

```bash
cd codes/config/deblurring
python train.py -opt=options/train/ir-sde.yml
```

**Distributed training (multi-GPU):**

```bash
cd codes/config/deblurring
python -m torch.distributed.launch --nproc_per_node=2 --master_port=4321 \
    train.py -opt=options/train/ir-sde.yml --launcher pytorch
```

Training artefacts are saved to:

```
experiments/deblurring/<run-name>/
├── models/              # Model checkpoints (.pth)
├── training_state/      # Optimiser states for resuming
├── val_images/          # Validation image outputs per iteration
└── <run-name>.log       # Full training log
```

Monitor training with TensorBoard:

```bash
tensorboard --logdir experiments/
```

---

## Evaluation / Testing

```bash
cd codes/config/deblurring
python test.py -opt=options/test/ir-sde.yml
```

Results are saved to:

```
results/deblurring/<run-name>/
```

---

## Gradio Demo

A lightweight interactive demo is included. Modify the model path in the test config, then run:

```bash
cd codes/config/deblurring
python app.py
```

Open `http://localhost:7860` in your browser to upload and restore your own images.

---

## Sample Results

### Image Deraining (Rain100H)

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FID ↓ |
|---|:---:|:---:|:---:|:---:|
| **IR-SDE (Ours)** | **31.65** | **0.9041** | **0.047** | **18.64** |
| Restormer | 31.46 | 0.904 | — | — |
| MPRNet | 30.41 | 0.8906 | 0.158 | 61.59 |
| PReNet | 29.46 | 0.8990 | 0.128 | 52.67 |

![Deraining Results](figs/results.png)

### HR Non-Homogeneous Dehazing

![Dehazing Results](figs/results_dehazing.png)

### Image Shadow Removal

![Deshadow Results](figs/results_deshadow.png)

---

## Interpolation Demo

Perform smooth latent interpolation between two images:

```bash
cd codes/demos
python interpolation.py -s source_image_path -t target_image_path --save save_dir
```

![Interpolation Example](figs/interpolation.png)

---

## Based On

This project extends the following peer-reviewed works:

```bibtex
@article{luo2023image,
  title={Image Restoration with Mean-Reverting Stochastic Differential Equations},
  author={Luo, Ziwei and Gustafsson, Fredrik K and Zhao, Zheng and Sj{\"o}lund, Jens and Sch{\"o}n, Thomas B},
  journal={International Conference on Machine Learning},
  year={2023},
  organization={PMLR}
}

@inproceedings{luo2023refusion,
  title={Refusion: Enabling Large-Size Realistic Image Restoration with Latent-Space Diffusion Models},
  author={Luo, Ziwei and Gustafsson, Fredrik K and Zhao, Zheng and Sj{\"o}lund, Jens and Sch{\"o}n, Thomas B},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops},
  pages={1680--1691},
  year={2023}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

---

> **Note:** Save the architecture diagram image as `figs/framework.png` in the repository root before pushing to GitHub.
