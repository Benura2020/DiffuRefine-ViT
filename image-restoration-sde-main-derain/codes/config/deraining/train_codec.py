"""
Codec Pre-training Script (train_codec.py)
==========================================
Pre-trains the UNet latent codec using simple image reconstruction loss
BEFORE training the ViT score model. This is the single most important
fix for the dark-output problem: the codec needs a meaningful latent space.

Training objective:
    1. Encode GT image → latent z
    2. Decode latent z → reconstructed image
    3. Minimize Charbonnier(reconstructed, GT) + SSIM(reconstructed, GT)

This trains the codec on clean images only (using GT dataroot). After
convergence, the codec is saved and loaded as pretrain_model_L in the
ViTFormer training config with freeze_latent: true.

Usage:
    cd /path/to/codes/config/deraining
    python train_codec.py -opt options/train/latent-codec-pretrain.yml

Expected output:
    - Codec checkpoint at: experiments/deraining/latent-codec-pretrain/models/L_*.pth
    - Copy the final checkpoint path into latent-vitformer-derain.yml → path.pretrain_model_L
"""

import argparse
import logging
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import options as option

sys.path.insert(0, "../../")
import utils as util
from data import create_dataloader, create_dataset


# ---------------------------------------------------------------------------
# Losses for codec training
# ---------------------------------------------------------------------------

class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.sqrt(diff * diff + self.eps ** 2).mean()


class SSIMLoss(nn.Module):
    """Differentiable SSIM loss for structural similarity preservation."""

    def __init__(self, window_size=11, size_average=True):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self._create_window(window_size, 1)

    @staticmethod
    def _gaussian(window_size, sigma):
        gauss = torch.tensor([
            math.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
            for x in range(window_size)
        ])
        return gauss / gauss.sum()

    def _create_window(self, window_size, channel):
        _1D = self._gaussian(window_size, 1.5).unsqueeze(1)
        _2D = _1D.mm(_1D.t()).float().unsqueeze(0).unsqueeze(0)
        return _2D.expand(channel, 1, window_size, window_size).contiguous()

    def _ssim(self, img1, img2, window, window_size, channel):
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        return ssim_map.mean() if self.size_average else ssim_map.mean(1).mean(1).mean(1)

    def forward(self, img1, img2):
        channel = img1.shape[1]
        if channel != self.channel or self.window.data.type() != img1.data.type():
            self.window = self._create_window(self.window_size, channel)
            self.channel = channel
        self.window = self.window.to(img1.device).type_as(img1)
        return 1 - self._ssim(img1, img2, self.window, self.window_size, channel)


# ---------------------------------------------------------------------------
# Main codec training loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-opt", type=str, required=True, help="Path to codec pretrain YAML.")
    args = parser.parse_args()
    opt = option.parse(args.opt, is_train=True)
    opt = option.dict_to_nonedict(opt)

    # ── Device selection (MPS, CUDA, CPU) ─────────────────────────────────
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[Codec Pretrain] Using device: {device}")

    # ── Logging / directories ──────────────────────────────────────────────
    util.mkdir_and_rename(opt["path"]["experiments_root"])
    util.mkdirs(
        path for key, path in opt["path"].items()
        if key != "experiments_root"
        and "pretrain_model" not in key
        and "resume" not in key
    )
    util.setup_logger(
        "base", opt["path"]["log"], "train_codec_" + opt["name"],
        level=logging.INFO, screen=True, tofile=True
    )
    logger = logging.getLogger("base")

    # ── Dataset ────────────────────────────────────────────────────────────
    train_set = create_dataset(opt["datasets"]["train"])
    train_loader = create_dataloader(train_set, opt["datasets"]["train"], opt, None)
    logger.info(f"Codec pretraining on {len(train_set)} GT images.")

    # ── Build codec ────────────────────────────────────────────────────────
    from models import modules as M
    codec_opt = opt["network_L"]
    which_model = codec_opt.get("which_model_L", codec_opt.get("which_model"))
    codec = getattr(M, which_model)(**codec_opt["setting"]).to(device)

    total_params = sum(p.numel() for p in codec.parameters())
    logger.info(f"Codec parameters: {total_params:,d}")

    # ── Losses ─────────────────────────────────────────────────────────────
    charb_loss = CharbonnierLoss(eps=1e-3).to(device)
    ssim_loss = SSIMLoss().to(device)
    ssim_weight = 0.1   # Combined loss = Charbonnier + 0.1 × SSIM

    # ── Optimiser ─────────────────────────────────────────────────────────
    niter = int(opt["train"]["niter"])
    optimizer = torch.optim.AdamW(codec.parameters(), lr=float(opt["train"]["lr_G"]),
                                   betas=(0.9, 0.999), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=niter, eta_min=1e-7
    )

    # ── Save helpers ───────────────────────────────────────────────────────
    save_dir = os.path.join(opt["path"]["experiments_root"], "models")
    os.makedirs(save_dir, exist_ok=True)

    def save_codec(step_label):
        path = os.path.join(save_dir, f"L_{step_label}.pth")
        torch.save({"params": codec.state_dict()}, path)
        logger.info(f"Saved codec checkpoint: {path}")

    # ── Training loop ──────────────────────────────────────────────────────
    codec.train()
    current_step = 0
    best_loss = float("inf")
    epoch = 0

    logger.info(f"Starting codec pretraining for {niter} iterations...")
    while current_step < niter:
        epoch += 1
        for train_data in train_loader:
            current_step += 1
            if current_step > niter:
                break

            GT = train_data["GT"].to(device)

            optimizer.zero_grad()

            # Encode then decode (auto-encoder round-trip)
            with torch.set_grad_enabled(True):
                latent, hidden = codec.encode(GT)
                recon = codec.decode(latent, hidden)

            # Crop recon to GT size (codec may pad)
            recon = recon[..., : GT.shape[2], : GT.shape[3]]

            loss_c = charb_loss(recon, GT)
            loss_s = ssim_loss(recon, GT)
            loss = loss_c + ssim_weight * loss_s

            loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if current_step % int(opt["logger"]["print_freq"]) == 0:
                lr_now = optimizer.param_groups[0]["lr"]
                logger.info(
                    f"<epoch:{epoch:3d}, iter:{current_step:8,d}, lr:{lr_now:.3e}> "
                    f"loss:{loss.item():.4e} (charb:{loss_c.item():.4e} + ssim:{loss_s.item():.4e})"
                )

            if current_step % int(opt["logger"]["save_checkpoint_freq"]) == 0:
                save_codec(current_step)
                if loss.item() < best_loss:
                    best_loss = loss.item()
                    save_codec("best")

    save_codec("latest")
    logger.info(
        f"\n{'='*60}\n"
        f"Codec pretraining done.\n"
        f"Best loss: {best_loss:.6f}\n"
        f"Final checkpoint: {os.path.join(save_dir, 'L_latest.pth')}\n"
        f"→ Set this path as pretrain_model_L in latent-vitformer-derain.yml\n"
        f"{'='*60}"
    )


if __name__ == "__main__":
    main()
