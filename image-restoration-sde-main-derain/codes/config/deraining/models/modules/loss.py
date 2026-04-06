import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import numpy as np
import sys


class CharbonnierLoss(nn.Module):
    """
    Charbonnier loss: smooth approximation of L1.
    L(x) = sqrt(x^2 + eps^2) - eps
    Better than L1 for image restoration because:
    - Differentiable everywhere (no kink at 0)
    - Robust to outliers like L1
    - Handles fine-detail rain streak residuals better than L2
    """
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, predict: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = predict - target
        loss = torch.sqrt(diff * diff + self.eps * self.eps) - self.eps
        return loss.mean()


class FrequencyLoss(nn.Module):
    """
    Loss in the frequency domain using FFT.
    Penalizes differences in high-frequency components (rain streaks are high-freq artifacts).
    """
    def __init__(self, alpha: float = 0.1):
        super().__init__()
        self.alpha = alpha  # weight for frequency loss relative to spatial loss

    def forward(self, predict: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_fft = torch.fft.fft2(predict, norm='ortho')
        gt_fft = torch.fft.fft2(target, norm='ortho')
        # Magnitude spectrum difference
        diff = torch.abs(pred_fft) - torch.abs(gt_fft)
        return self.alpha * torch.mean(diff * diff)


class MatchingLoss(nn.Module):
    """Unified loss wrapper supporting l1, l2, charbonnier, and charbonnier+freq."""

    def __init__(self, loss_type: str = 'charbonnier', is_weighted: bool = False):
        super().__init__()
        self.is_weighted = is_weighted
        self.loss_type = loss_type

        if loss_type == 'l1':
            self.loss_fn = F.l1_loss
            self.freq_loss = None
        elif loss_type == 'l2':
            self.loss_fn = F.mse_loss
            self.freq_loss = None
        elif loss_type == 'charbonnier':
            self._charb = CharbonnierLoss(eps=1e-3)
            self.loss_fn = None
            self.freq_loss = None
        elif loss_type == 'charbonnier+freq':
            self._charb = CharbonnierLoss(eps=1e-3)
            self.freq_loss = FrequencyLoss(alpha=0.05)
            self.loss_fn = None
        else:
            raise ValueError(
                f"Invalid loss type '{loss_type}'. "
                "Choose from: l1, l2, charbonnier, charbonnier+freq"
            )

    def forward(self, predict: torch.Tensor, target: torch.Tensor, weights=None) -> torch.Tensor:
        if self.loss_type in ('l1', 'l2'):
            loss = self.loss_fn(predict, target, reduction='none')
            loss = einops.reduce(loss, 'b ... -> b (...)', 'mean')
            if self.is_weighted and weights is not None:
                loss = weights * loss
            return loss.mean()
        elif self.loss_type == 'charbonnier':
            return self._charb(predict, target)
        elif self.loss_type == 'charbonnier+freq':
            return self._charb(predict, target) + self.freq_loss(predict, target)
        else:
            raise RuntimeError(f"Unhandled loss_type: {self.loss_type}")


