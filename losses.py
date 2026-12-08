"""Hybrid loss L = l1*ASL + l2*MSE (l1 = l2 = 0.5).

ASL (asymmetric loss) handles the heavily imbalanced binary AU *presence* labels;
MSE regresses AU *intensity*. (The report text swaps these two in one sentence; this
assignment matches its own justification of ASL for rare, binary-active AUs.)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 1.0,
                 clip: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gn, self.gp, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, targets):
        """Returns per-sample loss [B] (mean over AUs)."""
        p = torch.sigmoid(logits)
        p_neg = (1 - p + self.clip).clamp(max=1) if self.clip > 0 else 1 - p
        log_pos = targets * torch.log(p.clamp(min=self.eps))
        log_neg = (1 - targets) * torch.log(p_neg.clamp(min=self.eps))
        pt = p * targets + p_neg * (1 - targets)
        gamma = self.gp * targets + self.gn * (1 - targets)
        w = torch.pow(1 - pt, gamma)
        return (-(log_pos + log_neg) * w).mean(dim=1)


class AULoss(nn.Module):
    def __init__(self, lambda_asl: float = 0.5, lambda_mse: float = 0.5):
        super().__init__()
        self.l1, self.l2 = lambda_asl, lambda_mse
        self.asl = AsymmetricLoss()

    def forward(self, presence_logits, intensity_pred, y_presence, y_intensity,
                per_sample: bool = False):
        asl = self.asl(presence_logits, y_presence)
        mse = ((intensity_pred - y_intensity) ** 2).mean(dim=1)
        total = self.l1 * asl + self.l2 * mse
        return total if per_sample else total.mean()
