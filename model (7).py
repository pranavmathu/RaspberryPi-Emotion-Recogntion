"""Dual-head ResNet-50 for AU intensity + presence (report 5.2, 6.3)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from common.constants import NUM_AUS


class MixStyle(nn.Module):
    """Mix per-sample feature statistics (style) within a batch; train-time only."""

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p, self.eps = p, eps
        self.beta = torch.distributions.Beta(alpha, alpha)

    def forward(self, x):
        if not self.training or torch.rand(1).item() > self.p or x.size(0) < 2:
            return x
        b = x.size(0)
        mu = x.mean(dim=[2, 3], keepdim=True)
        sig = (x.var(dim=[2, 3], keepdim=True, unbiased=False) + self.eps).sqrt()
        mu, sig = mu.detach(), sig.detach()
        x_norm = (x - mu) / sig
        lam = self.beta.sample((b, 1, 1, 1)).to(x.device)
        perm = torch.randperm(b, device=x.device)
        mu_mix = mu * lam + mu[perm] * (1 - lam)
        sig_mix = sig * lam + sig[perm] * (1 - lam)
        return x_norm * sig_mix + mu_mix


class DualHeadAUNet(nn.Module):
    """forward(x) -> (presence_logits [B,17], intensity [B,17] in [0,1])."""

    def __init__(self, num_aus: int = NUM_AUS, pretrained: bool = True,
                 mixstyle: bool = True, dropout: float = 0.2):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        r = torchvision.models.resnet50(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.mix1 = MixStyle() if mixstyle else nn.Identity()
        self.mix2 = MixStyle() if mixstyle else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d(1)

        def head():
            return nn.Sequential(nn.Dropout(dropout), nn.Linear(2048, 512),
                                 nn.ReLU(inplace=True), nn.Linear(512, num_aus))

        self.intensity_head = head()   # primary head
        self.presence_head = head()    # supporting head

    def forward(self, x):
        x = self.stem(x)
        x = self.mix1(self.layer1(x))
        x = self.mix2(self.layer2(x))
        x = self.layer4(self.layer3(x))
        f = torch.flatten(self.pool(x), 1)
        return self.presence_head(f), torch.sigmoid(self.intensity_head(f))
