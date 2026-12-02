"""Asymmetric loss (Section 5.1) with per-class positive weights (5.2, loss-only -> R2 safe)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def positive_weights(n_pos, n_total, lo=0.5, hi=10.0):
    """w_c = clip( sqrt(N/n_c) / mean_c sqrt(N/n_c), lo, hi ), mean over the classes passed in."""
    n_pos = np.maximum(np.asarray(n_pos, dtype=np.float64), 1.0)
    r = np.sqrt(n_total / n_pos)
    return np.clip(r / r.mean(), lo, hi).astype(np.float32)


class ASL(nn.Module):
    """y=1: -w_c (1-p)^g+ log p      y=0: -p_m^g- log(1-p_m),  p_m = max(p - m, 0)"""

    def __init__(self, gamma_pos=0.0, gamma_neg=4.0, clip=0.05, pos_weight=None):
        super().__init__()
        self.gp, self.gn, self.m = float(gamma_pos), float(gamma_neg), float(clip)
        self.register_buffer("w", None if pos_weight is None else torch.as_tensor(pos_weight, dtype=torch.float32),
                             persistent=False)

    def forward(self, z, y):
        z, y = z.float(), y.float()
        p = torch.sigmoid(z)
        lp = F.logsigmoid(z)
        pos = lp if self.gp == 0 else (1 - p).pow(self.gp) * lp
        if self.w is not None:
            pos = pos * self.w
        if self.m > 0:
            pm = (p - self.m).clamp(min=0)
            ln = torch.log((1 - pm).clamp(min=1e-8))
        else:
            pm = p
            ln = F.logsigmoid(-z)
        neg = ln if self.gn == 0 else pm.pow(self.gn) * ln
        return -(y * pos + (1 - y) * neg).mean()


class WeightedBCE(nn.Module):
    """Ablation 4: plain BCE with the same positive weights."""

    def __init__(self, pos_weight=None):
        super().__init__()
        self.register_buffer("w", None if pos_weight is None else torch.as_tensor(pos_weight, dtype=torch.float32),
                             persistent=False)

    def forward(self, z, y):
        z, y = z.float(), y.float()
        pos = F.logsigmoid(z)
        if self.w is not None:
            pos = pos * self.w
        return -(y * pos + (1 - y) * F.logsigmoid(-z)).mean()


def build_cls_loss(loss_cfg, pos_weight):
    if loss_cfg.type == "asl":
        return ASL(loss_cfg.gamma_pos, loss_cfg.gamma_neg, loss_cfg.clip, pos_weight)
    if loss_cfg.type == "bce":
        return WeightedBCE(pos_weight)
    raise ValueError(loss_cfg.type)
