"""Minimal LoRA with a runtime scale s (WiSE-FT style interpolation; s=0 -> original model)."""
import math
from contextlib import contextmanager

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=16, alpha=32, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_scale = 1.0     # runtime interpolation factor s
        self.enabled = True

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        y = self.base(x)
        if self.enabled and self.lora_scale != 0.0:
            d = (self.dropout(x) @ self.lora_A.t().to(x.dtype)) @ self.lora_B.t().to(x.dtype)
            y = y + d * (self.scaling * self.lora_scale)
        return y


def inject_lora(model, blocks, targets, r, alpha, dropout):
    """Replace target nn.Linear layers inside the given block indices. Returns #wrapped."""
    n = 0
    for bi in blocks:
        blk = model.blocks[bi]
        for parent_name, parent in list(blk.named_modules()):
            for child_name, child in list(parent.named_children()):
                if child_name in targets and isinstance(child, nn.Linear):
                    setattr(parent, child_name, LoRALinear(child, r, alpha, dropout))
                    n += 1
    return n


def lora_modules(model):
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def set_lora(model, enabled=None, scale=None):
    for m in lora_modules(model):
        if enabled is not None:
            m.enabled = enabled
        if scale is not None:
            m.lora_scale = float(scale)


@contextmanager
def lora_scale_ctx(model, scale):
    mods = lora_modules(model)
    old = [m.lora_scale for m in mods]
    for m in mods:
        m.lora_scale = float(scale)
    try:
        yield
    finally:
        for m, s in zip(mods, old):
            m.lora_scale = s
