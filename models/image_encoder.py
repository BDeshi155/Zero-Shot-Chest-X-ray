"""CheXFound ViT-L + LoRA (Section 4.2)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.chexfound_vit import build_chexfound
from models.lora import inject_lora, lora_modules, lora_scale_ctx, set_lora


class ImageEncoder(nn.Module):
    def __init__(self, cfg, log=None):
        super().__init__()
        ic = cfg.image_encoder
        self.vit, self.st = build_chexfound(cfg.paths.chexfound_config, cfg.paths.chexfound_ckpt,
                                            ic.drop_path_rate, log)
        self.embed_dim = self.vit.embed_dim
        self.input_size = int(ic.get("image_size") or self.st["img_size"])
        assert self.input_size % self.st["patch_size"] == 0
        for p in self.vit.parameters():
            p.requires_grad_(False)
        depth = self.vit.depth
        lb = ic.lora.blocks
        self.lora_blocks = list(range(depth)) if lb in (None, "all") else list(range(depth - int(lb), depth))
        n = inject_lora(self.vit, self.lora_blocks, set(ic.lora.targets), ic.lora.r, ic.lora.alpha, ic.lora.dropout)
        expect = len(self.lora_blocks) * len(ic.lora.targets)
        assert n == expect, f"LoRA wrapped {n} layers, expected {expect} (targets {ic.lora.targets})"
        if log:
            log.info(f"LoRA r={ic.lora.r} alpha={ic.lora.alpha} on {len(self.lora_blocks)} blocks "
                     f"x {ic.lora.targets} = {n} linears")
        self.vit.grad_checkpointing = bool(ic.grad_checkpointing)
        self.train_final_norm = bool(ic.train_final_norm)
        self.lora_in_stage1 = bool(ic.get("lora_in_stage1", False))
        # frozen copy of the original final LayerNorm: the distillation teacher is the untouched model
        self.register_buffer("teacher_norm_w", self.vit.norm.weight.detach().clone(), persistent=False)
        self.register_buffer("teacher_norm_b", self.vit.norm.bias.detach().clone(), persistent=False)
        self.register_buffer("mean", torch.tensor(ic.mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(ic.std).view(1, 3, 1, 1), persistent=False)
        self.backbone_trainable = False
        self.set_stage(1)

    # ------------------------------------------------------------------ stage control
    def set_stage(self, stage):
        """stage 1: backbone frozen, LoRA off. stage 2: LoRA on + final LN trainable."""
        self.backbone_trainable = stage >= 2
        # v1.5 warm start: LoRA weights learned earlier stay ACTIVE (but frozen) in stage 1, so the image
        # features equal those of the init checkpoint
        set_lora(self.vit, enabled=self.backbone_trainable or self.lora_in_stage1)
        for m in lora_modules(self.vit):
            m.lora_A.requires_grad_(self.backbone_trainable)
            m.lora_B.requires_grad_(self.backbone_trainable)
        for p in self.vit.norm.parameters():
            p.requires_grad_(self.backbone_trainable and self.train_final_norm)
        self.vit.first_trainable_block = min(self.lora_blocks) if self.backbone_trainable else 0

    def lora_parameters(self):
        return [p for m in lora_modules(self.vit) for p in (m.lora_A, m.lora_B)]

    def norm_parameters(self):
        return list(self.vit.norm.parameters())

    def set_lora_scale(self, s):
        set_lora(self.vit, scale=s)

    # ------------------------------------------------------------------ forward
    def normalize(self, x):
        x = x.float()
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        return (x - self.mean) / self.std

    def forward(self, x):
        x = self.normalize(x)
        if self.backbone_trainable and self.training:
            h = self.vit.norm(self.vit.forward_prenorm(x))
        else:
            with torch.set_grad_enabled(False):
                h = self.vit.norm(self.vit.forward_prenorm(x))
        return self.vit.split_tokens(h)

    @torch.no_grad()
    def forward_teacher(self, x):
        """Original CheXFound (LoRA scale 0, original final LN) -> distillation target."""
        x = self.normalize(x)
        was = self.vit.training
        with lora_scale_ctx(self.vit, 0.0):
            h = self.vit.forward_prenorm(x)
        h = F.layer_norm(h, (self.embed_dim,), self.teacher_norm_w.to(h.dtype), self.teacher_norm_b.to(h.dtype), 1e-6)
        self.vit.train(was)
        return self.vit.split_tokens(h)
