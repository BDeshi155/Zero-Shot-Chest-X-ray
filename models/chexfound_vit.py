"""Self-contained re-implementation of the CheXFound (DINOv2) ViT.

Why not import the repo code: with xFormers installed its SwiGLU FFN runs a fused kernel that
reads the weights directly, bypassing nn.Linear.forward -> LoRA on w12/w3 would silently do
nothing.  This module keeps the *exact* parameter names of the checkpoint (strict load) and uses
torch SDPA.  tests/test_vit_equivalence.py checks it numerically against the repo implementation.
"""
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import yaml

from common.protocol import assert_image_ckpt_allowed
from common.utils import torch_load

ARCHS = {  # embed_dim, depth, heads
    "vit_small": (384, 12, 6),
    "vit_base": (768, 12, 12),
    "vit_large": (1024, 24, 16),
    "vit_giant2": (1536, 40, 24),
}

# defaults of chexfound/configs/ssl_default_config.yaml (used only for keys missing in config.yaml)
_DEFAULT_STUDENT = dict(arch="vit_large", patch_size=16, layerscale=1.0e-5, ffn_layer="mlp",
                        qkv_bias=True, proj_bias=True, ffn_bias=True, num_register_tokens=0,
                        interpolate_antialias=False, interpolate_offset=0.1, block_chunks=0)


def read_chexfound_config(path):
    with open(path) as f:
        c = yaml.safe_load(f) or {}
    st = dict(_DEFAULT_STUDENT)
    used_default = [k for k in _DEFAULT_STUDENT if k not in (c.get("student") or {})]
    st.update({k: v for k, v in (c.get("student") or {}).items() if k in _DEFAULT_STUDENT})
    img = (c.get("crops") or {}).get("global_crops_size", None)
    if img is None:
        raise ValueError(f"{path}: crops.global_crops_size missing -> cannot infer the resolution")
    st["img_size"] = int(img)
    st["used_defaults"] = used_default
    return st


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Attention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, proj_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class SwiGLUFFN(nn.Module):
    def __init__(self, dim, hidden, bias=True):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden, bias=bias)
        self.w3 = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class Mlp(nn.Module):
    def __init__(self, dim, hidden, bias=True):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def drop_path(x, p, training):
    if p == 0.0 or not training:
        return x
    keep = 1 - p
    mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
    return x * mask / keep


class Block(nn.Module):
    def __init__(self, dim, heads, ffn_layer, mlp_ratio=4.0, qkv_bias=True, proj_bias=True, ffn_bias=True,
                 init_values=None, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads, qkv_bias, proj_bias)
        self.ls1 = LayerScale(dim, init_values) if init_values else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        if ffn_layer in ("swiglufused", "swiglu"):
            hidden = (int(hidden * 2 / 3) + 7) // 8 * 8          # SwiGLUFFNFused rule
            self.mlp = SwiGLUFFN(dim, hidden, ffn_bias)
        elif ffn_layer == "mlp":
            self.mlp = Mlp(dim, hidden, ffn_bias)
        else:
            raise NotImplementedError(ffn_layer)
        self.ls2 = LayerScale(dim, init_values) if init_values else nn.Identity()
        self.drop_path = drop_path

    def forward(self, x):
        x = x + drop_path(self.ls1(self.attn(self.norm1(x))), self.drop_path, self.training)
        x = x + drop_path(self.ls2(self.mlp(self.norm2(x))), self.drop_path, self.training)
        return x


class DinoViT(nn.Module):
    def __init__(self, arch="vit_large", img_size=512, patch_size=16, num_register_tokens=0,
                 ffn_layer="mlp", layerscale=1e-5, qkv_bias=True, proj_bias=True, ffn_bias=True,
                 interpolate_offset=0.1, interpolate_antialias=False, drop_path_rate=0.0, **_):
        super().__init__()
        dim, depth, heads = ARCHS[arch]
        self.embed_dim, self.depth, self.patch_size = dim, depth, patch_size
        self.num_register_tokens = num_register_tokens
        self.interpolate_offset, self.interpolate_antialias = interpolate_offset, interpolate_antialias
        self.img_size = img_size
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        n_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, dim)) if num_register_tokens else None
        self.mask_token = nn.Parameter(torch.zeros(1, dim))
        self.blocks = nn.ModuleList([
            Block(dim, heads, ffn_layer, 4.0, qkv_bias, proj_bias, ffn_bias, layerscale, drop_path_rate)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.grad_checkpointing = False
        self.first_trainable_block = 0     # blocks before this run under no_grad (set by ImageEncoder)

    def interpolate_pos_encoding(self, x, w, h):
        prev = x.dtype
        npatch = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        if npatch == N and w == h:
            return self.pos_embed
        pos = self.pos_embed.float()
        cls_pos, patch_pos = pos[:, 0], pos[:, 1:]
        dim = x.shape[-1]
        w0, h0 = w // self.patch_size, h // self.patch_size
        M = int(math.sqrt(N))
        assert N == M * M
        kw = {}
        if self.interpolate_offset:
            kw["scale_factor"] = (float(w0 + self.interpolate_offset) / M, float(h0 + self.interpolate_offset) / M)
        else:
            kw["size"] = (w0, h0)
        patch_pos = F.interpolate(patch_pos.reshape(1, M, M, dim).permute(0, 3, 1, 2), mode="bicubic",
                                  antialias=self.interpolate_antialias, **kw)
        assert (w0, h0) == patch_pos.shape[-2:]
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, -1, dim)
        return torch.cat((cls_pos.unsqueeze(0), patch_pos), dim=1).to(prev)

    def prepare_tokens(self, x):
        B, _, w, h = x.shape
        x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat((self.cls_token.expand(B, -1, -1), x), dim=1)
        x = x + self.interpolate_pos_encoding(x, w, h)
        if self.register_tokens is not None:
            x = torch.cat((x[:, :1], self.register_tokens.expand(B, -1, -1), x[:, 1:]), dim=1)
        return x

    def forward_prenorm(self, x):
        k0 = self.first_trainable_block
        if k0 > 0:
            with torch.no_grad():
                x = self.prepare_tokens(x)
                for blk in self.blocks[:k0]:
                    x = blk(x)
            x = x.detach()
        else:
            x = self.prepare_tokens(x)
        for blk in self.blocks[k0:]:
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                x = cp.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x

    def split_tokens(self, x_norm):
        return x_norm[:, 0], x_norm[:, 1 + self.num_register_tokens:]

    def forward(self, x):
        xn = self.norm(self.forward_prenorm(x))
        return self.split_tokens(xn)


def remap_chexfound_state_dict(sd):
    if "teacher" in sd:
        sd = sd["teacher"]
    elif "model" in sd and isinstance(sd["model"], dict):
        sd = {k[len("teacher."):]: v for k, v in sd["model"].items() if k.startswith("teacher.")}
    out = {}
    for k, v in sd.items():
        k = k.replace("module.", "")
        if not k.startswith("backbone."):
            continue                                  # dino_head / ibot_head
        k = k[len("backbone."):]
        m = re.match(r"blocks\.(\d+)\.(\d+)\.(.*)", k)  # chunked FSDP layout: blocks.<chunk>.<idx>.
        if m:
            k = f"blocks.{m.group(2)}.{m.group(3)}"
        out[k] = v
    # xFormers SwiGLU without packed weights: w1/w2 -> w12
    for k in [k for k in out if k.endswith("mlp.w1.weight")]:
        pre = k[: -len("w1.weight")]
        out[pre + "w12.weight"] = torch.cat([out.pop(pre + "w1.weight"), out.pop(pre + "w2.weight")], 0)
        if pre + "w1.bias" in out:
            out[pre + "w12.bias"] = torch.cat([out.pop(pre + "w1.bias"), out.pop(pre + "w2.bias")], 0)
    return out


def build_chexfound(cfg_path, ckpt_path, drop_path_rate=0.0, log=None):
    st = read_chexfound_config(cfg_path)
    assert st["arch"] in ARCHS, st["arch"]
    model = DinoViT(**st, drop_path_rate=drop_path_rate)
    raw = torch_load(ckpt_path)
    assert_image_ckpt_allowed(ckpt_path, raw.get("teacher", raw).keys() if isinstance(raw, dict) else [])
    sd = remap_chexfound_state_dict(raw)
    if "pos_embed" in sd:
        n_ck = sd["pos_embed"].shape[1] - 1
        n_cfg = (st["img_size"] // st["patch_size"]) ** 2
        assert n_ck == n_cfg, f"pos_embed has {n_ck} patches, config implies {n_cfg} (img_size {st['img_size']})"
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"CheXFound weights do not match the architecture.\n missing={missing[:10]}\n "
                           f"unexpected={unexpected[:10]}")
    if log:
        log.info(f"CheXFound {st['arch']} patch={st['patch_size']} img={st['img_size']} "
                 f"registers={st['num_register_tokens']} ffn={st['ffn_layer']} layerscale={st['layerscale']} "
                 f"-> {len(sd)} tensors loaded strictly"
                 + (f" (config keys defaulted: {st['used_defaults']})" if st["used_defaults"] else ""))
    return model, st
