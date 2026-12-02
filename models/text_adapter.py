"""Trainable text adapter on top of frozen CXR-BERT-general hidden states (Section 4.5)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ScalarMix(nn.Module):
    """ELMo-style: gamma * sum_l softmax(w)_l * h_l   (L + 1 trainable scalars)."""

    def __init__(self, n_layers):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n_layers))
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, h):  # [P, L, T, H]
        a = torch.softmax(self.w, dim=0).to(h.dtype)
        return self.gamma.to(h.dtype) * torch.einsum("l,pltd->ptd", a, h)


class TextAdapter(nn.Module):
    def __init__(self, hidden, n_layers, dim=512, heads=8, use_global=True, use_fusion=True):
        super().__init__()
        self.mix = ScalarMix(n_layers)
        self.use_global, self.use_fusion = use_global, use_fusion
        if use_global:
            self.query = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
            self.pool = nn.MultiheadAttention(hidden, heads, batch_first=True)
            self.global_mlp = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(),
                                            nn.Linear(hidden, dim))
        if use_fusion:
            self.token_proj = nn.Sequential(nn.Linear(hidden, dim), nn.LayerNorm(dim))

    def forward(self, hidden, attn_mask):
        """hidden [P, L, T, H], attn_mask [P, T] bool -> t [P, dim] (L2-normed) | None, Q [P, T, dim] | None"""
        H = self.mix(hidden)
        t = Q = None
        if self.use_global:
            q = self.query.to(H.dtype).expand(H.shape[0], -1, -1)
            pooled, _ = self.pool(q, H, H, key_padding_mask=~attn_mask, need_weights=False)
            t = F.normalize(self.global_mlp(pooled[:, 0]).float(), dim=-1)
        if self.use_fusion:
            Q = self.token_proj(H)
        return t, Q


class OnlineTextEncoder(nn.Module):
    """Ablation 2: CXR-BERT-general run inside the model, last n layers trainable."""

    def __init__(self, model_name, n_layers_out, finetune_last_n):
        super().__init__()
        from transformers import AutoModel
        from common.protocol import assert_text_model_allowed
        assert_text_model_allowed(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        self.n_out = n_layers_out
        for p in self.bert.parameters():
            p.requires_grad_(False)
        n_total = self.bert.config.num_hidden_layers
        self.trainable_layers = list(range(n_total - finetune_last_n, n_total))
        for i in self.trainable_layers:
            for p in self.bert.encoder.layer[i].parameters():
                p.requires_grad_(True)

    def forward(self, input_ids, attn_mask):
        # frozen layers stay in eval mode (no dropout) so they equal the cached features
        self.bert.eval()
        if self.training:
            for i in self.trainable_layers:
                self.bert.encoder.layer[i].train()
        o = self.bert(input_ids=input_ids, attention_mask=attn_mask.long(), output_hidden_states=True)
        return torch.stack(o.hidden_states[-self.n_out:], dim=1)
