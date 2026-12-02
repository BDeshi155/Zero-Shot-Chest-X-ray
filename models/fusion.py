"""Text-query cross-attention fusion (Section 4.6).

Every prompt is an independent query sequence; all prompts of an image attend to the SAME patch
keys/values, so K/V are projected once per image and layer, and the queries of all prompts in a
chunk are concatenated along the sequence axis (exactly equivalent to running them one by one,
because cross-attention has no query-query interaction).  Self-attention stays per prompt.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp


class SelfAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x, key_mask):  # x [S, T, d], key_mask [S, T] bool (True = valid)
        S, T, d = x.shape
        q, k, v = self.qkv(x).view(S, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask[:, None, None, :])
        return self.o(out.transpose(1, 2).reshape(S, T, d))


class CrossAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)

    def project_kv(self, P):  # P [B, N, d]
        B, N, d = P.shape
        k, v = self.kv(P).view(B, N, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        return k, v  # [B, h, N, dh]

    def forward(self, x, k, v):  # x [B, M, d]
        B, M, d = x.shape
        q = self.q(x).view(B, M, self.h, d // self.h).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k.to(q.dtype), v.to(q.dtype))
        return self.o(out.transpose(1, 2).reshape(B, M, d))


class FusionLayer(nn.Module):
    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa = SelfAttention(d, heads)
        self.ca = CrossAttention(d, heads)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, k, v):  # x [B, p, T, d], mask [B, p, T]
        B, p, T, d = x.shape
        h = self.ln1(x).reshape(B * p, T, d)
        x = x + self.drop(self.sa(h, mask.reshape(B * p, T))).view(B, p, T, d)
        h = self.ln2(x).reshape(B, p * T, d)
        x = x + self.drop(self.ca(h, k, v)).view(B, p, T, d)
        return x + self.drop(self.ffn(self.ln3(x)))


def text_token_dropout(mask, name_mask, special, p):
    """Drop a fraction p of non-special tokens; at least one class-name token always survives."""
    droppable = mask & ~special
    drop = (torch.rand(mask.shape, device=mask.device) < p) & droppable
    nm = name_mask & mask
    all_name_dropped = ((nm & ~drop).sum(-1) == 0) & (nm.sum(-1) > 0)
    drop = drop & ~(all_name_dropped.unsqueeze(-1) & nm)
    return mask & ~drop


class FusionTransformer(nn.Module):
    def __init__(self, d, layers, heads, ffn, dropout, score_hidden, chunk=20, chunk_eval=60,
                 grad_checkpointing=True, token_dropout=0.1, noise_std=0.02):
        super().__init__()
        self.layers = nn.ModuleList([FusionLayer(d, heads, ffn, dropout) for _ in range(layers)])
        self.score_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, score_hidden), nn.GELU(),
                                        nn.Linear(score_hidden, 1))
        self.chunk, self.chunk_eval = chunk, chunk_eval
        self.grad_checkpointing = grad_checkpointing
        self.token_dropout, self.noise_std = token_dropout, noise_std

    def _run_chunk(self, q, mask, *kv):
        x = q
        for li, layer in enumerate(self.layers):
            x = layer(x, mask, kv[2 * li], kv[2 * li + 1])
        m = mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * m).sum(2) / m.sum(2).clamp(min=1.0)
        return self.score_head(pooled).squeeze(-1)  # [B, p]

    def forward(self, Pp, Q, attn_mask, name_mask=None, special=None):
        """Pp [B, N, d] patch tokens, Q [P, T, d] text tokens -> fusion scores f [B, P]."""
        B = Pp.shape[0]
        kv = []
        for layer in self.layers:
            kv.extend(layer.ca.project_kv(Pp))
        chunk = self.chunk if self.training else self.chunk_eval
        outs = []
        for s in range(0, Q.shape[0], chunk):
            q = Q[s:s + chunk].unsqueeze(0).expand(B, -1, -1, -1)
            m = attn_mask[s:s + chunk].unsqueeze(0).expand(B, -1, -1)
            if self.training:
                if self.noise_std > 0:
                    q = q + self.noise_std * torch.randn_like(q)
                if self.token_dropout > 0:
                    m = text_token_dropout(m, name_mask[s:s + chunk].unsqueeze(0).expand(B, -1, -1),
                                           special[s:s + chunk].unsqueeze(0).expand(B, -1, -1),
                                           self.token_dropout)
            if self.grad_checkpointing and self.training and torch.is_grad_enabled():
                outs.append(cp.checkpoint(self._run_chunk, q, m, *kv, use_reentrant=False))
            else:
                outs.append(self._run_chunk(q, m, *kv))
        return torch.cat(outs, dim=1)
