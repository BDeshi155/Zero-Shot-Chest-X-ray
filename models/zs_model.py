"""Full zero-shot model (Section 4): global dual-encoder branch + text-query fusion branch.

    z(c,i) = tau * [g(x,pos_ci) - g(x,neg_ci)] + lambda * [f(x,pos_ci) - f(x,neg_ci)] + b
    p_c    = sigmoid( mean_i z(c,i) )

tau, lambda, b are shared scalars. No parameter depends on the number of classes (R2).

v1.5 report alignment (cfg.report.enabled): the SAME text adapter / fusion also scores image x report
sentence pairs (global: cosine, fusion: matching score), each with its own scalar scale and bias
(rep_*; scalars, so R2 still holds). Inference / the classification path is unchanged.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.protocol import assert_no_class_specific_params
from models.fusion import FusionTransformer
from models.image_encoder import ImageEncoder
from models.text_adapter import OnlineTextEncoder, TextAdapter


class ZeroShotModel(nn.Module):
    def __init__(self, cfg, text_hidden_dim, text_n_layers, log=None):
        super().__init__()
        mc = cfg.model
        self.use_global, self.use_fusion = bool(mc.use_global), bool(mc.use_fusion)
        assert self.use_global or self.use_fusion
        assert mc.scoring in ("diff", "pos_only")
        self.scoring = mc.scoring
        self.image_encoder = ImageEncoder(cfg, log)
        D, d = self.image_encoder.embed_dim, mc.dim
        if self.use_global:
            self.img_global = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, mc.img_proj_hidden), nn.GELU(),
                                            nn.Dropout(mc.img_proj_dropout), nn.Linear(mc.img_proj_hidden, d))
        if self.use_fusion:
            self.patch_proj = nn.Sequential(nn.Linear(D, d), nn.LayerNorm(d))
            fc = mc.fusion
            self.fusion = FusionTransformer(d, fc.layers, fc.heads, fc.ffn, fc.dropout, mc.score_hidden,
                                            chunk=fc.prompt_chunk, chunk_eval=fc.get("prompt_chunk_eval", 60),
                                            grad_checkpointing=fc.grad_checkpointing,
                                            token_dropout=mc.text_token_dropout, noise_std=mc.text_noise_std)
        self.text_adapter = TextAdapter(text_hidden_dim, text_n_layers, d, mc.attnpool_heads,
                                        self.use_global, self.use_fusion)
        self.text_online = None
        if cfg.text.finetune_last_n and int(cfg.text.finetune_last_n) > 0:
            self.text_online = OnlineTextEncoder(cfg.text.model_name, text_n_layers, int(cfg.text.finetune_last_n))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / mc.temperature_init)))
        self.logit_scale_max = math.log(mc.logit_scale_max)
        self.lam = nn.Parameter(torch.tensor(float(mc.lambda_init)))
        self.bias = nn.Parameter(torch.tensor(float(mc.bias_init)))
        rc = cfg.get("report") or {}
        self.report = bool(rc.get("enabled", False))
        if self.report:      # SigLIP-style init: logit = scale * score + bias, bias = prior of a positive pair
            b0 = float(rc.get("bias_init", -2.5))
            if self.use_global:
                self.rep_logit_scale_g = nn.Parameter(torch.tensor(math.log(float(rc.get("scale_init_global", 10.0)))))
                self.rep_bias_g = nn.Parameter(torch.tensor(b0))
            if self.use_fusion:
                self.rep_scale_f = nn.Parameter(torch.tensor(float(rc.get("scale_init_fusion", 1.0))))
                self.rep_bias_f = nn.Parameter(torch.tensor(b0))

    # ------------------------------------------------------------------ parameter bookkeeping
    def param_groups_by_role(self):
        """dict role -> list[(name, param)] over ALL potentially-trainable params."""
        roles = {"lora": [], "norm": [], "head": [], "scalar": [], "text_ft": []}
        for n, p in self.named_parameters():
            if n.startswith("image_encoder."):
                if ".lora_A" in n or ".lora_B" in n:
                    roles["lora"].append((n, p))
                elif n.startswith("image_encoder.vit.norm."):
                    roles["norm"].append((n, p))
            elif n.startswith("text_online."):
                if any(f"encoder.layer.{i}." in n for i in self.text_online.trainable_layers):
                    roles["text_ft"].append((n, p))
            elif n in ("logit_scale", "lam", "bias") or n.startswith("rep_"):
                roles["scalar"].append((n, p))
            else:
                roles["head"].append((n, p))
        return roles

    def trainable_names(self):
        return [n for r in self.param_groups_by_role().values() for n, _ in r]

    def trainable_state_dict(self):
        names = set(self.trainable_names())
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if n in names}

    def load_trainable_state_dict(self, sd, strict=True):
        own = dict(self.named_parameters())
        names = set(self.trainable_names())
        missing = sorted(names - set(sd))
        unexpected = sorted(set(sd) - names)
        if strict and (missing or unexpected):
            raise RuntimeError(f"trainable state mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        with torch.no_grad():
            for n, v in sd.items():
                if n in own:
                    own[n].copy_(v.to(own[n].device, own[n].dtype))

    def init_from_state_dict(self, sd):
        """Warm start from another run's checkpoint (e.g. the label-template model's best EMA). Only the
        new report scalars may be missing; anything else missing/unexpected means a different model."""
        names = set(self.trainable_names())
        missing = sorted(names - set(sd))
        unexpected = sorted(set(sd) - names)
        bad_missing = [n for n in missing if not n.startswith("rep_")]
        if bad_missing or unexpected:
            raise RuntimeError(f"init checkpoint does not match this model: missing={bad_missing[:5]} "
                               f"unexpected={unexpected[:5]}")
        own = dict(self.named_parameters())
        with torch.no_grad():
            for n, v in sd.items():
                own[n].copy_(v.to(own[n].device, own[n].dtype))
        return missing

    def set_stage(self, stage):
        self.image_encoder.set_stage(stage)

    def check_r2(self, n_classes_list):
        assert_no_class_specific_params(self, set(n_classes_list) | {35, 40, 45})

    # ------------------------------------------------------------------ encoders
    def tau(self):
        return self.logit_scale.clamp(max=self.logit_scale_max).exp()

    def encode_image(self, x):
        h_cls, P = self.image_encoder(x)
        v = F.normalize(self.img_global(h_cls).float(), dim=-1) if self.use_global else None
        Pp = self.patch_proj(P) if self.use_fusion else None
        return {"h_cls": h_cls, "P": P, "v": v, "Pp": Pp}

    def encode_text(self, tb):
        if self.text_online is not None:
            hidden = self.text_online(tb["input_ids"], tb["attn_mask"])
        else:
            hidden = tb["hidden"]
        t, Q = self.text_adapter(hidden, tb["attn_mask"])
        return {"t": t, "Q": Q}

    def raw_scores(self, img, txt, tb):
        """g [B, P] cosine sims, f [B, P] fusion scores (None if branch disabled)."""
        g = None
        if self.use_global:                     # cosine in fp32 (pos-neg differences are small)
            with torch.autocast(device_type=img["v"].device.type, enabled=False):
                g = img["v"].float() @ txt["t"].float().t()
        f = self.fusion(img["Pp"], txt["Q"], tb["attn_mask"], tb["name_mask"], tb["special"]).float() \
            if self.use_fusion else None
        return g, f

    def reduce_pairs(self, s, C, K):
        """s [B, C*K*2] -> [B, C, K] (pos - neg, or pos only)."""
        s = s.view(s.shape[0], C, K, 2)
        return s[..., 0] - s[..., 1] if self.scoring == "diff" else s[..., 0]

    # ------------------------------------------------------------------ training forward
    def forward(self, x, tb, C, K, with_teacher=False, rtb=None):
        img = self.encode_image(x)
        txt = self.encode_text(tb)
        g, f = self.raw_scores(img, txt, tb)
        b = self.bias.float()
        zg = self.tau().float() * self.reduce_pairs(g, C, K).mean(-1) if g is not None else None
        zf = self.lam.float() * self.reduce_pairs(f, C, K).mean(-1) if f is not None else None
        z = b + (zg if zg is not None else 0.0) + (zf if zf is not None else 0.0)
        out = {"z": z, "zg": zg, "zf": zf, "b": b}
        if rtb is not None:                     # image x report-sentence logits [B, B_r]
            assert self.report, "report batch given but cfg.report.enabled is false"
            rt = self.encode_text(rtb)
            rg, rf = self.raw_scores(img, rt, rtb)
            if rg is not None:
                out["rep_g"] = self.rep_logit_scale_g.clamp(max=self.logit_scale_max).exp().float() * rg \
                    + self.rep_bias_g.float()
            if rf is not None:
                out["rep_f"] = self.rep_scale_f.float() * rf + self.rep_bias_f.float()
        if with_teacher:
            t_cls, t_P = self.image_encoder.forward_teacher(x)
            out.update({"s_cls": img["h_cls"], "s_P": img["P"], "t_cls": t_cls, "t_P": t_P})
        return out

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def components(self, x, txt, tb, C, K):
        """Mean over templates of the (pos-neg) global / fusion scores: dg, df [B, C] (unscaled)."""
        img = self.encode_image(x)
        g, f = self.raw_scores(img, txt, tb)
        dg = self.reduce_pairs(g.float(), C, K).mean(-1) if g is not None else None
        df = self.reduce_pairs(f.float(), C, K).mean(-1) if f is not None else None
        return dg, df

    @torch.no_grad()
    def components_pn(self, x, txt, tb, C, K):
        """v6: template-mean POSITIVE and NEGATIVE prompt scores per class and branch, [B, C] each
        (gp/gn = global cosine, fp/fn = fusion score; None if the branch is off). dg == gp - gn exactly."""
        img = self.encode_image(x)
        g, f = self.raw_scores(img, txt, tb)
        out = {}
        for k, s in (("g", g), ("f", f)):
            if s is None:
                out[k + "p"] = out[k + "n"] = None
                continue
            s = s.float().view(s.shape[0], C, K, 2)
            out[k + "p"], out[k + "n"] = s[..., 0].mean(-1), s[..., 1].mean(-1)
        return out

    def combine(self, dg, df, branch="both"):
        """Logits from components (numpy or torch). branch: both | global | fusion."""
        tau, lam, b = self.tau().item(), self.lam.item(), self.bias.item()
        if branch == "global":
            assert dg is not None, "global branch disabled in this model"
            return tau * dg + b
        if branch == "fusion":
            assert df is not None, "fusion branch disabled in this model"
            return lam * df + b
        assert branch == "both", branch
        out = b
        if dg is not None:
            out = out + tau * dg
        if df is not None:
            out = out + lam * df
        return out
