"""Label-free diagnostic of the text side: does the trained adapter keep the 45 class prompts apart,
or collapse them (the failure seen in the label-template model: unseen prompts ~0.98 cosine to "Normal")?

Uses only the prompt bank (frozen CXR-BERT features) and the text-adapter weights of each checkpoint.
No image, no label is read -> allowed before the one-time test evaluation.

  python -m analysis.text_space --config C --opts ... \
      --ckpt base=/path/ep06_ema.pt --ckpt report=/path/ep02_ema.pt --out /path/text_space

Per checkpoint (global-branch embedding t of the POSITIVE prompts, averaged over the 6 templates):
  mean_cos_all      mean cosine between different classes (lower = more spread out)
  eff_dim           participation ratio of the centred class embeddings (higher = less collapsed)
  per unseen class  cosine to Normal, nearest 5 classes, pos-vs-neg prompt cosine,
                    rank agreement (Spearman) with the frozen CXR-BERT neighbourhood
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from common.config import load_config
from common.constants import UNSEEN_CLASSES
from common.utils import torch_load
from data.prompts import TextBank
from models.text_adapter import TextAdapter


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def class_embeddings(bank, emb):
    """emb [P, d] per prompt row -> pos [C, d], neg [C, d] (template-averaged, L2-normed)."""
    C = len(bank.classes)
    idx = bank.index(bank.classes, list(range(6)))          # [C, 6, 2]
    pos = F.normalize(emb[idx[..., 0]].mean(1), dim=-1)
    neg = F.normalize(emb[idx[..., 1]].mean(1), dim=-1)
    assert pos.shape[0] == C
    return pos, neg


def frozen_space(bank):
    h = bank.hidden[:, -1]                                   # last layer [P, T, H]
    m = (bank.attn_mask & ~bank.special).float().unsqueeze(-1)
    return F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)


def adapter_space(cfg, bank, ckpt):
    mc = cfg.model
    ad = TextAdapter(bank.hidden_dim, bank.n_layers, mc.dim, mc.attnpool_heads, bool(mc.use_global), False)
    sd = torch_load(ckpt)
    sd = sd.get("state", sd)
    own = {k[len("text_adapter."):]: v for k, v in sd.items() if k.startswith("text_adapter.")}
    missing, unexpected = ad.load_state_dict(own, strict=False)
    assert not [m for m in missing if not m.startswith("token_proj")], f"adapter weights missing: {missing}"
    ad.eval()
    with torch.no_grad():
        t, _ = ad(bank.hidden, bank.attn_mask)
    return t


def summarise(name, pos, neg, frozen_pos, classes):
    S = (pos @ pos.T).numpy()
    F0 = (frozen_pos @ frozen_pos.T).numpy()
    C = len(classes)
    off = S[~np.eye(C, dtype=bool)]
    X = pos.numpy() - pos.numpy().mean(0, keepdims=True)
    ev = np.clip(np.linalg.eigvalsh(X.T @ X), 0, None)
    eff = float(ev.sum() ** 2 / (ev ** 2).sum()) if ev.sum() > 0 else 0.0
    ni = classes.index("Normal")
    per = {}
    for c in UNSEEN_CLASSES:
        i = classes.index(c)
        others = [j for j in range(C) if j != i]
        order = sorted(others, key=lambda j: -S[i, j])[:5]
        per[c] = {"cos_normal": round(float(S[i, ni]), 4),
                  "nearest": [(classes[j], round(float(S[i, j]), 3)) for j in order],
                  "pos_neg_cos": round(float((pos[i] @ neg[i]).item()), 4),
                  "spearman_vs_frozen": round(spearman(S[i, others], F0[i, others]), 3)}
    return {"name": name, "mean_cos_all": round(float(off.mean()), 4), "max_cos_all": round(float(off.max()), 4),
            "eff_dim": round(eff, 2), "unseen": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--ckpt", action="append", required=True, help="label=path (repeatable)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config, a.opts)
    bank = TextBank(cfg.paths.text_cache)
    classes = list(bank.classes)
    fpos, fneg = class_embeddings(bank, frozen_space(bank))
    res = [summarise("frozen CXR-BERT (mean-pooled)", fpos, fneg, fpos, classes)]
    for spec in a.ckpt:
        label, path = spec.split("=", 1)
        pos, neg = class_embeddings(bank, adapter_space(cfg, bank, path))
        res.append(summarise(label, pos, neg, fpos, classes))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "text_space.json"), "w"), indent=1)
    lines = ["# Text space (label-free)", "",
             "| space | mean cos (all classes) | max cos | effective dim |", "|---|---|---|---|"]
    lines += [f"| {r['name']} | {r['mean_cos_all']} | {r['max_cos_all']} | {r['eff_dim']} |" for r in res]
    for c in UNSEEN_CLASSES:
        lines += ["", f"## {c}", "", "| space | cos to Normal | pos/neg cos | Spearman vs frozen | nearest |",
                  "|---|---|---|---|---|"]
        for r in res:
            u = r["unseen"][c]
            near = ", ".join(f"{n} {v}" for n, v in u["nearest"])
            lines.append(f"| {r['name']} | {u['cos_normal']} | {u['pos_neg_cos']} | {u['spearman_vs_frozen']} | {near} |")
    md = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "text_space.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
