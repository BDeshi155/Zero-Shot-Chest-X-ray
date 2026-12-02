"""v6 label-free diagnostic: is the learned "present - absent" direction class-specific, or one shared
"something is abnormal" direction?  (No image, no label.)

For each class c (global branch, template-averaged, L2-normalised adapter embeddings):
    d_c = normalize(t(pos_c) - t(neg_c))
If the d_c of all seen diseases are nearly parallel, the V0 score of ANY class name -- including an unseen one --
is mostly a generic abnormality score. Then the class-contrastive scoring of analysis.scoring is the remedy to test.

  python -m analysis.negation_dir --config C --opts ... --ckpt full=/path/epNN_ema.pt [--ckpt base=...] --out DIR
"""
import argparse
import json
import os

import numpy as np
import torch.nn.functional as F

from analysis.text_space import adapter_space, class_embeddings, frozen_space
from common.config import load_config
from common.constants import NON_DISEASE, UNSEEN_CLASSES
from data.prompts import TextBank


def analyse(name, pos, neg, classes):
    D = F.normalize(pos - neg, dim=-1)
    S = (D @ D.T).numpy()
    seen = [i for i, c in enumerate(classes) if c not in UNSEEN_CLASSES and c not in NON_DISEASE]
    off = S[np.ix_(seen, seen)][~np.eye(len(seen), dtype=bool)]
    common = F.normalize(D[seen].mean(0), dim=-1)
    ni = classes.index("Normal")
    per = {}
    for c in UNSEEN_CLASSES + ["Cardiomegaly", "Pleural Effusion", "Kyphosis", "Emphysema"]:
        i = classes.index(c)
        per[c] = {"cos_common": round(float(D[i] @ common), 3), "cos_normal_dir": round(float(S[i, ni]), 3),
                  "pos_neg_cos": round(float(F.normalize(pos[i], dim=0) @ F.normalize(neg[i], dim=0)), 3)}
    return {"name": name, "seen_dir_mean_cos": round(float(off.mean()), 3),
            "seen_dir_min_cos": round(float(off.min()), 3), "per_class": per}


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
    res = [analyse("frozen CXR-BERT", *class_embeddings(bank, frozen_space(bank)), classes)]
    for spec in a.ckpt:
        label, path = spec.split("=", 1)
        res.append(analyse(label, *class_embeddings(bank, adapter_space(cfg, bank, path)), classes))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "negation_dir.json"), "w"), indent=1)
    L = ["# present-minus-absent direction (global branch, label-free)", "",
         "| space | seen diseases: mean cos of directions | min cos |", "|---|---|---|"]
    L += [f"| {r['name']} | {r['seen_dir_mean_cos']} | {r['seen_dir_min_cos']} |" for r in res]
    for c in res[0]["per_class"]:
        L += ["", f"## {c}", "", "| space | cos to shared direction | cos to Normal's direction | cos(pos, neg) |",
              "|---|---|---|---|"]
        L += [f"| {r['name']} | {r['per_class'][c]['cos_common']} | {r['per_class'][c]['cos_normal_dir']} | "
              f"{r['per_class'][c]['pos_neg_cos']} |" for r in res]
    L += ["", "Reading: mean cos > ~0.8 = one shared direction (V0 scores of new names are mostly generic);",
          "an unseen class with cos to shared direction ~ seen mean and strongly negative cos to Normal's direction",
          "is scored as 'abnormal', not as itself."]
    md = "\n".join(L) + "\n"
    open(os.path.join(a.out, "negation_dir.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
