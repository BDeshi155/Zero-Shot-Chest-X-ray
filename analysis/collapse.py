"""Label-free collapse check of the unseen-class scores (reads predictions, never labels).

Question: does an unseen prompt behave like its own finding, or has it collapsed onto another
class ("Normal" in particular, or a single shared "abnormal" direction)?  Signals per unseen class:
  * rho(Normal)      Spearman correlation of its logit with the Normal logit over all test images
                     (strongly positive = the prompt mostly measures "normal-ness")
  * nearest seen     the 3 seen classes whose logits it follows most closely
  * spread           logit std; near 0 = the score hardly changes between images
  * frontal - lateral  mean logit difference by view (a large gap = view, not finding, drives it)
and over the 5 unseen classes: mean pairwise rho (all high = one shared direction).

  python -m analysis.collapse --pred baseline=RUN/predictions/test_ep06_..parquet --pred full=... \
         --h5_dir H5 --out OUT
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common.constants import UNSEEN_CLASSES
from common.protocol import read_csv_guarded


def logits(df, classes):
    P = np.clip(df[classes].to_numpy(np.float64), 1e-12, 1 - 1e-12)
    return pd.DataFrame(np.log(P) - np.log1p(-P), columns=classes)


def analyse(pq, h5_dir):
    df = pd.read_parquet(pq)
    df["dicom_id"] = df["dicom_id"].astype(str)
    classes = [c for c in df.columns if c not in ("dicom_id", "subject_id", "study_id")]
    unseen = [c for c in UNSEEN_CLASSES if c in classes and df[c].notna().all()]
    seen = [c for c in classes if c not in UNSEEN_CLASSES]
    L = logits(df, unseen + seen)
    R = L.rank().corr()                                   # Spearman = Pearson on ranks
    fr = None
    idx_p = os.path.join(h5_dir, "test_index.csv")
    if os.path.exists(idx_p):
        idx = read_csv_guarded(idx_p)
        if "frontal_rule" in idx.columns:
            m = dict(zip(idx["dicom_id"].astype(str), idx["frontal_rule"].astype(int)))
            fr = df["dicom_id"].map(m).to_numpy()
    res = {}
    for c in unseen:
        near = R.loc[c, seen].sort_values(ascending=False)
        r = {"rho_normal": float(R.loc[c, "Normal"]) if "Normal" in seen else None,
             "nearest_seen": [(n, round(float(v), 3)) for n, v in near.head(3).items()],
             "logit_std": float(L[c].std()), "mean_prob": float(df[c].mean())}
        if fr is not None and (fr > 0).any() and (fr == 0).any():
            r["frontal_minus_lateral"] = float(L.loc[fr > 0, c].mean() - L.loc[fr == 0, c].mean())
        res[c] = r
    pair = R.loc[unseen, unseen].to_numpy()
    iu = np.triu_indices(len(unseen), 1)
    return res, float(pair[iu].mean()) if len(unseen) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser(description="label-free unseen-score collapse check")
    ap.add_argument("--pred", action="append", required=True, help="label=path.parquet (repeatable)")
    ap.add_argument("--h5_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md, js = ["# Unseen scores: label-free collapse check (test predictions, no labels)\n"], {}
    for item in a.pred:
        name, path = item.split("=", 1)
        res, pair = analyse(path, a.h5_dir)
        js[name] = {"file": os.path.basename(path), "per_class": res, "mean_pairwise_rho_unseen": pair}
        md += [f"\n## {name}  ({os.path.basename(path)})\n",
               f"mean pairwise Spearman among the unseen classes: **{pair:.3f}** (high = one shared direction)\n",
               "| class | rho(Normal) | nearest seen (rho) | logit std | frontal − lateral |", "|---|---|---|---|---|"]
        for c, r in res.items():
            fl = r.get("frontal_minus_lateral")
            md.append(f"| {c} | {r['rho_normal']:+.3f} | " + ", ".join(f"{n} {v:+.2f}" for n, v in r["nearest_seen"])
                      + f" | {r['logit_std']:.3f} | {'' if fl is None else f'{fl:+.3f}'} |")
    md.append("\nreading: rho(Normal) > ~0.5, or a nearest seen class that is anatomically unrelated, means the prompt "
              "is not measuring its own finding. This is a hypothesis generator only; it contains no accuracy.")
    open(os.path.join(a.out, "collapse.md"), "w").write("\n".join(md) + "\n")
    json.dump(js, open(os.path.join(a.out, "collapse.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
