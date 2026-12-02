"""Collect metrics_summary.json of all evaluated runs -> comparison tables (CSV + Markdown).

  python -m analysis.make_tables --out /kaggle/working/tables \
      --run "CheXzero (B1)=/kaggle/working/zsxr_runs/baselines/B1_chexzero/eval_*/metrics_summary.json" \
      --run "CXR-CML (B2)=/kaggle/working/zsxr_runs/baselines/B2_cxrcml/eval_*/metrics_summary.json" \
      --run "Ours=/kaggle/working/zsxr_runs/zs_v1/seed*/predictions/eval_*/metrics_summary.json"
A method with several files (seeds) is reported as mean ± std; a single run shows its 95% CI.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.constants import REPORTED_ROWS  # noqa

COLS = [("mAUROC_seen", "Total AUC (seen 40)"), ("mAUROC_base", "Base AUC"), ("mAUROC_rare", "Rare AUC"),
        ("mAP_seen", "mAP seen"), ("mAP_unseen", "mAP unseen"), ("H_mAP_seen_unseen", "H (mAP)"),
        ("mAUROC_unseen", "AUROC unseen"), ("H_mAUROC_seen_unseen", "H (AUROC)"), ("mAP_all", "mAP all 45")]


def fmt(vals, cis):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return "n/a"
    if len(vals) == 1:
        ci = cis[0] if cis else None
        if ci and not any(c is None or (isinstance(c, float) and np.isnan(c)) for c in ci):
            return f"{vals[0]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
        return f"{vals[0]:.3f}"
    return f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f} (n={len(vals)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help='"Method name=glob/to/metrics_summary.json"')
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, per_class = [], []
    for r in REPORTED_ROWS:
        rows.append({"Method": r["method"], "Total AUC (seen 40)": f"{r['total_auc']:.3f}",
                     "Base AUC": f"{r['base_auc']:.3f}", "Rare AUC": f"{r['rare_auc']:.3f}",
                     "source": "as reported (different split, not directly comparable)"})
    for spec in args.run:
        name, pattern = spec.split("=", 1)
        files = sorted(glob.glob(pattern))
        if not files:
            print(f"[warn] no files for {name}: {pattern}")
            continue
        sums = [json.load(open(f)) for f in files]
        row = {"Method": name, "source": f"our run, official frontal test split ({len(files)} run(s))"}
        for key, label in COLS:
            row[label] = fmt([s["point"].get(key) for s in sums], [s["ci"].get(key) for s in sums])
        rows.append(row)
        for f in files:
            pc = pd.read_csv(os.path.join(os.path.dirname(f), "metrics_per_class.csv"))
            pc.insert(0, "method", name)
            pc.insert(1, "run", os.path.basename(os.path.dirname(f)))
            per_class.append(pc)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(args.out, "comparison_table.csv"), index=False)
    with open(os.path.join(args.out, "comparison_table.md"), "w") as fh:
        try:
            fh.write(tab.fillna("").to_markdown(index=False))
        except ImportError:                      # 'tabulate' not installed
            t = tab.fillna("")
            fh.write("| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n")
            for _, r in t.iterrows():
                fh.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
    if per_class:
        pd.concat(per_class).to_csv(os.path.join(args.out, "per_class_all_methods.csv"), index=False)
    print(tab.fillna("").to_string(index=False))


if __name__ == "__main__":
    main()
