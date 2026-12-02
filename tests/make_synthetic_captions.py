"""Synthetic report captions for the synthetic world (tests only).

Each TRAIN study gets 1-6 sentences built from its own SEEN labels ("There is edema.", "No pneumothorax."),
so the report loss has a learnable signal. Same file format as the caption pipeline's
s5_clean/study_sentences.parquet (study_id, subject_id, n_sent, sentences joined by newlines).

  python tests/make_synthetic_captions.py --labels <labels.csv> --out <captions.parquet>
         [--leak_val] [--r1 N] [--coverage 0.9]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.constants import SEEN_CLASSES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--leak_val", action="store_true", help="add one VAL study (must trigger a protocol violation)")
    ap.add_argument("--r1", type=int, default=0, help="add N sentences with unseen terms (must be dropped / stop)")
    ap.add_argument("--coverage", type=float, default=0.9)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    df = pd.read_csv(a.labels, usecols=["subject_id", "study_id", "split"] + SEEN_CLASSES)
    tr = df[df["split"] == "train"].groupby(["subject_id", "study_id"])[SEEN_CLASSES].max().reset_index()
    tr = tr.sample(frac=a.coverage, random_state=0)
    rows = []
    for _, r in tr.iterrows():
        pos = [c for c in SEEN_CLASSES if r[c] == 1 and c != "Normal"]
        neg = [c for c in SEEN_CLASSES if r[c] == 0 and c != "Normal"]
        sents = [f"There is {c.lower()}." for c in pos[:3]]
        sents += [f"No {c.lower()}." for c in rng.choice(neg, size=min(2, len(neg)), replace=False)]
        if r.get("Normal", 0) == 1 or not pos:
            sents.append("No acute cardiopulmonary process.")
        rows.append({"subject_id": int(r["subject_id"]), "study_id": f"s{int(r['study_id'])}",
                     "n_sent": len(sents), "sentences": "\n".join(sents)})
    for k in range(a.r1):
        rows[k]["sentences"] += "\nMild dextroscoliosis of the thoracic spine." if k % 2 else "\nThe hila are normal."
    if a.leak_val:
        v = df[df["split"] == "val"].iloc[0]
        rows.append({"subject_id": int(v["subject_id"]), "study_id": int(v["study_id"]), "n_sent": 1,
                     "sentences": "No pneumothorax."})
    out = pd.DataFrame(rows)
    out["study_id"] = out["study_id"].astype(str)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_parquet(a.out, index=False)
    print(f"{len(out)} studies, {out['n_sent'].sum()} sentences -> {a.out}")


if __name__ == "__main__":
    main()
