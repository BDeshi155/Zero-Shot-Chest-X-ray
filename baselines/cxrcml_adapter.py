"""B2/B3: CXR-CML is trained with ITS OWN code (your reproduction notebook). This adapter only
(1) exports the official frontal splits so that notebook trains/selects on exactly our data, and
(2) converts its test predictions into our format so eval_test.py scores it identically (R6).

  python -m baselines.cxrcml_adapter export --config configs/base.yaml --out /kaggle/working/cxrcml_splits
      -> cxrcml_train.csv / cxrcml_val.csv (dicom_id, subject_id, study_id, path, 40 seen labels)
         cxrcml_test.csv (dicom_id, subject_id, study_id, path)  -- no labels
  (train CXR-CML on cxrcml_train.csv, select the checkpoint on cxrcml_val.csv seen classes, predict
   all 45 class names on cxrcml_test.csv; B3 = same but with our 6 template pairs)
  python -m baselines.cxrcml_adapter import --config configs/base.yaml --preds their_preds.csv \
      --out /kaggle/working/zsxr_runs/baselines/B2_cxrcml/test_B2.parquet
      their_preds.csv: a dicom_id column + one probability column per class (CSV names)
"""
import argparse
import os

import numpy as np
import pandas as pd

from common.config import load_config
from common.protocol import read_csv_guarded
from common.utils import load_json


def export(cfg, out):
    os.makedirs(out, exist_ok=True)
    st = load_json(os.path.join(cfg.paths.splits_dir, "class_stats.json"))
    seen = st["seen_order"]
    for split in ("train", "val", "test"):
        df = read_csv_guarded(os.path.join(cfg.paths.h5_dir, f"{split}_index.csv"))
        df = df[df["ok"] == 1]
        cols = ["dicom_id", "subject_id", "study_id", "path"] + (seen if split != "test" else [])
        df[cols].to_csv(os.path.join(out, f"cxrcml_{split}.csv"), index=False)
        print(f"{split}: {len(df):,} rows -> {out}/cxrcml_{split}.csv")


def import_preds(cfg, preds, out):
    st = load_json(os.path.join(cfg.paths.splits_dir, "class_stats.json"))
    classes = st["class_order_csv"]
    p = pd.read_parquet(preds) if preds.endswith(".parquet") else pd.read_csv(preds)
    idx = pd.read_csv(os.path.join(cfg.paths.h5_dir, "test_index.csv"))
    idx = idx[idx["ok"] == 1][["dicom_id", "subject_id", "study_id"]]
    p["dicom_id"] = p["dicom_id"].astype(str)
    idx["dicom_id"] = idx["dicom_id"].astype(str)
    missing_rows = set(idx["dicom_id"]) - set(p["dicom_id"])
    assert not missing_rows, f"{len(missing_rows)} test rows have no prediction (R6)"
    have = [c for c in classes if c in p.columns]
    print(f"classes present in predictions: {len(have)}/45; missing -> NaN: {[c for c in classes if c not in have]}")
    m = idx.merge(p[["dicom_id"] + have], on="dicom_id", how="left", validate="one_to_one")
    for c in classes:
        if c not in m.columns:
            m[c] = np.nan
    os.makedirs(os.path.dirname(out), exist_ok=True)
    m[["dicom_id", "subject_id", "study_id"] + classes].to_parquet(out, index=False)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["export", "import"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--preds", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    if args.phase == "export":
        export(cfg, args.out)
    else:
        import_preds(cfg, args.preds, args.out)


if __name__ == "__main__":
    main()
