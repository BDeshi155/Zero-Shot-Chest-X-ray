"""Step 1: labels.csv + image roots -> split CSVs (+ all sanity asserts of Sec. 1 / 14.1-2).

data.views selects the rows: "frontal" (PA/AP, spec 1.3) or "all" (every view). The file names keep the
"_frontal" suffix in both modes so that every downstream script is unchanged; the column `frontal_rule`
(1/2 = frontal by rule 1/2, 0 = lateral/other) tells the views apart.

Outputs (in paths.splits_dir):
  image_index.csv            dicom_id -> image path (selected rows)
  train_frontal.csv          meta + 40 SEEN labels      (unseen dropped at read time, R0)
  val_frontal.csv            meta + 40 SEEN labels      (unseen never kept, R3)
  test_frontal.csv           meta only, NO labels       (the single test index used by every model, R6)
  test_labels_frontal.csv    45 labels of test frontal  (read only by eval_test.py, R5)
  test_labels_all_views.csv  45 labels of all test rows (optional study-level broadcast)
  class_stats.json           train-frontal positives, rare/base groups
  split_report.json          all counts that the paper needs

Run:  python -m data.build_splits --config configs/base.yaml
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from common.config import base_argparser, load_config
from common.constants import ALL_CLASSES_SET, META_COLUMNS, SEEN_CLASSES, UNSEEN_CLASSES
from common.protocol import assert_no_unseen_columns, read_csv_guarded
from common.utils import get_logger, save_json

SPLITS = ("train", "val", "test")


# ------------------------------------------------------------------------------------ helpers
def read_header(path):
    return list(pd.read_csv(path, nrows=0).columns)


def frontal_masks(df, regex, codemeanings):
    vp = df["ViewPosition"]
    vp_str = vp.astype("string").str.strip()
    vp_missing = vp.isna() | (vp_str == "")
    rule1 = vp_str.str.match(regex, na=False).astype(bool) & ~vp_missing
    cm = df["ViewCodeSequence_CodeMeaning"].astype("string").str.strip().str.lower()
    rule2 = vp_missing & cm.isin([c.lower() for c in codemeanings]).fillna(False).astype(bool)
    return rule1.to_numpy(), rule2.to_numpy()


def _id_num(x):
    """MIMIC ids appear as 10000935 / 10000935.0 / 'p10000935' (subject) or 50414267 / 's50414267' (study)."""
    t = str(x).strip()
    if t[:1] in ("p", "P", "s", "S"):
        t = t[1:]
    return int(float(t))


def nested_relpath(subject_id, study_id, dicom_id):
    s = str(_id_num(subject_id))
    return os.path.join(f"p{s[:2]}", f"p{s}", f"s{_id_num(study_id)}", f"{dicom_id}.jpg")


def build_image_index(rows, roots, n_threads, log):
    """rows: DataFrame(dicom_id, subject_id, study_id). Returns DataFrame(dicom_id, path, root)."""
    remaining = rows.set_index("dicom_id")
    found = {}
    for ri, root in enumerate(roots):
        path, layout = root["path"], root.get("layout", "flat")
        if not os.path.isdir(path):
            log.warning(f"image root missing, skipped: {path}")
            continue
        todo = remaining.loc[~remaining.index.isin(list(found.keys()))]
        if len(todo) == 0:
            break
        n0 = len(found)
        if layout == "flat":
            names = {}
            with os.scandir(path) as it:
                for e in it:
                    if e.name.lower().endswith(".jpg"):
                        names[e.name[:-4]] = e.path
            for d in todo.index:
                p = names.get(d)
                if p is not None:
                    found[d] = (p, ri)
        elif layout == "nested":
            t2 = todo.reset_index()
            cands = [(r.dicom_id, os.path.join(path, nested_relpath(r.subject_id, r.study_id, r.dicom_id)))
                     for r in t2.itertuples(index=False)]
            with ThreadPoolExecutor(n_threads) as ex:
                ok = list(ex.map(lambda t: os.path.isfile(t[1]), cands, chunksize=512))
            for (d, p), e in zip(cands, ok):
                if e:
                    found[d] = (p, ri)
        elif layout == "scan":
            for dp, _, fns in os.walk(path):
                for fn in fns:
                    if fn.lower().endswith(".jpg"):
                        d = fn[:-4]
                        if d in todo.index and d not in found:
                            found[d] = (os.path.join(dp, fn), ri)
        else:
            raise ValueError(f"unknown layout {layout}")
        log.info(f"  root[{ri}] {layout:6s} {path}: +{len(found) - n0} images")
    idx = pd.DataFrame([(d, p, r) for d, (p, r) in found.items()], columns=["dicom_id", "path", "root"])
    return idx


# ------------------------------------------------------------------------------------ main
def main():
    ap = base_argparser("build frontal splits")
    ap.add_argument("--reuse_index", action="store_true", help="reuse existing image_index.csv")
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    out = cfg.paths.splits_dir
    os.makedirs(out, exist_ok=True)
    log = get_logger(log_file=os.path.join(out, "build_splits.log"))
    report = {}

    # ---------------------------------------------------------------- header / class check
    header = read_header(cfg.paths.labels_csv)
    missing_meta = [c for c in META_COLUMNS + ["split"] if c not in header]
    assert not missing_meta, f"labels.csv lacks columns {missing_meta}"
    label_cols = [c for c in header if c not in META_COLUMNS and c != "split"]
    assert set(label_cols) == ALL_CLASSES_SET, (
        f"label columns mismatch.\n extra={set(label_cols) - ALL_CLASSES_SET}\n "
        f"missing={ALL_CLASSES_SET - set(label_cols)}")
    assert len(label_cols) == 45
    csv_class_order = label_cols
    seen_order = [c for c in csv_class_order if c in SEEN_CLASSES]      # CSV order kept
    unseen_order = [c for c in csv_class_order if c in UNSEEN_CLASSES]
    log.info(f"labels.csv: {len(header)} columns, 45 label columns verified")

    # ---------------------------------------------------------------- R0: never parse unseen for train/val
    df = read_csv_guarded(cfg.paths.labels_csv)          # unseen columns excluded at parser level
    assert_no_unseen_columns(df, "labels.csv (seen view)")
    log.info(f"labels.csv rows: {len(df):,}")
    report["labels_rows"] = len(df)
    assert set(df["split"].unique()) <= set(SPLITS), df["split"].unique()
    vals = df[seen_order].to_numpy()
    assert not np.isnan(vals.astype(float)).any(), "NaN in seen label columns"
    assert set(np.unique(vals)) <= {0, 1}, f"seen labels not binary: {np.unique(vals)}"

    # test-only unseen labels: parsed, then non-test rows discarded in the same statement
    un = read_csv_guarded(cfg.paths.labels_csv, allow_unseen=True,
                          usecols=["dicom_id", "split"] + unseen_order)
    un = un.loc[un["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    uv = un[unseen_order].to_numpy()
    assert not np.isnan(uv.astype(float)).any() and set(np.unique(uv)) <= {0, 1}

    # ---------------------------------------------------------------- 14.1 subject overlap
    subj = {s: set(df.loc[df["split"] == s, "subject_id"]) for s in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                inter = subj[a] & subj[b]
                assert not inter, f"subject_id overlap {a}/{b}: {len(inter)} subjects"
    log.info("subject_id overlap train/val/test = 0  ✓")
    report["n_subjects"] = {s: len(subj[s]) for s in SPLITS}
    assert df["dicom_id"].is_unique, "duplicate dicom_id in labels.csv"

    # ---------------------------------------------------------------- 1.3 frontal definition
    r1, r2 = frontal_masks(df, cfg.data.frontal_viewpos_regex, cfg.data.frontal_codemeaning)
    df["frontal_rule"] = np.where(r1, 1, np.where(r2, 2, 0))       # 0 = lateral / other view
    views = cfg.data.get("views", "frontal")
    assert views in ("frontal", "all"), f"data.views must be 'frontal' or 'all', got {views!r}"
    fr = (df.loc[df["frontal_rule"] > 0] if views == "frontal" else df).copy()   # rows used from here on
    report["views"] = views
    log.info(f"data.views = {views}: using {len(fr):,} of {len(df):,} rows "
             f"({'PA/AP only' if views == 'frontal' else 'frontal + lateral + other views'})")
    report["frontal"] = {}
    for s in SPLITS:
        m = df["split"] == s
        n1, n2 = int((r1 & m).sum()), int((r2 & m).sum())
        report["frontal"][s] = {"rule1": n1, "rule2": n2, "total": n1 + n2, "all_views": int(m.sum())}
        exp = cfg.data.expected_frontal.get(s)
        dev = abs(n1 - exp) / exp if exp else 0.0
        flag = "OK" if dev <= cfg.data.expected_tolerance else "!! CHECK"
        log.info(f"[{s:5s}] all={int(m.sum()):7,d} frontal rule1={n1:7,d} rule2={n2:5,d} "
                 f"(expected rule1≈{exp:,}, dev={dev:.1%}) {flag}")
    vp_counts = fr["ViewPosition"].fillna("<NaN>").value_counts().to_dict()
    log.info(f"{'frontal' if views == 'frontal' else 'selected'} ViewPosition values: {vp_counts}")
    report["frontal_viewpositions"] = {str(k): int(v) for k, v in vp_counts.items()}

    # ---------------------------------------------------------------- image index
    if args.reuse_index and os.path.exists(cfg.paths.image_index_csv):
        idx = pd.read_csv(cfg.paths.image_index_csv)
        log.info(f"re-using {cfg.paths.image_index_csv} ({len(idx):,} rows)")
    else:
        log.info(f"building image index ({'frontal rows only' if views == 'frontal' else 'all views'}) ...")
        idx = build_image_index(fr[["dicom_id", "subject_id", "study_id"]], cfg.paths.image_roots,
                                cfg.data.exists_check_threads, log)
        idx.to_csv(cfg.paths.image_index_csv, index=False)
    # sanity on nested path convention vs fpath column
    samp = fr.dropna(subset=["fpath"]).head(200)
    bad = [r.fpath for r in samp.itertuples()
           if not str(r.fpath).replace("\\", "/").endswith(
               nested_relpath(r.subject_id, r.study_id, r.dicom_id).replace("\\", "/"))]
    if bad:
        log.warning(f"fpath column does not follow pXX/pID/sID/dicom.jpg for e.g. {bad[:2]} "
                    f"(only matters if nested lookup finds nothing)")
    fr = fr.merge(idx[["dicom_id", "path"]], on="dicom_id", how="left")
    report["images_found"] = {}
    for s in SPLITS:
        m = fr["split"] == s
        nf = int(fr.loc[m, "path"].notna().sum())
        mf = m & (fr["frontal_rule"] > 0)
        nff = int(fr.loc[mf, "path"].notna().sum())
        report["images_found"][s] = {"selected": int(m.sum()), "found": nf, "missing": int(m.sum()) - nf,
                                     "frontal": int(mf.sum()), "frontal_found": nff,
                                     "other_view": int((m & ~mf).sum()),
                                     "other_view_found": nf - nff}
        log.info(f"[{s:5s}] rows={int(m.sum()):7,d} images found={nf:7,d} missing={int(m.sum()) - nf:,}"
                 + (f"  (frontal {nff:,}/{int(mf.sum()):,}, other views {nf - nff:,}/{int((m & ~mf).sum()):,})"
                    if views == "all" else ""))
    fr = fr.loc[fr["path"].notna()].reset_index(drop=True)

    # ---------------------------------------------------------------- writes
    keep_meta = ["dicom_id", "subject_id", "study_id", "path", "frontal_rule"]
    tr = fr.loc[fr["split"] == "train", keep_meta + seen_order].reset_index(drop=True)
    va = fr.loc[fr["split"] == "val", keep_meta + seen_order].reset_index(drop=True)
    te_meta = fr.loc[fr["split"] == "test", keep_meta].reset_index(drop=True)
    te_seen = fr.loc[fr["split"] == "test", ["dicom_id", "subject_id", "study_id"] + seen_order]
    te_lab = te_seen.merge(un, on="dicom_id", how="left", validate="one_to_one")
    assert te_lab[unseen_order].notna().all().all()
    te_lab = te_lab[["dicom_id", "subject_id", "study_id"] + csv_class_order]
    assert (te_lab["dicom_id"].to_numpy() == te_meta["dicom_id"].to_numpy()).all()
    for d, name in [(tr, "train"), (va, "val"), (te_meta, "test")]:
        assert_no_unseen_columns(d, f"{name}_frontal.csv")

    # all-views test labels for optional study-level broadcast
    te_all = df.loc[df["split"] == "test", ["dicom_id", "subject_id", "study_id"] + seen_order]
    te_all = te_all.merge(un, on="dicom_id", how="left", validate="one_to_one")
    te_all = te_all[["dicom_id", "subject_id", "study_id"] + csv_class_order]

    tr.to_csv(os.path.join(out, "train_frontal.csv"), index=False)
    va.to_csv(os.path.join(out, "val_frontal.csv"), index=False)
    te_meta.to_csv(os.path.join(out, "test_frontal.csv"), index=False)
    te_lab.to_csv(os.path.join(out, "test_labels_frontal.csv"), index=False)
    te_all.to_csv(os.path.join(out, "test_labels_all_views.csv"), index=False)

    # ---------------------------------------------------------------- 1.4 empty rows
    empty = int((tr[seen_order].sum(axis=1) == 0).sum())
    report["train_frontal_rows_all_seen_zero"] = empty
    log.info(f"train frontal rows with all 40 seen labels = 0: {empty:,} (kept as negatives)")

    # ---------------------------------------------------------------- class stats / groups
    n_pos = {c: int(tr[c].sum()) for c in seen_order}          # positive weights: the rows actually trained on
    # rare/base is a property of the CLASS (CXR-CML definition, counted on train-frontal images), so it stays
    # the same whichever views are used for training/evaluation
    trf = tr.loc[tr["frontal_rule"] > 0]
    n_pos_f = {c: int(trf[c].sum()) for c in seen_order}
    thr = cfg.data.rare_threshold
    rare = [c for c in seen_order if n_pos_f[c] < thr]
    base = [c for c in seen_order if n_pos_f[c] >= thr]
    log.info(f"rare (<{thr} train-frontal positives): {len(rare)} -> {rare}")
    log.info(f"base: {len(base)}  (CXR-CML had 12 rare / 28 base)")
    zero = [c for c in seen_order if n_pos[c] == 0]
    assert not zero, f"seen classes with 0 train-frontal positives: {zero}"
    save_json({"n_train_frontal": len(tr), "n_pos": n_pos, "n_pos_train_frontal": n_pos_f,
               "n_train_frontal_only": len(trf), "views": views, "rare": rare, "base": base,
               "rare_threshold": thr, "class_order_csv": csv_class_order,
               "seen_order": seen_order, "unseen_order": unseen_order},
              os.path.join(out, "class_stats.json"))

    # ---------------------------------------------------------------- cross-check train_labeled.csv
    tl_header = read_header(cfg.paths.train_labeled_csv)
    tl_unseen = [c for c in tl_header if c in UNSEEN_CLASSES]
    if tl_unseen:
        log.warning(f"train_labeled.csv contains unseen columns {tl_unseen}; they are not parsed")
    tl = read_csv_guarded(cfg.paths.train_labeled_csv)
    full_train = df.loc[df["split"] == "train"]
    msgs = []
    if len(tl) != len(full_train):
        msgs.append(f"row count {len(tl):,} vs labels.csv train {len(full_train):,}")
    if set(tl["dicom_id"]) != set(full_train["dicom_id"]):
        msgs.append("dicom_id sets differ")
    common_cols = [c for c in seen_order if c in tl.columns]
    if len(common_cols) != 40:
        msgs.append(f"train_labeled.csv has {len(common_cols)} of 40 seen columns")
    mm = full_train[["dicom_id"] + common_cols].merge(tl[["dicom_id"] + common_cols], on="dicom_id",
                                                     suffixes=("_a", "_b"))
    diff = sum(int((mm[c + "_a"] != mm[c + "_b"]).sum()) for c in common_cols)
    if diff:
        msgs.append(f"{diff} label cells differ on seen columns")
    report["crosscheck_train_labeled"] = msgs or "identical"
    if msgs:
        text = "train_labeled.csv cross-check FAILED: " + "; ".join(msgs)
        if cfg.data.strict_crosscheck:
            raise AssertionError(text)
        log.warning(text)
    else:
        log.info("train_labeled.csv cross-check: identical on 40 seen columns  ✓")

    report["written"] = {"train": len(tr), "val": len(va), "test": len(te_meta)}
    save_json(report, os.path.join(out, "split_report.json"))
    log.info(f"written: train={len(tr):,} val={len(va):,} test={len(te_meta):,} -> {out}")


if __name__ == "__main__":
    main()
