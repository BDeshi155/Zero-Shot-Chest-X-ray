"""The ONLY place where test labels (incl. the 5 unseen classes) are read.  One lock per run (R5).

  python eval_test.py --config configs/base.yaml --pred <predictions.parquet> --run_name ours_seed0
  python eval_test.py ... --force            # re-evaluation (logged)
  python eval_test.py ... --broadcast        # optional study-level broadcast to all test rows

Same script and same test index for every model (R6): predictions must cover exactly the
test rows of test_index.csv with ok == 1 (frontal-only or all views, per data.views).
"""
import os

import numpy as np
import pandas as pd

from common.config import base_argparser, load_config
from common.constants import SEEN_CLASSES, UNSEEN_CLASSES
from common.metrics import bootstrap, point_summary
from common.protocol import TestLock, read_csv_guarded
from common.utils import get_logger, load_json, save_json


def groups_for(stats):
    seen = list(stats["seen_order"])
    unseen = list(stats["unseen_order"])
    return {"seen": seen, "unseen": unseen, "all": list(stats["class_order_csv"]),
            "base": list(stats["base"]), "rare": list(stats["rare"])}


def load_predictions(path, classes):
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    assert df["dicom_id"].is_unique, "duplicate dicom_id in predictions"
    for c in classes:
        if c not in df.columns:
            df[c] = np.nan                          # e.g. supervised baseline has no unseen scores
    return df


def main():
    ap = base_argparser("test evaluation (reads test labels, R5 lock)")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--broadcast", action="store_true")
    ap.add_argument("--n_boot", type=int, default=None)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.pred)), f"eval_{args.run_name}")
    os.makedirs(out_dir, exist_ok=True)
    log = get_logger(log_file=os.path.join(out_dir, "eval_test.log"))
    lock_dir = cfg.paths.get("test_lock_dir") or os.path.join(cfg.experiment.output_root, "_test_locks")
    lock = TestLock(lock_dir, args.run_name)
    lock.check(force=args.force)                    # BEFORE touching labels

    stats = load_json(os.path.join(cfg.paths.splits_dir, "class_stats.json"))
    classes = list(stats["class_order_csv"])
    assert set(classes) == set(SEEN_CLASSES) | set(UNSEEN_CLASSES)
    groups = groups_for(stats)

    # --------------------------------------------------------------- R6: same test index for everyone
    tindex = pd.read_csv(os.path.join(cfg.paths.h5_dir, "test_index.csv"))
    tindex = tindex[tindex["ok"] == 1]
    pred = load_predictions(args.pred, classes)
    exp_ids, got_ids = set(tindex["dicom_id"].astype(str)), set(pred["dicom_id"].astype(str))
    if exp_ids != got_ids:
        raise AssertionError(f"predictions do not cover the common test index: missing "
                             f"{len(exp_ids - got_ids)}, extra {len(got_ids - exp_ids)} (R6)")

    # --------------------------------------------------------------- labels (only here)
    lab = read_csv_guarded(os.path.join(cfg.paths.splits_dir, "test_labels_frontal.csv"), allow_unseen=True)
    lab["dicom_id"] = lab["dicom_id"].astype(str)
    pred["dicom_id"] = pred["dicom_id"].astype(str)
    m = lab.merge(pred[["dicom_id"] + classes], on="dicom_id", how="inner", suffixes=("_y", "_p"),
                  validate="one_to_one")
    assert len(m) == len(exp_ids)
    Y = m[[c + "_y" for c in classes]].to_numpy().astype(int)
    S = m[[c + "_p" for c in classes]].to_numpy().astype(np.float64)
    subj = m["subject_id"].to_numpy()
    log.info(f"test images: {len(m):,} | patients: {len(np.unique(subj)):,}")
    for c in groups["unseen"]:
        j = classes.index(c)
        log.info(f"  unseen {c:15s}: test positives = {int(Y[:, j].sum()):,} ({Y[:, j].mean():.2%})")

    h_pairs = (("seen", "unseen"),)
    per, summ = point_summary(Y, S, classes, groups, h_pairs)
    nb = args.n_boot or cfg.bootstrap.n
    log.info(f"patient-level bootstrap x{nb} ...")
    per_ci, agg_ci = bootstrap(Y, S, classes, subj, groups, n_boot=nb, seed=cfg.bootstrap.seed,
                               ci=cfg.bootstrap.ci, h_pairs=h_pairs)

    rows = []
    for c in classes:
        g = "unseen" if c in groups["unseen"] else ("rare" if c in groups["rare"] else "base")
        rows.append({"class": c, "group": g, "n_pos": per[c]["n_pos"], "prevalence": per[c].get("prevalence"),
                     "ap": per[c]["ap"], "ap_ci_lo": per_ci[c]["ap_ci"][0], "ap_ci_hi": per_ci[c]["ap_ci"][1],
                     "auroc": per[c]["auroc"], "auroc_ci_lo": per_ci[c]["auroc_ci"][0],
                     "auroc_ci_hi": per_ci[c]["auroc_ci"][1], "n_valid_boot": per_ci[c]["n_valid_boot"],
                     "ci_width_ap": per_ci[c]["ap_ci"][1] - per_ci[c]["ap_ci"][0]})
    pc = pd.DataFrame(rows)
    pc.to_csv(os.path.join(out_dir, "metrics_per_class.csv"), index=False)
    summary = {"run_name": args.run_name, "pred_file": os.path.abspath(args.pred), "n_images": len(m),
               "n_patients": int(len(np.unique(subj))), "point": summ,
               "ci": {k: v["ci"] for k, v in agg_ci.items()},
               "ci_n_valid_replicates": {k: v["n_valid_boot"] for k, v in agg_ci.items()}, "bootstrap": {"n": nb, "level": "patient (subject_id)",
                                                                           "ci": cfg.bootstrap.ci},
               "cxr_cml_table": {"total_auc": summ.get("mAUROC_seen"), "base_auc": summ.get("mAUROC_base"),
                                 "rare_auc": summ.get("mAUROC_rare"),
                                 "note": "AUROC over the 40 seen classes; base/rare = CXR-CML definition"},
               "wide_ci_classes": pc.loc[pc["ci_width_ap"] > 0.2, "class"].tolist()}

    # all-views test index: the same predictions summarised per view (diagnostic; labels read only here)
    if "frontal_rule" in tindex.columns and (tindex["frontal_rule"] == 0).any():
        fr_map = dict(zip(tindex["dicom_id"].astype(str), tindex["frontal_rule"].astype(int)))
        v = m["dicom_id"].map(fr_map).to_numpy()
        summary["by_view"] = {}
        for nm, mk in (("frontal", v > 0), ("lateral_other", v == 0)):
            if mk.sum() == 0:
                continue
            _, sm = point_summary(Y[mk], S[mk], classes, groups, h_pairs)
            summary["by_view"][nm] = {"n_images": int(mk.sum()), "n_patients": int(len(np.unique(subj[mk]))),
                                      "point": sm}
            log.info(f"[by view] {nm:13s} n={int(mk.sum()):7,d}  mAP_seen {sm.get('mAP_seen', float('nan')):.4f}  "
                     f"mAP_unseen {sm.get('mAP_unseen', float('nan')):.4f}  "
                     f"mAUROC_seen {sm.get('mAUROC_seen', float('nan')):.4f}  "
                     f"mAUROC_unseen {sm.get('mAUROC_unseen', float('nan')):.4f}")

    if args.broadcast:
        summary["study_broadcast"] = broadcast_eval(cfg, pred, classes, groups, log)

    save_json(summary, os.path.join(out_dir, "metrics_summary.json"))
    lock.write(args.pred, {"run_name": args.run_name, "out_dir": out_dir})

    def f(k):
        v = summ.get(k, float("nan"))
        ci = summary["ci"].get(k, [np.nan, np.nan])
        return f"{v:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"
    log.info("=" * 90)
    for k in ["mAP_seen", "mAP_unseen", "H_mAP_seen_unseen", "mAP_all", "mAUROC_seen", "mAUROC_unseen",
              "H_mAUROC_seen_unseen", "mAUROC_base", "mAUROC_rare"]:
        log.info(f"{k:22s} {f(k)}")
    log.info(f"classes with AP-CI width > 0.2 (inconclusive): {summary['wide_ci_classes']}")
    log.info(f"-> {out_dir}")


def broadcast_eval(cfg, pred, classes, groups, log):
    """Copy each study's (mean) frontal prediction to all rows of that study in the full test split."""
    from common.metrics import point_summary as ps
    allv = read_csv_guarded(os.path.join(cfg.paths.splits_dir, "test_labels_all_views.csv"), allow_unseen=True)
    labels_const = allv.groupby("study_id")[classes].nunique().max(axis=1)
    frac_incons = float((labels_const > 1).mean())
    tindex = pd.read_csv(os.path.join(cfg.paths.h5_dir, "test_index.csv"))
    p = pred.merge(tindex[["dicom_id", "study_id"]].astype({"dicom_id": str}), on="dicom_id", suffixes=("", "_i"))
    sp = p.groupby("study_id")[classes].mean()
    mm = allv.merge(sp, left_on="study_id", right_index=True, how="inner", suffixes=("_y", "_p"))
    n_drop = len(allv) - len(mm)
    Y = mm[[c + "_y" for c in classes]].to_numpy().astype(int)
    S = mm[[c + "_p" for c in classes]].to_numpy().astype(float)
    _, sm = ps(Y, S, classes, groups, (("seen", "unseen"),))
    log.info(f"[broadcast] rows {len(mm):,}/{len(allv):,} (dropped {n_drop:,} rows of studies without a frontal "
             f"prediction); studies with inconsistent labels across images: {frac_incons:.2%}; "
             f"mAP_all {sm['mAP_all']:.4f}")
    return {"n_rows": len(mm), "n_rows_total": len(allv), "dropped_rows_no_frontal": int(n_drop),
            "frac_studies_label_inconsistent": frac_incons, "point": sm}


if __name__ == "__main__":
    main()
