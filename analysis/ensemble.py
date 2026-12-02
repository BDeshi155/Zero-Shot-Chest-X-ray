"""v5.4 test-time ensembling, inspired by the CXR-LT 2024 teams (no retraining, no new data).

Three ideas, all applied to LOGITS of an already trained model:
  * snapshot ensemble    : mean logit over the val-best epochs of the same run (ep*_ema.pt)
  * multi-scale TTA      : mean logit over input sizes (e.g. 384 = training size, 448 = HDF5 size)
  * study-level fusion   : one study = one report = one label set, so the images of a study
                           (frontal + lateral) share their evidence:  none | mean | max | frontal-weighted
Logits (not probabilities) are averaged because every checkpoint has its own tau, lambda and bias.

Selection uses ONLY val-seen labels (R3, same metric as training: mAP over the 40 seen classes).
Ties go to the simpler configuration: the simplest candidate within `min_delta` of the best wins.
The test split is touched only by `build`, which writes a label-free parquet for eval_test.py.

  python -m analysis.ensemble select --config C --opts ... --pred_dir D --epochs 6 5 7 --sel_epoch 6 \
         --sizes 384 448 --suffix _allviews --out OUT          # val only
  python -m analysis.ensemble build  --config C --opts ... --pred_dir D --choice OUT/ens_choice.json \
         --split test --out_parquet P                           # no labels
Member files are predict.py outputs named {split}_epNN_s{scale}_{branch}_r{size}{suffix}.parquet
(+ _components.npz with dg/df/tau/lam/bias, used to rebuild exact logits).
"""
import argparse
import datetime as _dt
import glob
import json
import os

import numpy as np
import pandas as pd

from common.config import load_config
from common.metrics import per_class_metrics, summarize
from common.protocol import read_csv_guarded, sha256_file

FUSIONS_BASE = [("none", None), ("mean", None), ("max", None)]
FW_WEIGHTS = (0.5, 0.6, 0.7, 0.8, 0.9)
FUSION_RANK = {"none": 0, "mean": 1, "max": 1, "fw": 2}       # fw has a tuned weight -> more complex


# ------------------------------------------------------------------------------------------- io
def member_file(pred_dir, split, epoch, size, suffix):
    pat = os.path.join(pred_dir, f"{split}_ep{int(epoch):02d}_s*_r{int(size)}{suffix}.parquet")
    hits = sorted(glob.glob(pat))
    if len(hits) > 1:
        raise AssertionError(f"more than one prediction file matches {pat}: {hits}")
    return hits[0] if hits else None


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_member(pq):
    """-> (dicom_ids [N] str, classes list, logits [N, C] float64, meta DataFrame)."""
    df = pd.read_parquet(pq)
    meta = df[["dicom_id", "subject_id", "study_id"]].copy()
    meta["dicom_id"] = meta["dicom_id"].astype(str)
    classes = [c for c in df.columns if c not in ("dicom_id", "subject_id", "study_id")]
    npz, js = pq[:-len(".parquet")] + "_components.npz", pq[:-len(".parquet")] + ".json"
    if os.path.exists(npz):
        z = np.load(npz, allow_pickle=True)          # dicom_id is an object array (own predict.py output)
        assert [str(c) for c in z["classes"]] == classes, f"{npz}: class order differs from parquet"
        assert (z["dicom_id"].astype(str) == meta["dicom_id"].to_numpy()).all(), f"{npz}: row order differs"
        br = json.load(open(js)).get("branch", "both") if os.path.exists(js) else "both"
        tau, lam, b = float(z["tau"]), float(z["lam"]), float(z["bias"])
        dg = z["dg"].astype(np.float64) if z["dg"].size else None
        dfu = z["df"].astype(np.float64) if z["df"].size else None
        if br == "global":
            L = tau * dg + b
        elif br == "fusion":
            L = lam * dfu + b
        else:
            L = b + (tau * dg if dg is not None else 0.0) + (lam * dfu if dfu is not None else 0.0)
        P = df[classes].to_numpy(np.float64)
        k = min(len(P), 2000)
        diff = float(np.abs(_sigmoid(L[:k]) - P[:k]).max()) if k else 0.0
        assert diff < 1e-4, f"{npz}: rebuilt logits do not reproduce the parquet probabilities ({diff:.2e})"
    else:                                              # fallback: invert the stored probabilities
        P = np.clip(df[classes].to_numpy(np.float64), 1e-12, 1 - 1e-12)
        L = np.log(P) - np.log1p(-P)
    return meta["dicom_id"].to_numpy(), classes, L, meta


def load_members(files):
    """Mean logit over members, aligned on dicom_id (all members must cover the same rows)."""
    ids0, cls0, acc, meta0 = None, None, None, None
    for f in files:
        ids, cls, L, meta = load_member(f)
        if ids0 is None:
            ids0, cls0, acc, meta0 = ids, cls, L.copy(), meta.reset_index(drop=True)
            continue
        assert cls == cls0, f"{f}: classes differ from the first member"
        if not (ids == ids0).all():
            pos = pd.Series(np.arange(len(ids)), index=ids)
            assert set(ids) == set(ids0), f"{f}: rows differ from the first member"
            L = L[pos.loc[ids0].to_numpy()]
        acc += L
    return ids0, cls0, acc / len(files), meta0


def frontal_flags(h5_dir, split, ids):
    idx = read_csv_guarded(os.path.join(h5_dir, f"{split}_index.csv"))
    idx["dicom_id"] = idx["dicom_id"].astype(str)
    if "frontal_rule" not in idx.columns:              # frontal-only data: every image is frontal
        return np.ones(len(ids), bool)
    m = dict(zip(idx["dicom_id"], idx["frontal_rule"].astype(int)))
    fr = np.array([m.get(i, -1) for i in ids])
    assert (fr >= 0).all(), f"{split}: {int((fr < 0).sum())} predicted images missing from {split}_index.csv"
    return fr > 0


# ------------------------------------------------------------------------------------------- fusion
def fuse(L, study, frontal, mode, w=None):
    """Study-level fusion of logits L [N, C]; every image of a study gets the study logit."""
    if mode == "none":
        return L
    codes, _ = pd.factorize(pd.Series(study).astype(str))
    n_s = codes.max() + 1
    if mode in ("mean", "max"):
        g = pd.DataFrame(L).groupby(codes)
        S = (g.mean() if mode == "mean" else g.max()).to_numpy()
        return S[codes]
    assert mode == "fw" and w is not None, mode
    cnt_f = np.bincount(codes[frontal], minlength=n_s).astype(float)
    cnt_o = np.bincount(codes[~frontal], minlength=n_s).astype(float)
    sum_f = np.zeros((n_s, L.shape[1]))
    sum_o = np.zeros((n_s, L.shape[1]))
    np.add.at(sum_f, codes[frontal], L[frontal])
    np.add.at(sum_o, codes[~frontal], L[~frontal])
    with np.errstate(invalid="ignore", divide="ignore"):
        mf, mo = sum_f / cnt_f[:, None], sum_o / cnt_o[:, None]
    both = (cnt_f > 0) & (cnt_o > 0)
    S = np.where(cnt_f[:, None] > 0, mf, mo)                         # only one kind of view -> its mean
    S[both] = w * mf[both] + (1 - w) * mo[both]
    return S[codes]


def fusion_list():
    return FUSIONS_BASE + [("fw", w) for w in FW_WEIGHTS]


def fusion_name(mode, w):
    return mode if w is None else f"fw{w:.1f}"


# ------------------------------------------------------------------------------------------- members
def member_sets(top_epochs, sel_epoch, sizes):
    """Candidate member sets in order of simplicity (passes, then native size first)."""
    s0 = int(sizes[0])
    sets = [("single@{}".format(s0), [(sel_epoch, s0)])]
    for s in sizes[1:]:
        sets.append((f"single@{int(s)}", [(sel_epoch, int(s))]))
    if len(sizes) > 1:
        sets.append(("single@ms", [(sel_epoch, int(s)) for s in sizes]))
    if len(top_epochs) > 1:
        sets.append((f"snap{len(top_epochs)}@{s0}", [(e, s0) for e in top_epochs]))
        if len(sizes) > 1:
            sets.append((f"snap{len(top_epochs)}@ms", [(e, int(s)) for e in top_epochs for s in sizes]))
    return sets


def _groups(cfg, classes):
    st = json.load(open(os.path.join(cfg.paths.splits_dir, "class_stats.json")))
    seen = [c for c in st["seen_order"] if c in classes]
    return {"seen": seen, "base": [c for c in st["base"] if c in classes],
            "rare": [c for c in st["rare"] if c in classes]}


# ------------------------------------------------------------------------------------------- select
def cmd_select(a):
    cfg = load_config(a.config, a.opts)
    sizes = [int(s) for s in a.sizes]
    top = [int(e) for e in a.epochs]
    sel = int(a.sel_epoch)
    assert sel in top, f"selected epoch {sel} must be one of the snapshot epochs {top}"
    sets = member_sets(top, sel, sizes)
    files = {}
    for name, mem in sets:
        files[name] = [member_file(a.pred_dir, "val", e, s, a.suffix) for e, s in mem]
    missing = {n: [f"ep{e:02d}@{s}" for (e, s), f in zip(dict(sets)[n], fs) if f is None] for n, fs in files.items()}
    sets = [(n, m) for n, m in sets if not missing[n]]
    for n, miss in missing.items():
        if miss:
            print(f"  [skip] {n}: val predictions missing for {miss}")
    assert sets, "no complete member set on val -> run ens_pred first"

    # val labels: seen columns only (unseen never parsed, R3)
    lab = read_csv_guarded(os.path.join(cfg.paths.h5_dir, "val_index.csv"))
    lab = lab[lab["ok"] == 1].copy()
    lab["dicom_id"] = lab["dicom_id"].astype(str)
    cache = {}
    rows, ref = [], None
    for name, mem in sets:
        key = tuple(files[name])
        if key not in cache:
            cache[key] = load_members(files[name])
        ids, classes, L, meta = cache[key]
        groups = _groups(cfg, classes)
        assert len(groups["seen"]) == len(classes), f"val predictions should hold exactly the seen classes: {classes}"
        y = lab.set_index("dicom_id").loc[ids, classes].to_numpy().astype(int)
        fr = frontal_flags(cfg.paths.h5_dir, "val", ids)
        study = meta["study_id"].to_numpy()
        for mode, w in fusion_list():
            if mode == "fw" and (fr.all() or (~fr).all()):
                continue                                   # frontal-only data: fw == mean
            S = fuse(L, study, fr, mode, w)
            per = per_class_metrics(y, S, classes)
            sm = summarize(per, groups)
            r = {"members": name, "n_passes": len(mem), "fusion": fusion_name(mode, w),
                 "fusion_rank": FUSION_RANK[mode], "w": w,
                 "mAP_seen": sm["mAP_seen"], "mAUROC_seen": sm["mAUROC_seen"],
                 "mAP_rare": sm.get("mAP_rare"), "mAUROC_rare": sm.get("mAUROC_rare"),
                 "member_files": [os.path.basename(f) for f in files[name]]}
            rows.append(r)
            if ref is None:
                ref = r
            print(f"  {name:13s} {r['fusion']:6s}  val mAP_seen {r['mAP_seen']:.4f}  mAUROC_seen {r['mAUROC_seen']:.4f}",
                  flush=True)

    # simplest candidate within min_delta of the best (rows are already in simplicity order per set)
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["n_passes"], [n for n, _ in sets].index(rows[i]["members"]),
                                                     rows[i]["fusion_rank"], -(rows[i]["w"] or 0)))
    best = max(r["mAP_seen"] for r in rows)
    chosen = next(rows[i] for i in order if rows[i]["mAP_seen"] >= best - a.min_delta)
    hist = None
    if a.history_map is not None:
        hist = {"history_val_mAP_seen": a.history_map, "recomputed": ref["mAP_seen"],
                "abs_diff": abs(ref["mAP_seen"] - a.history_map)}
    out = {"time": _dt.datetime.now(_dt.timezone.utc).isoformat(), "metric": "val mAP_seen (R3)",
           "min_delta": a.min_delta, "sizes": sizes, "snapshot_epochs": top, "selected_epoch": sel,
           "reference": {k: ref[k] for k in ("members", "fusion", "mAP_seen", "mAUROC_seen")},
           "best_mAP_seen": best, "history_check": hist,
           "chosen": {"members": chosen["members"], "fusion": chosen["fusion"],
                      "member_list": [[e, s] for e, s in dict(sets)[chosen["members"]]],
                      "mode": "fw" if chosen["fusion"].startswith("fw") else chosen["fusion"], "w": chosen["w"],
                      "val_mAP_seen": chosen["mAP_seen"], "val_mAUROC_seen": chosen["mAUROC_seen"],
                      "gain_vs_reference": chosen["mAP_seen"] - ref["mAP_seen"],
                      "val_member_sha256": [sha256_file(f) for f in files[chosen["members"]]]},
           "table": rows}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "ens_choice.json"), "w"), indent=1)
    md = ["| members | fusion | val mAP_seen | Δ vs single | val mAUROC_seen | mAP_rare |", "|---|---|---|---|---|---|"]
    for i in order:
        r = rows[i]
        mark = " **← chosen**" if r is chosen else ""
        md.append(f"| {r['members']} | {r['fusion']} | {r['mAP_seen']:.4f} | {r['mAP_seen'] - ref['mAP_seen']:+.4f} | "
                  f"{r['mAUROC_seen']:.4f} | {r['mAP_rare']:.4f} |{mark}")
    txt = (f"# Test-time ensemble: selection on val-seen (R3)\n\nreference = {ref['members']} / none "
           f"(the model as already tested)\n\n" + "\n".join(md) + "\n\n"
           f"rule: simplest configuration within {a.min_delta} of the best val mAP_seen\n")
    if hist:
        txt += (f"\nsanity: training history val mAP_seen {hist['history_val_mAP_seen']:.4f} vs recomputed "
                f"{hist['recomputed']:.4f} (|diff| {hist['abs_diff']:.4f})\n")
    open(os.path.join(a.out, "ens_choice.md"), "w").write(txt)
    print("\n" + txt)


# ------------------------------------------------------------------------------------------- build
def cmd_build(a):
    cfg = load_config(a.config, a.opts)
    ch = json.load(open(a.choice))["chosen"]
    files = [member_file(a.pred_dir, a.split, e, s, a.suffix) for e, s in ch["member_list"]]
    miss = [f"ep{e:02d}@{s}" for (e, s), f in zip(ch["member_list"], files) if f is None]
    assert not miss, f"{a.split} predictions missing for {miss} -> run ens_pred"
    ids, classes, L, meta = load_members(files)
    idx = read_csv_guarded(os.path.join(cfg.paths.h5_dir, f"{a.split}_index.csv"))
    exp = set(idx.loc[idx["ok"] == 1, "dicom_id"].astype(str))
    assert exp == set(ids), f"members do not cover the {a.split} index (missing {len(exp - set(ids))}, " \
                            f"extra {len(set(ids) - exp)})"
    fr = frontal_flags(cfg.paths.h5_dir, a.split, ids)
    S = fuse(L, meta["study_id"].to_numpy(), fr, ch["mode"], ch["w"])
    out = pd.concat([meta.reset_index(drop=True),
                     pd.DataFrame(_sigmoid(S).astype(np.float64), columns=classes)], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_parquet)), exist_ok=True)
    out.to_parquet(a.out_parquet, index=False)
    json.dump({"choice": ch, "members": files, "member_sha256": [sha256_file(f) for f in files],
               "n": len(out), "split": a.split}, open(a.out_parquet[:-len(".parquet")] + ".json", "w"), indent=1)
    print(f"wrote {a.out_parquet} ({len(out):,} rows x {len(classes)} classes) | "
          f"{ch['members']} + {ch['fusion']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("select", "build"):
        p = sub.add_parser(n)
        p.add_argument("--config", required=True)
        p.add_argument("--opts", nargs="*", default=[])
        p.add_argument("--pred_dir", required=True)
        p.add_argument("--suffix", default="")
        if n == "select":
            p.add_argument("--epochs", nargs="+", required=True)
            p.add_argument("--sel_epoch", required=True)
            p.add_argument("--sizes", nargs="+", required=True)
            p.add_argument("--min_delta", type=float, default=0.0005)
            p.add_argument("--history_map", type=float, default=None)
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--choice", required=True)
            p.add_argument("--split", default="test", choices=["val", "test"])
            p.add_argument("--out_parquet", required=True)
    a = ap.parse_args()
    {"select": cmd_select, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
