"""v6: how an UNSEEN class is scored from its prompts, chosen on proxy-unseen classes (never on the real five).

Per image x, class c and branch b (g = global cosine, f = fusion score), predict.py --save_pn stores the
template means  P_c = mean_k s(x, pos_ck)  and  N_c = mean_k s(x, neg_ck).  Candidate unseen scores:

  diff   P_c - N_c                                  (V0, what the model is trained with)
  pos    P_c                                        (no negation at all)
  cdiff  (P_c - N_c) - mean_{d in R} (P_d - N_d)    (class-contrastive: removes the part every disease shares)
  cpos   P_c - mean_{d in R} P_d
  logit  = bias + tau * A_g + lambda * A_f          (same scalars as the trained model)

R = training classes minus NON_DISEASE (Normal, Support Devices). Seen classes always keep `diff`.
`cdiff` / `cpos` subtract a per-image term that is the same for every class: a generic "this image looks
abnormal" component. If an unseen prompt mostly measures that component (the suspected failure for Hilum /
Scoliosis), the contrastive score removes it; if not, it costs little. Whether it helps is decided ONLY on
proxy folds (hidden classes are seen classes -> their val labels are legal, R3), with a pre-set rule.

  python -m analysis.scoring select --config C --opts ... --fold P1=<val_pn.npz> --fold P2=<val_pn.npz> \
         [--ens_choice ens_choice.json] --min_gain 0.005 --out DIR          # val labels of seen classes only
  python -m analysis.scoring build  --config C --opts ... --pred_dir D --suffix S --ens_choice E \
         --scoring DIR/scoring_choice.json --split test --out_parquet P      # no labels
  python -m analysis.scoring abn    --pred V0.parquet --out_parquet P       # baseline: unseen = 1 - P(Normal)
  python -m analysis.scoring scd_merge --pred FINAL.parquet --scd scd.parquet --out_dir D  # v6.1 Scoliosis rows
"""
import argparse
import datetime as _dt
import json
import os

import numpy as np
import pandas as pd

from common.config import load_config
from common.constants import NON_DISEASE, PROXY_FOLDS, SEEN_CLASSES, UNSEEN_CLASSES
from common.metrics import per_class_metrics
from common.protocol import read_csv_guarded, sha256_file

VARIANTS = ("diff", "pos", "cdiff", "cpos")          # simplicity order: ties go to the earlier one


def _md(df):
    try:
        return df.to_markdown()
    except ImportError:                                 # tabulate missing
        return "```\n" + df.to_string() + "\n```"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_pn(path):
    z = np.load(path, allow_pickle=True)
    d = {k: (z[k].astype(np.float64) if z[k].size else None) for k in ("gp", "gn", "fp", "fn")}
    d.update({"tau": float(z["tau"]), "lam": float(z["lam"]), "bias": float(z["bias"]),
              "classes": [str(c) for c in z["classes"]], "ids": z["dicom_id"].astype(str),
              "branch": str(z["branch"]) if "branch" in z.files else "both",
              "scoring": str(z["scoring"]) if "scoring" in z.files else "diff"})
    assert d["scoring"] == "diff", f"{path}: model scoring={d['scoring']} (variants assume a diff-trained model)"
    return d


def variant_logits(pn, variant, cols, ref):
    """Logits [N, len(cols)] for class indices `cols` under `variant`; `ref` = reference class indices."""
    assert variant in VARIANTS, variant
    if variant in ("cdiff", "cpos"):
        assert ref and not set(cols) & set(ref), "reference set must be non-empty and exclude the target classes"
    out = np.full((len(pn["ids"]), len(cols)), pn["bias"])
    use = {"g": pn["branch"] in ("both", "global"), "f": pn["branch"] in ("both", "fusion")}
    for b, scale in (("g", pn["tau"]), ("f", pn["lam"])):
        P, N = pn[b + "p"], pn[b + "n"]
        if P is None or not use[b]:
            continue
        if variant in ("diff", "cdiff"):
            A = P - N
        else:
            A = P
        T = A[:, cols]
        if variant in ("cdiff", "cpos"):
            T = T - A[:, ref].mean(1, keepdims=True)
        out = out + scale * T
    return out


def check_reproduces(pn, parquet, n=2000):
    """diff logits from the pn file must reproduce predict.py's probabilities (same model, same rows)."""
    if not os.path.exists(parquet):
        return None
    df = pd.read_parquet(parquet)
    assert (df["dicom_id"].astype(str).to_numpy() == pn["ids"]).all(), f"{parquet}: row order differs from pn"
    cl = pn["classes"]
    L = variant_logits(pn, "diff", list(range(len(cl))), [])
    k = min(n, len(df))
    diff = float(np.abs(_sigmoid(L[:k]) - df[cl].to_numpy(np.float64)[:k]).max())
    assert diff < 1e-4, f"{parquet}: pn components do not reproduce the predictions ({diff:.2e})"
    return diff


def _fuse(cfg, split, ids, study, L, ens_choice):
    if not ens_choice:
        return L
    from analysis.ensemble import frontal_flags, fuse
    ch = json.load(open(ens_choice))["chosen"]
    if ch["mode"] == "none":
        return L
    return fuse(L, study, frontal_flags(cfg.paths.h5_dir, split, ids), ch["mode"], ch["w"])


# ------------------------------------------------------------------------------------------- select
def cmd_select(a):
    cfg = load_config(a.config, a.opts)
    lab = read_csv_guarded(os.path.join(cfg.paths.h5_dir, "val_index.csv"))      # seen columns only (R0/R3)
    lab = lab[lab["ok"] == 1].copy()
    lab["dicom_id"] = lab["dicom_id"].astype(str)
    lab = lab.set_index("dicom_id")
    rows, per_rows = [], []
    for spec in a.fold:
        fold, path = spec.split("=", 1)
        assert fold in PROXY_FOLDS, f"unknown proxy fold {fold}"
        pn = load_pn(path)
        cl = pn["classes"]
        assert set(cl) == set(SEEN_CLASSES), f"{path}: expected val predictions of the 40 seen classes"
        check_reproduces(pn, path[:-len("_pn.npz")] + ".parquet")
        hidden = list(PROXY_FOLDS[fold])
        train = [c for c in cl if c not in hidden]
        ref = [cl.index(c) for c in train if c not in NON_DISEASE]
        cols = [cl.index(c) for c in hidden]
        y = lab.loc[pn["ids"], hidden].to_numpy().astype(int)
        study = lab.loc[pn["ids"], "study_id"].to_numpy()
        normal = variant_logits(pn, "diff", [cl.index("Normal")], [])[:, 0]
        for v in VARIANTS:
            L = _fuse(cfg, "val", pn["ids"], study, variant_logits(pn, v, cols, ref), a.ens_choice)
            per = per_class_metrics(y, L, hidden)
            for j, c in enumerate(hidden):
                rho = float(pd.Series(L[:, j]).corr(pd.Series(normal), method="spearman"))
                per_rows.append({"fold": fold, "class": c, "variant": v, "n_pos": per[c]["n_pos"],
                                 "auroc": per[c]["auroc"], "ap": per[c]["ap"], "rho_normal": rho})
        print(f"  {fold}: {len(pn['ids']):,} val images, hidden {hidden}, reference {len(ref)} classes", flush=True)
    per = pd.DataFrame(per_rows)
    summ = per.groupby("variant").agg(mAUROC=("auroc", "mean"), mAP=("ap", "mean"),
                                      mean_abs_rho_normal=("rho_normal", lambda s: s.abs().mean())).reindex(VARIANTS)
    base = summ.loc["diff", "mAUROC"]
    best_v = max(VARIANTS, key=lambda v: (summ.loc[v, "mAUROC"], -VARIANTS.index(v)))
    chosen = best_v if summ.loc[best_v, "mAUROC"] - base >= a.min_gain else "diff"
    n_better = int((per.pivot_table(index=["fold", "class"], columns="variant", values="auroc")
                    .pipe(lambda t: (t[chosen] > t["diff"]).sum()))) if chosen != "diff" else None
    out = {"time": _dt.datetime.now(_dt.timezone.utc).isoformat(), "chosen": chosen,
           "rule": f"highest mean proxy-unseen AUROC over all folds; must beat diff by >= {a.min_gain}, else diff",
           "folds": a.fold, "fold_sha256": {s.split('=', 1)[0]: sha256_file(s.split('=', 1)[1]) for s in a.fold},
           "fusion_from": a.ens_choice, "summary": summ.reset_index().to_dict("records"),
           "classes_improved_vs_diff": n_better, "per_class": per.to_dict("records"),
           "note": "selected on proxy-hidden classes (seen classes, val split) only; no real unseen label read"}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "scoring_choice.json"), "w"), indent=1, default=float)
    t = per.pivot_table(index=["fold", "class", "n_pos"], columns="variant", values="auroc")[list(VARIANTS)]
    md = (f"# Unseen-class scoring: selection on proxy folds\n\n{_md(summ.round(4))}\n\n"
          f"per hidden class (AUROC):\n\n{_md(t.round(3))}\n\n"
          f"**chosen: {chosen}**  (rule: {out['rule']})\n")
    open(os.path.join(a.out, "scoring_choice.md"), "w").write(md)
    print("\n" + md)


# ------------------------------------------------------------------------------------------- build
def cmd_build(a):
    from analysis.ensemble import frontal_flags, fuse, member_file
    cfg = load_config(a.config, a.opts)
    ch = json.load(open(a.ens_choice))["chosen"]
    sc = json.load(open(a.scoring))
    variant = sc["chosen"]
    files = [member_file(a.pred_dir, a.split, e, s, a.suffix) for e, s in ch["member_list"]]
    miss = [f"ep{e:02d}@{s}" for (e, s), f in zip(ch["member_list"], files) if f is None]
    assert not miss, f"{a.split} predictions missing for {miss}"
    acc, ids0, cl0 = None, None, None
    for f in files:
        pnp = f[:-len(".parquet")] + "_pn.npz"
        assert os.path.exists(pnp), f"{pnp} missing: predict.py must run with --save_pn"
        pn = load_pn(pnp)
        check_reproduces(pn, f)
        cl = pn["classes"]
        assert set(cl) == set(SEEN_CLASSES) | set(UNSEEN_CLASSES), f"{f}: need all 45 classes"
        seen = [cl.index(c) for c in cl if c not in UNSEEN_CLASSES]
        uns = [cl.index(c) for c in cl if c in UNSEEN_CLASSES]
        ref = [cl.index(c) for c in cl if c not in UNSEEN_CLASSES and c not in NON_DISEASE]
        L = np.zeros((len(pn["ids"]), len(cl)))
        L[:, seen] = variant_logits(pn, "diff", seen, [])
        L[:, uns] = variant_logits(pn, variant, uns, ref)
        if acc is None:
            acc, ids0, cl0 = L, pn["ids"], cl
        else:
            assert cl == cl0 and (pn["ids"] == ids0).all(), f"{f}: classes/rows differ between members"
            acc = acc + L
    L = acc / len(files)
    meta = pd.read_parquet(files[0], columns=["dicom_id", "subject_id", "study_id"])
    meta["dicom_id"] = meta["dicom_id"].astype(str)
    assert (meta["dicom_id"].to_numpy() == ids0).all()
    idx = read_csv_guarded(os.path.join(cfg.paths.h5_dir, f"{a.split}_index.csv"))
    exp = set(idx.loc[idx["ok"] == 1, "dicom_id"].astype(str))
    assert exp == set(ids0), f"members do not cover the {a.split} index"
    S = fuse(L, meta["study_id"].to_numpy(), frontal_flags(cfg.paths.h5_dir, a.split, ids0), ch["mode"], ch["w"])
    out = pd.concat([meta.reset_index(drop=True), pd.DataFrame(_sigmoid(S), columns=cl0)], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_parquet)), exist_ok=True)
    out.to_parquet(a.out_parquet, index=False)
    json.dump({"ens_choice": ch, "unseen_scoring": variant, "scoring_choice_sha256": sha256_file(a.scoring),
               "members": files, "member_pn_sha256": [sha256_file(f[:-len(".parquet")] + "_pn.npz") for f in files],
               "n": len(out), "split": a.split}, open(a.out_parquet[:-len(".parquet")] + ".json", "w"), indent=1)
    print(f"wrote {a.out_parquet} ({len(out):,} rows) | members {ch['members']} + fusion {ch['fusion']} | "
          f"unseen scoring {variant}")


# ------------------------------------------------------------------------------------------- abnormality baseline
def cmd_abn(a):
    df = pd.read_parquet(a.pred)
    for c in UNSEEN_CLASSES:
        df[c] = 1.0 - df["Normal"].to_numpy(np.float64)
    df.to_parquet(a.out_parquet, index=False)
    json.dump({"baseline": "unseen = 1 - P(Normal); seen columns unchanged", "source": a.pred,
               "source_sha256": sha256_file(a.pred)}, open(a.out_parquet[:-len(".parquet")] + ".json", "w"), indent=1)
    print(f"wrote {a.out_parquet}: unseen columns = 1 - P(Normal)")


# ------------------------------------------------------------------------------------------- v6.1 spine measurement
SCD_WEIGHT = 0.5          # fixed before any test: equal-weight rank average of model score and SCD


def _rank01(v):
    return pd.Series(v).rank(method="average").to_numpy() / len(v)


def cmd_scd_merge(a):
    """Two label-free parquets from the FINAL prediction (all other columns unchanged):
    scdonly   : Scoliosis = rank(study SCD)                              -> "is the evidence in the image?"
    final_scd : Scoliosis = (1-w) rank(model) + w rank(study SCD), w = SCD_WEIGHT  -> knowledge-guided row"""
    df = pd.read_parquet(a.pred)
    sc = pd.read_parquet(a.scd)
    st = sc.groupby("study_id")["scd"].mean()                          # frontal images of the study (NaN skipped)
    v = df["study_id"].map(st).to_numpy(np.float64)
    n_missing = int(np.isnan(v).sum())
    v = np.where(np.isnan(v), np.nanmedian(st.to_numpy()), v)          # no frontal / no spine found -> neutral
    r_scd = _rank01(v)
    a1 = df.copy()
    a1["Scoliosis"] = r_scd
    a2 = df.copy()
    a2["Scoliosis"] = (1 - SCD_WEIGHT) * _rank01(df["Scoliosis"].to_numpy()) + SCD_WEIGHT * r_scd
    os.makedirs(a.out_dir, exist_ok=True)
    sfx = a.suffix
    for name, d in (("scdonly", a1), ("final_scd", a2)):
        p = os.path.join(a.out_dir, f"test_{name.upper()}{sfx}.parquet")
        d.to_parquet(p, index=False)
        json.dump({"source": a.pred, "source_sha256": sha256_file(a.pred), "scd": a.scd, "scd_sha256": sha256_file(a.scd),
                   "weight": SCD_WEIGHT if name == "final_scd" else 1.0, "images_without_study_scd": n_missing},
                  open(p[:-len(".parquet")] + ".json", "w"), indent=1)
        print(f"wrote {p}")
    print(f"images whose study has no valid SCD (neutral value): {n_missing:,} / {len(df):,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--config", required=True)
    p.add_argument("--opts", nargs="*", default=[])
    p.add_argument("--fold", action="append", required=True, help="P1=<val ..._pn.npz> (repeatable)")
    p.add_argument("--ens_choice", default=None)
    p.add_argument("--min_gain", type=float, default=0.005)
    p.add_argument("--out", required=True)
    p = sub.add_parser("build")
    p.add_argument("--config", required=True)
    p.add_argument("--opts", nargs="*", default=[])
    p.add_argument("--pred_dir", required=True)
    p.add_argument("--suffix", default="")
    p.add_argument("--ens_choice", required=True)
    p.add_argument("--scoring", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--out_parquet", required=True)
    p = sub.add_parser("abn")
    p.add_argument("--pred", required=True)
    p.add_argument("--out_parquet", required=True)
    p = sub.add_parser("scd_merge")
    p.add_argument("--pred", required=True)
    p.add_argument("--scd", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--suffix", default="")
    a = ap.parse_args()
    {"select": cmd_select, "build": cmd_build, "abn": cmd_abn, "scd_merge": cmd_scd_merge}[a.cmd](a)


if __name__ == "__main__":
    main()
