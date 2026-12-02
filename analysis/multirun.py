"""v6.2: ensemble of DIFFERENT training runs (different seed / resolution / caption source), chosen on val-seen.

Snapshot ensembles of one run gave no val gain (epochs 12-15 make nearly the same errors). Independently
trained runs make more different errors, which is where averaging helps. Members are given as label=parquet
(the first label is the main model). Candidate configurations are fixed in advance:

  sets     : main alone, main + each other run, all runs                     (--sets "A" "A+B" "A+C" "A+B+C")
  weights  : equal, and main-heavy (main 2/3, the rest share 1/3)             (only for multi-run sets)
  fusion   : none | mean | max | frontal-weighted (0.5 ... 0.9)              (analysis.ensemble.fusion_list)
  average  : mean of logits (each run has its own temperature/bias)

Rule (same as analysis.ensemble): highest val mAP_seen; the simplest configuration within --min_delta of the
best wins. Val parquets hold the 40 seen classes only (R3). The test build uses all 45 columns (no label).

  python -m analysis.multirun select --config C --opts ... --member A=<val.pq> --member B=<val.pq> ... \
         --sets A A+B A+C A+B+C --min_delta 0.0005 --out DIR
  python -m analysis.multirun build  --config C --opts ... --member A=<test.pq> ... --choice DIR/mr_choice.json \
         --out_parquet P
"""
import argparse
import datetime as _dt
import json
import os

import numpy as np
import pandas as pd

from analysis.ensemble import (FUSION_RANK, _groups, _sigmoid, frontal_flags, fuse, fusion_list, fusion_name,
                               load_member)
from common.config import load_config
from common.metrics import per_class_metrics, summarize
from common.protocol import read_csv_guarded, sha256_file


def _members(specs):
    out = {}
    for s in specs:
        lab, path = s.split("=", 1)
        assert lab not in out, f"duplicate member label {lab}"
        assert os.path.exists(path), f"{lab}: {path} missing"
        out[lab] = path
    return out


def _aligned(files, ref_ids=None):
    """{label: (ids, classes, logits, meta)} with every member re-ordered to the first member's rows."""
    out, ids0 = {}, ref_ids
    for lab, f in files.items():
        ids, cls, L, meta = load_member(f)
        if ids0 is None:
            ids0 = ids
        if not (len(ids) == len(ids0) and (ids == ids0).all()):
            assert set(ids) == set(ids0), f"{lab}: rows differ from the first member ({len(ids)} vs {len(ids0)})"
            pos = pd.Series(np.arange(len(ids)), index=ids).loc[ids0].to_numpy()
            L, meta = L[pos], meta.iloc[pos].reset_index(drop=True)
        out[lab] = (ids0, cls, L, meta.reset_index(drop=True))
    cls0 = next(iter(out.values()))[1]
    for lab, (_, cls, _, _) in out.items():
        assert cls == cls0, f"{lab}: class columns differ from the first member"
    return out


def weight_options(n):
    if n == 1:
        return [("single", [1.0])]
    return [("equal", [1.0 / n] * n), ("main2/3", [2 / 3] + [1 / 3 / (n - 1)] * (n - 1))]


def combine(al, labels, weights):
    return sum(w * al[l][2] for l, w in zip(labels, weights))


def cmd_select(a):
    cfg = load_config(a.config, a.opts)
    files = _members(a.member)
    main = next(iter(files))
    al = _aligned(files)
    ids, classes, _, meta = al[main]
    groups = _groups(cfg, classes)
    assert len(groups["seen"]) == len(classes), "val predictions must hold exactly the 40 seen classes (R3)"
    lab = read_csv_guarded(os.path.join(cfg.paths.h5_dir, "val_index.csv"))
    lab = lab[lab["ok"] == 1].copy()
    lab["dicom_id"] = lab["dicom_id"].astype(str)
    y = lab.set_index("dicom_id").loc[ids, classes].to_numpy().astype(int)
    fr = frontal_flags(cfg.paths.h5_dir, "val", ids)
    study = meta["study_id"].to_numpy()
    rows = []
    for si, s in enumerate(a.sets):
        labels = s.split("+")
        assert labels[0] == main and all(l in files for l in labels), f"set {s}: must start with {main}"
        for wi, (wname, w) in enumerate(weight_options(len(labels))):
            L = combine(al, labels, w)
            for mode, fw in fusion_list():
                S = fuse(L, study, fr, mode, fw)
                sm = summarize(per_class_metrics(y, S, classes), groups)
                rows.append({"set": s, "n_runs": len(labels), "set_idx": si, "weights": wname, "w_idx": wi,
                             "w": w, "fusion": fusion_name(mode, fw), "mode": mode, "fw": fw,
                             "fusion_rank": FUSION_RANK[mode], "mAP_seen": sm["mAP_seen"],
                             "mAUROC_seen": sm["mAUROC_seen"], "mAP_rare": sm.get("mAP_rare")})
                print(f"  {s:8s} {wname:8s} {rows[-1]['fusion']:6s} val mAP_seen {sm['mAP_seen']:.4f} "
                      f"mAUROC_seen {sm['mAUROC_seen']:.4f}", flush=True)
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["n_runs"], rows[i]["set_idx"], rows[i]["w_idx"],
                                                     rows[i]["fusion_rank"], -(rows[i]["fw"] or 0)))
    best = max(r["mAP_seen"] for r in rows)
    ch = next(rows[i] for i in order if rows[i]["mAP_seen"] >= best - a.min_delta)
    ref = next(r for r in rows if r["set"] == main and r["fusion"] == a.reference_fusion)
    out = {"time": _dt.datetime.now(_dt.timezone.utc).isoformat(), "metric": "val mAP_seen (R3)",
           "rule": f"simplest configuration within {a.min_delta} of the best val mAP_seen",
           "members": {k: os.path.basename(v) for k, v in files.items()},
           "member_val_sha256": {k: sha256_file(v) for k, v in files.items()},
           "reference": {k: ref[k] for k in ("set", "fusion", "mAP_seen", "mAUROC_seen")},
           "chosen": {k: ch[k] for k in ("set", "weights", "w", "fusion", "mode", "fw", "mAP_seen", "mAUROC_seen")},
           "gain_vs_reference": {"mAP_seen": ch["mAP_seen"] - ref["mAP_seen"],
                                 "mAUROC_seen": ch["mAUROC_seen"] - ref["mAUROC_seen"]},
           "table": rows}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out, open(os.path.join(a.out, "mr_choice.json"), "w"), indent=1, default=float)
    md = ["| runs | weights | fusion | val mAP_seen | Δ mAP vs ref | val mAUROC_seen | Δ AUROC vs ref |",
          "|---|---|---|---|---|---|---|"]
    for i in order:
        r = rows[i]
        md.append(f"| {r['set']} | {r['weights']} | {r['fusion']} | {r['mAP_seen']:.4f} | "
                  f"{r['mAP_seen'] - ref['mAP_seen']:+.4f} | {r['mAUROC_seen']:.4f} | "
                  f"{r['mAUROC_seen'] - ref['mAUROC_seen']:+.4f} |" + (" **← chosen**" if r is ch else ""))
    txt = (f"# Multi-run ensemble: selection on val-seen (R3)\n\nreference = {main} / {a.reference_fusion} "
           f"(the already-tested FINAL)\n\n" + "\n".join(md) + f"\n\nrule: {out['rule']}\n\n**chosen: {ch['set']} / "
           f"{ch['weights']} / {ch['fusion']}** (val mAP_seen {ch['mAP_seen']:.4f}, mAUROC_seen {ch['mAUROC_seen']:.4f})\n")
    open(os.path.join(a.out, "mr_choice.md"), "w").write(txt)
    print("\n" + txt)


def cmd_build(a):
    cfg = load_config(a.config, a.opts)
    ch = json.load(open(a.choice))["chosen"]
    files = _members(a.member)
    labels = ch["set"].split("+")
    missing = [l for l in labels if l not in files]
    assert not missing, f"test predictions missing for {missing}"
    al = _aligned({l: files[l] for l in labels})
    ids, classes, _, meta = al[labels[0]]
    assert len(classes) == 45, f"test predictions should hold all 45 classes, got {len(classes)}"
    idx = read_csv_guarded(os.path.join(cfg.paths.h5_dir, "test_index.csv"))
    assert set(idx.loc[idx["ok"] == 1, "dicom_id"].astype(str)) == set(ids), "members do not cover the test index"
    L = combine(al, labels, ch["w"])
    S = fuse(L, meta["study_id"].to_numpy(), frontal_flags(cfg.paths.h5_dir, "test", ids), ch["mode"], ch["fw"])
    out = pd.concat([meta[["dicom_id", "subject_id", "study_id"]].reset_index(drop=True),
                     pd.DataFrame(_sigmoid(S), columns=classes)], axis=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_parquet)), exist_ok=True)
    out.to_parquet(a.out_parquet, index=False)
    json.dump({"choice": a.choice, "choice_sha256": sha256_file(a.choice), "chosen": ch,
               "members": {l: files[l] for l in labels}, "member_sha256": {l: sha256_file(files[l]) for l in labels}},
              open(a.out_parquet[:-len(".parquet")] + ".json", "w"), indent=1, default=float)
    print(f"wrote {a.out_parquet} ({len(out):,} rows) | {ch['set']} / {ch['weights']} / {ch['fusion']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--config", required=True)
    p.add_argument("--opts", nargs="*", default=[])
    p.add_argument("--member", action="append", required=True, help="label=<val parquet>; first = main model")
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--min_delta", type=float, default=0.0005)
    p.add_argument("--reference_fusion", default="none")
    p.add_argument("--out", required=True)
    p = sub.add_parser("build")
    p.add_argument("--config", required=True)
    p.add_argument("--opts", nargs="*", default=[])
    p.add_argument("--member", action="append", required=True, help="label=<test parquet>")
    p.add_argument("--choice", required=True)
    p.add_argument("--out_parquet", required=True)
    a = ap.parse_args()
    {"select": cmd_select, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
