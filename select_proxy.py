"""Proxy-unseen hyper-parameter selection (Section 7). Never touches the real unseen classes.

Phases (run in order; each is idempotent / skips finished work):
  train    : for every fold x grid point, run train.py in proxy mode
  posthoc  : collect per-epoch proxy H for every branch and LoRA scale s in {1, 0.5, 0.75} from each
             run's history (the extra scales are scored during training -> no per-epoch checkpoints)
  select   : choose the setting with the best mean H over folds -> best_hparams.json (+ final-run opts)

Example (γ− and β first, L fixed, as the spec suggests):
  python select_proxy.py train   --config configs/base.yaml --grid loss.gamma_neg=2,4 loss.distill_beta=0,0.05,0.2
  python select_proxy.py posthoc --config configs/base.yaml --grid loss.gamma_neg=2,4 loss.distill_beta=0,0.05,0.2
  python select_proxy.py select  --config configs/base.yaml --grid loss.gamma_neg=2,4 loss.distill_beta=0,0.05,0.2
Then a second round for model.fusion.layers=2,3 with the chosen γ−/β passed via --opts.
Use --launcher "torchrun --nproc_per_node=2" on 2 GPUs, and --opts train.subsample_frac=... to save time.
"""
import argparse
import itertools
import os
import shlex
import subprocess
import sys
import time

import numpy as np

from common.config import load_config
from common.constants import PROXY_FOLDS
from common.setup import run_dir
from common.utils import get_logger, load_json, save_json


def parse_grid(items):
    keys, vals = [], []
    for it in items:
        k, v = it.split("=", 1)
        keys.append(k)
        vals.append(v.split(","))
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)] if keys else [{}]


def tag_of(combo):
    return "_".join(f"{k.split('.')[-1]}{v}" for k, v in combo.items()) or "default"


def run_opts(fold, combo, base_opts, prefix, scales=(), keep="best"):
    name = f"{prefix}_{fold}_{tag_of(combo)}"
    sc = "[" + ",".join(str(float(x)) for x in scales) + "]"
    # extra LoRA scales are scored inside training (every stage-2 epoch) -> no per-epoch checkpoints needed
    return ["proxy.enabled=true", f"proxy.fold={fold}", f"experiment.name={name}",
            f"eval.extra_lora_scales={sc}", f"train.keep_epoch_ckpts={keep}",
            "train.delete_last_on_complete=true"] + \
        [f"{k}={v}" for k, v in combo.items()] + list(base_opts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["train", "posthoc", "select"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--grid", nargs="*", default=[])
    ap.add_argument("--opts", nargs="*", default=[], help="shared overrides for all proxy runs")
    ap.add_argument("--folds", nargs="+", default=list(PROXY_FOLDS))
    ap.add_argument("--prefix", default="proxy")
    ap.add_argument("--launcher", default=f"{shlex.quote(sys.executable)}",
                    help='e.g. "python -m torch.distributed.run --standalone --nproc_per_node=2"')
    ap.add_argument("--scales", nargs="+", type=float, default=[0.5, 0.75])
    ap.add_argument("--keep_ckpts", default="best", choices=["best", "all"])
    ap.add_argument("--budget_hours", type=float, default=None,
                    help="wall-clock budget for the whole train phase; each run gets what is left")
    args = ap.parse_args()
    grid = parse_grid(args.grid)
    base_cfg = load_config(args.config, args.opts)
    out = os.path.join(base_cfg.experiment.output_root, f"{args.prefix}_selection")
    os.makedirs(out, exist_ok=True)
    log = get_logger(log_file=os.path.join(out, "select_proxy.log"))
    log.info(f"{len(grid)} grid points x {len(args.folds)} folds")

    runs = {}
    for fold in args.folds:
        for combo in grid:
            opts = run_opts(fold, combo, args.opts, args.prefix, args.scales, args.keep_ckpts)
            cfg = load_config(args.config, opts)
            runs[(fold, tag_of(combo))] = (cfg, opts, combo)

    # ------------------------------------------------------------------------------ train
    if args.phase == "train":
        t_phase = time.time()
        for (fold, tag), (cfg, opts, combo) in runs.items():
            st = os.path.join(run_dir(cfg), "status.json")
            if os.path.exists(st) and load_json(st).get("status") == "complete":
                log.info(f"[skip] {fold} {tag} complete")
                continue
            extra = []
            if args.budget_hours:
                left = args.budget_hours - (time.time() - t_phase) / 3600
                if left < 0.5:
                    log.info(f"session budget used up ({args.budget_hours:.1f} h) -> continue in the next session")
                    raise SystemExit(2)
                extra = [f"train.max_runtime_hours={left:.2f}"]      # later override wins
            cmd = shlex.split(args.launcher) + ["train.py", "--config", args.config, "--opts"] + opts + extra
            log.info("RUN " + " ".join(shlex.quote(c) for c in cmd))
            r = subprocess.run(cmd)
            if r.returncode != 0:
                raise SystemExit(f"training failed for {fold} {tag}")
            if load_json(st).get("status") != "complete":
                log.info("run stopped on the time budget; re-run this phase in the next session to resume")
                raise SystemExit(2)
        return

    # ------------------------------------------------------------------------------ posthoc
    table_p = os.path.join(out, "proxy_table.json")
    table = load_json(table_p) if os.path.exists(table_p) else {}
    if args.phase == "posthoc":
        for (fold, tag), (cfg, opts, combo) in runs.items():
            hp = os.path.join(run_dir(cfg), "history.json")
            if not os.path.exists(hp):
                log.warning(f"missing history for {fold} {tag}; train it first")
                continue
            for rec in load_json(hp):
                per_scale = {str(float(rec.get("val_lora_scale", 1.0))): rec["val"]}
                per_scale.update(rec.get("val_extra_scales") or {})
                for s_, res in per_scale.items():
                    for br, sm in res.items():
                        if not isinstance(sm, dict):
                            continue
                        table[f"{fold}|{tag}|{rec['global_epoch']}|{s_}|{br}"] = {
                            "H": sm["H_mAP_seen_unseen"], "seen": sm["mAP_seen"], "unseen": sm["mAP_unseen"],
                            "H_auroc": sm.get("H_mAUROC_seen_unseen")}
        save_json(table, table_p)
        log.info(f"proxy table: {len(table)} entries -> {table_p}")
        return

    # ------------------------------------------------------------------------------ select
    agg = aggregate(table, args.folds)
    assert agg, "empty proxy table: run the posthoc phase first"
    best_k, best_v = max(agg.items(), key=lambda kv: kv[1]["H"])
    tag, ep, s, br = best_k.split("|")
    combo = next(c for (f, t), (_, _, c) in runs.items() if t == tag)
    top = sorted(agg.items(), key=lambda kv: -kv[1]["H"])[:15]
    for k, v in top:
        log.info(f"  {k:60s} meanH={v['H']:.4f} seen={v['seen']:.4f} unseen={v['unseen']:.4f} folds={v['n_folds']}")
    final_opts = [f"{k}={v}" for k, v in combo.items()] + [f"eval.lora_scale={s}", f"eval.branch={br}"]
    sub = base_cfg.train.get("subsample_frac")
    if sub and float(sub) < 1.0:
        # an epoch of a subsampled proxy run is ~1/subsample_frac fewer optimizer steps than an epoch of
        # the full-data final run, so the epoch index does not transfer -> let val-seen mAP / early
        # stopping (R3) pick the final checkpoint instead
        log.info(f"proxy runs used train.subsample_frac={sub}: best proxy epoch ({ep}) is NOT transferred "
                 f"to the final run (different number of steps per epoch)")
    else:
        final_opts.append(f"selection.select_epoch={ep}")
    res = {"best_key": best_k, "mean_H": best_v, "hparams": combo, "epoch": int(ep), "lora_scale": float(s),
           "branch": br, "final_run_opts": final_opts,
           "note": ("epoch = global epoch (stage1 + stage2). It is passed to the final run as selection.select_epoch "
                    "only when the proxy runs used the full training set; with train.subsample_frac the final "
                    "run selects its checkpoint on val-seen mAP instead (R3).")}
    save_json(res, os.path.join(out, "best_hparams.json"))
    log.info(f"BEST: {best_k} meanH={best_v['H']:.4f} -> final run: --opts {' '.join(final_opts)}")


def aggregate(table, folds):
    by = {}
    for k, v in table.items():
        fold, rest = k.split("|", 1)
        by.setdefault(rest, {})[fold] = v
    agg = {}
    for rest, d in by.items():
        if all(f in d for f in folds):
            agg[rest] = {"H": float(np.mean([d[f]["H"] for f in folds])),
                         "seen": float(np.mean([d[f]["seen"] for f in folds])),
                         "unseen": float(np.mean([d[f]["unseen"] for f in folds])), "n_folds": len(folds)}
    return agg


if __name__ == "__main__":
    main()
