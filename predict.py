"""Inference with a trained checkpoint -> predictions parquet (+ raw components for post-hoc
branch selection).  Test prediction needs NO labels; metrics are computed by eval_test.py.

  python predict.py --config configs/base.yaml --split test               # uses status.json selection
  python predict.py --config configs/base.yaml --split test --ckpt path/to/ep07_ema.pt --lora_scale 0.75 --branch both
  python predict.py --config ... --split test --opts text.hilum_text=hilum   # ablation 6 (needs that text cache)
"""
import os

import numpy as np
import pandas as pd
import torch

from common.config import base_argparser, load_config
from common.inference import run_inference
from common.setup import class_setup, h5_paths, load_stats, model_input_size, run_dir
from common.utils import (dist_init, get_logger, load_json, resolve_precision, save_json,
                          torch_load)
from data.dataset import EvalTransform, H5Dataset
from data.prompts import TextBank
from models.zs_model import ZeroShotModel


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def resolve_ckpt(cfg, ckpt):
    rd = run_dir(cfg)
    if ckpt:
        return ckpt
    st = os.path.join(rd, "status.json")
    assert os.path.exists(st), f"{st} missing (training incomplete?) -> pass --ckpt"
    info = load_json(st)
    assert info.get("status") == "complete", f"training not complete: {info}"
    ck = info["checkpoint"]
    if not os.path.exists(ck):     # run dir was moved/restored (e.g. another Kaggle session): same file name
        alt = os.path.join(rd, os.path.basename(ck))
        assert os.path.exists(alt), f"checkpoint {ck} not found (also not {alt})"
        ck = alt
    return ck


def load_model(cfg, ckpt_path, device, log=None):
    online = int(cfg.text.finetune_last_n or 0) > 0
    bank = TextBank(cfg.paths.text_cache, keep_hidden=not online)
    model = ZeroShotModel(cfg, bank.hidden_dim, bank.n_layers, log).to(device)
    sd = torch_load(ckpt_path)
    model.load_trainable_state_dict(sd["state"])
    model.set_stage(2)          # LoRA active (scale set per call)
    model.eval()
    return model, bank, sd


def predict_split(cfg, ckpt_path, split, lora_scale, device, amp_dtype, log, rank=0, world=1, classes=None,
                  pn=False):
    stats = load_stats(cfg)
    cs = class_setup(cfg, stats)
    model, bank, sd = load_model(cfg, ckpt_path, device, log)
    assert sd["train_classes"] == cs["train_classes"], "checkpoint was trained on a different class set"
    if classes is None:
        classes = list(bank.classes) if split == "test" else cs["val_classes"]   # val: seen only (R3)
    size = model_input_size(cfg)
    idx_csv, h5 = h5_paths(cfg, split)
    # val: identical subset to the one used for per-epoch selection during training
    ds = H5Dataset(idx_csv, h5, None, EvalTransform(size, cfg.image_encoder.minmax_rescale),
                   max_samples=cfg.eval.val_max_samples if split == "val" else None, seed=12345)
    comp = run_inference(model, ds, bank, classes, list(cfg.eval.templates), device, amp_dtype,
                         cfg.eval.batch_size, cfg.eval.num_workers, lora_scale=lora_scale,
                         rank=rank, world=world, log=log, desc=f"{split} s={lora_scale}", pn=pn)
    return model, ds, comp


def main():
    ap = base_argparser("predict")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--lora_scale", type=float, default=None)
    ap.add_argument("--branch", default=None, choices=["both", "global", "fusion"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--save_pn", action="store_true",
                    help="v6: also write <name>_pn.npz (per-class positive/negative prompt scores) for analysis.scoring")
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    rank, world, local = dist_init()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = resolve_precision(cfg.train.precision, device)
    out_dir = os.path.join(run_dir(cfg), "predictions")
    os.makedirs(out_dir, exist_ok=True)
    log = get_logger(log_file=os.path.join(out_dir, "predict.log"), rank=rank)
    ckpt = resolve_ckpt(cfg, args.ckpt)
    s = cfg.eval.lora_scale if args.lora_scale is None else args.lora_scale
    br = args.branch or cfg.eval.branch
    log.info(f"checkpoint {ckpt} | split {args.split} | lora_scale {s} | branch {br}")
    model, ds, comp = predict_split(cfg, ckpt, args.split, s, device, amp_dtype, log, rank, world, pn=args.save_pn)
    if rank != 0:
        return
    classes = comp["classes"]
    logits = model.combine(comp["dg"], comp["df"], br)
    df = ds.df[["dicom_id", "subject_id", "study_id"]].copy()
    probs = pd.DataFrame(sigmoid(logits).astype(np.float64), columns=classes)
    df = pd.concat([df.reset_index(drop=True), probs], axis=1)
    ep = os.path.basename(ckpt).split("_")[0]
    name = f"{args.split}_{ep}_s{s}_{br}{('_' + args.tag) if args.tag else ''}"
    pq = os.path.join(out_dir, name + ".parquet")
    df.to_parquet(pq, index=False)
    np.savez_compressed(os.path.join(out_dir, name + "_components.npz"),
                        dg=comp["dg"] if comp["dg"] is not None else np.zeros(0),
                        df=comp["df"] if comp["df"] is not None else np.zeros(0),
                        tau=comp["tau"], lam=comp["lam"], bias=comp["bias"], classes=np.array(classes),
                        dicom_id=ds.df["dicom_id"].astype(str).to_numpy())
    if args.save_pn:
        np.savez_compressed(os.path.join(out_dir, name + "_pn.npz"),
                            **{k: (comp[k] if comp.get(k) is not None else np.zeros(0)) for k in ("gp", "gn", "fp", "fn")},
                            tau=comp["tau"], lam=comp["lam"], bias=comp["bias"], classes=np.array(classes),
                            dicom_id=ds.df["dicom_id"].astype(str).to_numpy(), branch=br, scoring=model.scoring)
    save_json({"ckpt": ckpt, "split": args.split, "lora_scale": s, "branch": br, "n": len(df),
               "text_cache": cfg.paths.text_cache, "tau": comp["tau"], "lam": comp["lam"], "bias": comp["bias"]},
              os.path.join(out_dir, name + ".json"))
    log.info(f"wrote {pq} ({len(df):,} rows x {len(classes)} classes)")


if __name__ == "__main__":
    main()
