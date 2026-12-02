"""B4: frozen CheXFound + supervised linear head on the 40 seen classes (upper bound for seen;
not applicable to unseen -> unseen columns are NaN).  Features = [CLS ; mean patch] of the
frozen backbone (no LoRA), extracted once per split from the same HDF5 files.

  python -m baselines.chexfound_supervised extract --config configs/base.yaml
  python -m baselines.chexfound_supervised fit     --config configs/base.yaml
  then: python eval_test.py --config configs/base.yaml --pred <out>/test_B4.parquet --run_name B4_supervised
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common.config import load_config
from common.metrics import point_summary
from common.setup import h5_paths, load_stats, model_input_size
from common.utils import autocast_ctx, get_logger, resolve_precision, save_json
from data.dataset import EvalTransform, H5Dataset
from losses.asl import ASL, positive_weights
from models.image_encoder import ImageEncoder


def out_dir(cfg):
    return os.path.join(cfg.experiment.output_root, "baselines", "B4_chexfound_supervised")


@torch.no_grad()
def extract(cfg, log):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp, _ = resolve_precision(cfg.train.precision, device)
    enc = ImageEncoder(cfg, log).to(device).eval()
    enc.set_stage(1)                                     # LoRA off = original CheXFound
    size = model_input_size(cfg)
    for split in ("train", "val", "test"):
        p = os.path.join(out_dir(cfg), f"feats_{split}.npy")
        if os.path.exists(p):
            log.info(f"[skip] {p}")
            continue
        ds = H5Dataset(*h5_paths(cfg, split), None, EvalTransform(size, cfg.image_encoder.minmax_rescale))
        dl = DataLoader(ds, batch_size=cfg.eval.batch_size, num_workers=cfg.eval.num_workers)
        feats = np.zeros((len(ds), 2 * enc.embed_dim), dtype=np.float16)
        for x, _, i in dl:
            with autocast_ctx(device, amp):
                c, P = enc(x.to(device))
            feats[i.numpy()] = torch.cat([c, P.mean(1)], 1).float().cpu().numpy()
        np.save(p, feats)
        ds.df[["dicom_id", "subject_id", "study_id"]].to_csv(p.replace(".npy", "_ids.csv"), index=False)
        log.info(f"{split}: {feats.shape} -> {p}")


def fit(cfg, log, epochs=30, lr=1e-3, bs=1024):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = load_stats(cfg)
    seen = list(st["seen_order"])
    d = out_dir(cfg)
    Xtr = torch.from_numpy(np.load(os.path.join(d, "feats_train.npy")).astype(np.float32))
    Xva = torch.from_numpy(np.load(os.path.join(d, "feats_val.npy")).astype(np.float32))
    Xte = torch.from_numpy(np.load(os.path.join(d, "feats_test.npy")).astype(np.float32))
    ytr = torch.from_numpy(H5Dataset(*h5_paths(cfg, "train"), seen).labels.numpy())
    yva = H5Dataset(*h5_paths(cfg, "val"), seen).labels.numpy()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    head = torch.nn.Linear(Xtr.shape[1], len(seen)).to(device)
    pw = positive_weights([st["n_pos"][c] for c in seen], st["n_train_frontal"])
    crit = ASL(cfg.loss.gamma_pos, cfg.loss.gamma_neg, cfg.loss.clip, pw).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    best, best_sd = -1, None
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr))
        head.train()
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            loss = crit(head(Xtr[b].to(device)), ytr[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            S = head(Xva.to(device)).cpu().numpy()
        _, sm = point_summary(yva, S, seen, {"seen": seen})
        if sm["mAP_seen"] > best:
            best, best_sd = sm["mAP_seen"], {k: v.clone() for k, v in head.state_dict().items()}
        log.info(f"ep {ep + 1}: val mAP_seen {sm['mAP_seen']:.4f} mAUROC {sm['mAUROC_seen']:.4f}")
    head.load_state_dict(best_sd)
    with torch.no_grad():
        P = torch.sigmoid(head(Xte.to(device))).cpu().numpy()
    ids = pd.read_csv(os.path.join(d, "feats_test_ids.csv"))
    df = pd.concat([ids, pd.DataFrame(P, columns=seen)], axis=1)
    for c in st["unseen_order"]:
        df[c] = np.nan
    outp = os.path.join(d, "test_B4.parquet")
    df.to_parquet(outp, index=False)
    save_json({"best_val_mAP_seen": best}, os.path.join(d, "fit.json"))
    log.info(f"best val mAP_seen {best:.4f} -> {outp}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["extract", "fit"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    os.makedirs(out_dir(cfg), exist_ok=True)
    log = get_logger(log_file=os.path.join(out_dir(cfg), "b4.log"))
    if args.phase == "extract":
        extract(cfg, log)
    else:
        fit(cfg, log, epochs=args.epochs)


if __name__ == "__main__":
    main()
