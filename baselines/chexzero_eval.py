"""B1: CheXzero (official weights), no training, "{}" vs "no {}" softmax pair, CheXzero's own
preprocessing (aspect-preserving 320 px + black pad, normalise mean 101.48761 / std 83.43944 on the
0-255 scale, resize 224 bicubic).  Runs on the SAME frontal test index as every other model (R6).

  git clone https://github.com/rajpurkarlab/CheXzero   (needs: pip install ftfy regex)
  python -m baselines.chexzero_eval --config configs/base.yaml --chexzero_repo /kaggle/working/CheXzero \
      --ckpts /kaggle/input/.../best_64_5e-05_original_22000_0.864.pt [more ckpts -> ensemble mean]
  then: python eval_test.py --config configs/base.yaml --pred <out>.parquet --run_name B1_chexzero

Leakage level L3 (CheXzero saw MIMIC-CXR image-report pairs): good unseen numbers need that caveat.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common.config import load_config
from common.constants import class_text
from common.utils import get_logger, load_json

Image.MAX_IMAGE_PIXELS = None
MEAN, STD = 101.48761, 83.43944


def chexzero_preprocess(path, desired=320):
    """Replicates CheXzero data_process.preprocess (ANTIALIAS == LANCZOS)."""
    with Image.open(path) as im:           # no JPEG draft: keep CheXzero's full-resolution decode
        im = im.convert("L")
        w, h = im.size
        r = float(desired) / max(w, h)
        ns = (int(w * r), int(h * r))
        im = im.resize(ns, Image.LANCZOS)
        new = Image.new("L", (desired, desired))
        new.paste(im, ((desired - ns[0]) // 2, (desired - ns[1]) // 2))
        return np.asarray(new, dtype=np.float32)


class CXZDataset(Dataset):
    def __init__(self, paths, res):
        self.paths, self.res = paths, res

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        a = torch.from_numpy(chexzero_preprocess(self.paths[i]))[None].repeat(3, 1, 1)
        a = (a - MEAN) / STD
        if self.res != 320:
            a = F.interpolate(a[None], size=(self.res, self.res), mode="bicubic", align_corners=False)[0]
        return a, i


@torch.no_grad()
def text_features(model, clip_mod, names, device):
    pos = clip_mod.tokenize(names, context_length=77).to(device)
    neg = clip_mod.tokenize([f"no {n}" for n in names], context_length=77).to(device)
    tp = F.normalize(model.encode_text(pos).float(), dim=-1)
    tn = F.normalize(model.encode_text(neg).float(), dim=-1)
    return tp, tn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--chexzero_repo", required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--names", choices=["raw", "normalized"], default="raw",
                    help="raw = CSV names (as CXR-CML's CheXzero baseline); normalized = our CLASS_TEXT")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    sys.path.insert(0, args.chexzero_repo)
    import clip as clip_mod                       # CheXzero's clip.py (tokenizer)
    from model import build_model                 # CheXzero's model.py
    out = args.out or os.path.join(cfg.experiment.output_root, "baselines", "B1_chexzero",
                                   f"test_chexzero_{args.names}.parquet")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log = get_logger(log_file=os.path.join(os.path.dirname(out), "chexzero_eval.log"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stats = load_json(os.path.join(cfg.paths.splits_dir, "class_stats.json"))
    classes = list(stats["class_order_csv"])
    names = [c if args.names == "raw" else class_text(c, cfg.text.hilum_text) for c in classes]
    idx = pd.read_csv(os.path.join(cfg.paths.h5_dir, "test_index.csv"))
    idx = idx[idx["ok"] == 1].reset_index(drop=True)          # R6: same rows as every model
    log.info(f"test images: {len(idx):,}; {len(args.ckpts)} checkpoint(s); names={args.names}")

    probs_all = []
    for ck in args.ckpts:
        sd = torch.load(ck, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        model = build_model(dict(sd)).float().to(device).eval()
        res = model.visual.input_resolution
        tp, tn = text_features(model, clip_mod, names, device)
        dl = DataLoader(CXZDataset(idx["path"].tolist(), res), batch_size=args.batch_size,
                        num_workers=args.num_workers, shuffle=False)
        out_p = np.zeros((len(idx), len(classes)), dtype=np.float64)
        with torch.no_grad():
            for x, i in dl:
                f = F.normalize(model.encode_image(x.to(device)).float(), dim=-1)
                lp, ln = f @ tp.t(), f @ tn.t()               # raw cosine, as in CheXzero
                p = torch.exp(lp) / (torch.exp(lp) + torch.exp(ln))
                out_p[i.numpy()] = p.cpu().numpy()
        probs_all.append(out_p)
        log.info(f"  done {os.path.basename(ck)} (input {res}px)")
    P = np.mean(probs_all, axis=0)
    df = pd.concat([idx[["dicom_id", "subject_id", "study_id"]], pd.DataFrame(P, columns=classes)], axis=1)
    df.to_parquet(out, index=False)
    log.info(f"wrote {out}")


if __name__ == "__main__":
    main()
