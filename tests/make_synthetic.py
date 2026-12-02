"""Builds a small fake CXR-LT world (labels.csv, image roots, CheXFound-format ckpt, tiny BERT)
with exactly the real file formats, plus a config pointing at it.  Used for end-to-end tests.

  python tests/make_synthetic.py --root /tmp/zsxr_synth --chexfound_repo ../CheXFound
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.constants import SEEN_CLASSES, UNSEEN_CLASSES  # noqa
from data.prompts import build_prompt_table  # noqa


def make_labels(rng, n_subj=150):
    classes = sorted(SEEN_CLASSES + UNSEEN_CLASSES)   # real CSV is alphabetical
    prev = {c: rng.uniform(0.03, 0.25) for c in classes}
    rows = []
    subj_ids = rng.choice(np.arange(10_000_000, 19_999_999), n_subj, replace=False)
    for si, s in enumerate(subj_ids):
        split = "train" if si < 0.6 * n_subj else ("val" if si < 0.8 * n_subj else "test")
        for st in range(rng.integers(1, 3)):
            study = int(rng.integers(50_000_000, 59_999_999))
            lab = {c: int(rng.random() < prev[c]) for c in classes}
            views = [("PA", "postero-anterior"), ("LATERAL", "lateral")] if rng.random() < 0.5 else \
                [("AP", "antero-posterior")]
            if rng.random() < 0.15:
                views.append((np.nan, "postero-anterior"))      # frontal by rule 2
            if rng.random() < 0.1:
                views.append(("AP AXIAL", "antero-posterior"))
            if rng.random() < 0.05:
                views.append((np.nan, "lateral"))
            for vp, cm in views:
                d = "-".join(f"{rng.integers(0, 16**8):08x}" for _ in range(5))
                rows.append({"dicom_id": d, "subject_id": int(s), "study_id": study, "ViewPosition": vp,
                             "ViewCodeSequence_CodeMeaning": cm,
                             "fpath": f"files/p{str(s)[:2]}/p{s}/s{study}/{d}.jpg", **lab, "split": split})
    df = pd.DataFrame(rows)
    # guarantee >= 2 train positives per class, and positives for unseen classes in test
    for c in classes:
        for sp in ("train", "val", "test"):
            ix = df.index[df["split"] == sp].to_numpy()
            if df.loc[ix, c].sum() < 3:
                df.loc[rng.choice(ix, 3, replace=False), c] = 1
    return df[["dicom_id", "subject_id", "study_id", "ViewPosition", "ViewCodeSequence_CodeMeaning", "fpath"]
              + classes + ["split"]]


def write_images(df, root, rng):
    nested = os.path.join(root, "mirror", "files")
    flats = [os.path.join(root, f"missing_{k}") for k in (1, 2)]
    for f in flats:
        os.makedirs(f, exist_ok=True)
    classes = [c for c in df.columns if c in SEEN_CLASSES + UNSEEN_CLASSES]
    for i, r in df.iterrows():
        u = rng.random()
        if u < 0.03:
            continue                                    # image missing everywhere
        h, w = int(rng.integers(260, 360)), int(rng.integers(220, 320))
        img = rng.normal(90, 30, (h, w))
        # weak class signal: a bright square whose location depends on the positive classes
        for j, c in enumerate(classes):
            if r[c]:
                y0, x0 = (j * 37) % (h - 30), (j * 53) % (w - 30)
                img[y0:y0 + 30, x0:x0 + 30] += 90
        img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        if u < 0.75:
            p = os.path.join(nested, f"p{str(r.subject_id)[:2]}", f"p{r.subject_id}", f"s{r.study_id}")
            os.makedirs(p, exist_ok=True)
            img.save(os.path.join(p, f"{r.dicom_id}.jpg"), quality=92)
        else:
            img.save(os.path.join(flats[int(u > 0.9)], f"{r.dicom_id}.jpg"), quality=92)
    # one corrupt image to exercise the 'ok' flag
    bad = df[(df["split"] == "test") & df["ViewPosition"].isin(["PA", "AP"])].iloc[0]
    p = os.path.join(nested, f"p{str(bad.subject_id)[:2]}", f"p{bad.subject_id}", f"s{bad.study_id}")
    os.makedirs(p, exist_ok=True)
    with open(os.path.join(p, f"{bad.dicom_id}.jpg"), "wb") as f:
        f.write(b"not a jpeg")
    return [{"path": nested, "layout": "nested"}] + [{"path": f, "layout": "flat"} for f in flats]


def make_chexfound(root, repo, img=64):
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, repo)
    from chexfound.models import vision_transformer as rv
    torch.manual_seed(0)
    m = rv.vit_small(img_size=img, patch_size=16, init_values=1e-5, ffn_layer="swiglufused", block_chunks=4,
                     qkv_bias=True, proj_bias=True, ffn_bias=True, num_register_tokens=4,
                     interpolate_offset=0.1, interpolate_antialias=False)
    with torch.no_grad():   # make it behave like a trained ViT (non-degenerate layer-scale)
        for n, p in m.named_parameters():
            if n.endswith("gamma"):
                p.uniform_(0.3, 1.0)
    d = os.path.join(root, "chexfound")
    os.makedirs(d, exist_ok=True)
    sd = {"backbone." + k: v for k, v in m.state_dict().items()}
    sd["dino_head.last_layer.weight"] = torch.zeros(2, 2)
    torch.save({"teacher": sd}, os.path.join(d, "teacher_checkpoint.pth"))
    cfg = {"student": {"arch": "vit_small", "patch_size": 16, "ffn_layer": "swiglufused", "block_chunks": 4,
                       "num_register_tokens": 4, "layerscale": 1e-5, "qkv_bias": True, "proj_bias": True,
                       "ffn_bias": True, "interpolate_offset": 0.1, "interpolate_antialias": False},
           "crops": {"global_crops_size": img}}
    with open(os.path.join(d, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)
    return os.path.join(d, "config.yaml"), os.path.join(d, "teacher_checkpoint.pth")


def make_tiny_bert(root):
    from transformers import BertConfig, BertModel, BertTokenizer
    import re
    rows = build_prompt_table(sorted(SEEN_CLASSES + UNSEEN_CLASSES)) + \
        build_prompt_table(["Hilum"], hilum_text="hilum")
    words = sorted({w for r in rows for w in re.findall(r"\w+|[^\w\s]", r["text"].lower())})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    while len(vocab) in (35, 40, 45):
        vocab.append(f"[unused{len(vocab)}]")
    d = os.path.join(root, "BiomedVLP-CXR-BERT-general-tiny")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "vocab.txt"), "w") as f:
        f.write("\n".join(vocab) + "\n")
    tok = BertTokenizer(os.path.join(d, "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(d)
    torch.manual_seed(0)
    bcfg = BertConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                      intermediate_size=128, max_position_embeddings=64)
    BertModel(bcfg).save_pretrained(d)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/zsxr_synth")
    ap.add_argument("--chexfound_repo", default=os.path.join(os.path.dirname(ROOT), "CheXFound"))
    ap.add_argument("--prefix_study_ids", action="store_true",
                    help="write study_id as 's50414267' like the real CXR-LT labels.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    os.makedirs(args.root, exist_ok=True)
    df = make_labels(rng)
    lab_dir = os.path.join(args.root, "files-01")
    os.makedirs(lab_dir, exist_ok=True)
    out_df = df.copy()
    if args.prefix_study_ids:
        out_df["study_id"] = "s" + out_df["study_id"].astype(str)
    out_df.to_csv(os.path.join(lab_dir, "labels.csv"), index=False)
    out_df[out_df["split"] == "train"].drop(columns=UNSEEN_CLASSES).to_csv(
        os.path.join(lab_dir, "train_labeled.csv"), index=False)
    roots = write_images(df, args.root, rng)
    cf, ck = make_chexfound(args.root, args.chexfound_repo)
    bert = make_tiny_bert(args.root)
    fr = df[df["ViewPosition"].astype(str).str.match(r"^(PA|AP)") |
            (df["ViewPosition"].isna() & df["ViewCodeSequence_CodeMeaning"].isin(["postero-anterior", "antero-posterior"]))]
    exp = {s: int((fr["split"] == s).sum()) for s in ("train", "val", "test")}
    cfg = {
        "_base_": os.path.join(ROOT, "configs", "base.yaml"),
        "experiment": {"name": "synth_main", "output_root": os.path.join(args.root, "runs")},
        "paths": {"labels_csv": os.path.join(lab_dir, "labels.csv"),
                  "train_labeled_csv": os.path.join(lab_dir, "train_labeled.csv"),
                  "image_roots": roots,
                  "chexfound_config": cf, "chexfound_ckpt": ck,
                  "work_dir": os.path.join(args.root, "work")},
        "data": {"expected_frontal": exp, "exists_check_threads": 4, "rare_threshold": 12},
        "preprocess": {"num_workers": 2, "chunk": 32},
        "image_encoder": {"lora": {"r": 4, "alpha": 8}},
        "text": {"model_name": bert},
        "model": {"dim": 64, "img_proj_hidden": 128, "attnpool_heads": 4, "score_hidden": 32,
                  "fusion": {"layers": 2, "heads": 4, "ffn": 128, "prompt_chunk": 20}},
        "train": {"batch_size": 8, "num_workers": 2, "precision": "fp32", "save_every_steps": 5,
                  "stage1": {"epochs": 1, "lr": 1.0e-3}, "stage2": {"epochs": 2, "warmup_steps": 2,
                                                                    "lr_lora": 1.0e-3, "lr_head": 1.0e-3},
                  "log_every": 5},
        "eval": {"batch_size": 16, "num_workers": 2},
        "sanity": {"random_eval_samples": 50},
        "bootstrap": {"n": 200},
    }
    with open(os.path.join(args.root, "synth.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"synthetic world at {args.root}: {len(df)} rows, frontal {exp}; config {args.root}/synth.yaml")


if __name__ == "__main__":
    main()
