"""V2 inference: unseen-class POSITIVE prompts = frozen sentences from other hospitals' reports
(data/external_prompts.py); NEGATIVE prompts = the V0 negative templates.  Seen classes keep V0.

Reads no labels.  Output parquet has the same layout as predict.py, so the unchanged eval_test.py
evaluates it under its own lock (e.g. run_name ours_repfull_seed0_allviews_v2).

  # one pass, V0 for all 45 classes + V2 for the unseen (the V0 part must equal predict.py)
  torchrun --nproc_per_node=2 predict_v2.py --config C --opts ... --prompts DIR/v2_prompts.json
  # faster: reuse predict.py's V0 parquet for the seen columns, recompute only the unseen (checked)
  ... --v0_parquet RUN/predictions/test_ep06_s1.0_both_allviews.parquet
  # label-free text-space check of the V2 prompts (no images)
  python predict_v2.py --config C --opts ... --prompts DIR/v2_prompts.json --diag_only

score_c = mean_{p in pos_c} s(x, p) - mean_{n in neg_c} s(x, n)   (s = cosine | fusion score)
which is exactly what predict.py computes for V0 (mean over template pairs of pos - neg).
"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from common.config import base_argparser, load_config
from common.constants import UNSEEN_CLASSES
from common.setup import h5_paths, model_input_size, run_dir
from common.utils import (all_gather_objects, autocast_ctx, contiguous_shard_indices, dist_init, get_logger,
                          resolve_precision, save_json)
from data.dataset import EvalTransform, H5Dataset
from data.external_prompts import sha256_file
from data.precompute_text import encode_hidden, load_text_model
from models.lora import lora_scale_ctx
from predict import load_model, resolve_ckpt, sigmoid


# ---------------------------------------------------------------- prompts
def load_frozen_prompts(path, log):
    man = os.path.join(os.path.dirname(path), "v2_manifest.json")
    assert os.path.exists(man), f"{man} missing: run `external_prompts freeze` first"
    m = json.load(open(man))
    h = sha256_file(path)
    assert h == m["prompts_sha256"], f"{path} differs from the frozen manifest ({h[:12]} != {m['prompts_sha256'][:12]})"
    p = json.load(open(path))
    assert set(p) == set(UNSEEN_CLASSES), sorted(p)
    log.info(f"V2 prompts frozen at {m['frozen_at']} sha {h[:16]} | "
             + ", ".join(f"{c}={len(p[c]['pos']) if p[c]['use_v2'] else 'V0'}" for c in UNSEEN_CLASSES))
    return p, m


def encode_sentences(bank, texts, device, log, max_tokens=96):
    """Frozen CXR-BERT last-L hidden states for new sentences, with a check that the text model
    reproduces the cached V0 features (same model, same layers)."""
    tok, tm = load_text_model(bank.meta["model_name"], log)
    n_l = bank.n_layers
    # identity check on 8 cached V0 prompts
    rows = list(range(min(8, len(bank))))
    enc = tok([bank.rows[i]["text"] for i in rows], padding="max_length", max_length=bank.meta["max_length"],
              truncation=True, return_tensors="pt")
    h_chk = encode_hidden(tm, enc["input_ids"], enc["attention_mask"].bool(), n_l, device=device)[:, :, :bank.T]
    if bank.hidden is not None:
        diff = (h_chk - bank.hidden[rows]).abs().max().item()
        assert diff < 1e-3, f"text model does not reproduce the cached V0 features (max diff {diff:.2e})"
        log.info(f"text model reproduces cached V0 features (max diff {diff:.1e})  ✓")
    raw = tok(texts, add_special_tokens=True)["input_ids"]
    long = [(t, len(r)) for t, r in zip(texts, raw) if len(r) > max_tokens]
    assert not long, f"V2 sentences longer than {max_tokens} tokens: {long[:3]}"
    T = max(len(r) for r in raw)
    enc = tok(texts, padding="max_length", max_length=T, truncation=False, return_tensors="pt")
    ids, am = enc["input_ids"], enc["attention_mask"].bool()
    special = (ids == tok.cls_token_id) | (ids == tok.sep_token_id)
    hidden = encode_hidden(tm, ids, am, n_l, device=device)
    del tm
    return {"hidden": hidden, "attn_mask": am, "special": special, "name_mask": am & ~special, "input_ids": ids}


def _pad(t, T, dim):
    """Right-pad tensor t along `dim` to length T with zeros/False."""
    n = T - t.shape[dim]
    if n <= 0:
        return t
    shape = list(t.shape)
    shape[dim] = n
    return torch.cat([t, torch.zeros(shape, dtype=t.dtype)], dim=dim)


def build_bank(bank, v0_classes, pairs, prompts, device, log):
    """Concatenated prompt rows: V0 rows of `v0_classes` (pos/neg pairs) + V2 positive sentences.
    Returns tb (dict of tensors), and index maps."""
    idx0 = bank.index(v0_classes, pairs)                                 # [C0, K, 2]
    tb0 = bank.gather(idx0.reshape(-1))
    v2_classes = [c for c in UNSEEN_CLASSES if prompts[c]["use_v2"]]
    texts = [s for c in v2_classes for s in prompts[c]["pos"]]
    tb2 = encode_sentences(bank, texts, device, log)
    if bank.hidden is None:
        tb2.pop("hidden")
    T = max(tb0["attn_mask"].shape[1], tb2["attn_mask"].shape[1])
    tb = {}
    for k in tb0:
        d = 2 if k == "hidden" else 1                    # hidden [P, L, T, H]; masks / ids [P, T]
        a, b = _pad(tb0[k].cpu(), T, d), _pad(tb2[k].cpu().to(tb0[k].dtype), T, d)
        tb[k] = torch.cat([a, b])
    n0 = idx0.numel()
    pos_cols, start = {}, n0
    for c in v2_classes:
        n = len(prompts[c]["pos"])
        pos_cols[c] = list(range(start, start + n))
        start += n
    C0, K = len(v0_classes), len(pairs)
    neg_cols = {c: [((v0_classes.index(c) * K) + k) * 2 + 1 for k in range(K)] for c in v2_classes}
    log.info(f"prompt rows: V0 {n0} ({C0} classes x {K} x 2) + V2 {len(texts)} positive sentences | T={T}")
    return tb, {"n0": n0, "C0": C0, "K": K, "pos": pos_cols, "neg": neg_cols, "v2_classes": v2_classes}


def reduce_scores(model, s, maps):
    """s [B, P] raw scores -> V0 [B, C0], V2 dict c -> [B]."""
    B = s.shape[0]
    v0 = model.reduce_pairs(s[:, :maps["n0"]], maps["C0"], maps["K"]).mean(-1)
    v2 = {}
    for c in maps["v2_classes"]:
        p = s[:, maps["pos"][c]].mean(1)
        v2[c] = p - s[:, maps["neg"][c]].mean(1) if model.scoring == "diff" else p
    return v0, v2


# ---------------------------------------------------------------- label-free text-space diagnostic
@torch.no_grad()
def diag(model, bank, prompts, device, log, out_dir):
    classes = list(bank.classes)
    tb, maps = build_bank(bank, classes, list(range(6)), prompts, torch.device("cpu"), log)
    model.eval()
    t = model.encode_text({k: v.to(device) for k, v in tb.items()})["t"]
    assert t is not None, "global branch disabled -> no text embedding to inspect"
    t = t.float().cpu()
    C, K = len(classes), 6
    v = t[:maps["n0"]].view(C, K, 2, -1)
    pos0 = F.normalize(v[:, :, 0].mean(1), dim=-1)
    neg0 = F.normalize(v[:, :, 1].mean(1), dim=-1)
    ni = classes.index("Normal")
    lines = ["| class | V0 cos Normal | V2 cos Normal | cos(V2, V0) | V0 pos/neg | V2 pos/neg | V2 nearest (V0 classes) |",
             "|---|---|---|---|---|---|---|"]
    res = {}
    for c in UNSEEN_CLASSES:
        i = classes.index(c)
        if c not in maps["pos"]:
            lines.append(f"| {c} | {pos0[i] @ pos0[ni]:.3f} | V0 fallback | | | | |")
            continue
        p2 = F.normalize(t[maps["pos"][c]].mean(0), dim=-1)
        sims = (pos0 @ p2).numpy()
        near = [classes[j] for j in np.argsort(-sims) if j != i][:5]
        r = {"v0_cos_normal": float(pos0[i] @ pos0[ni]), "v2_cos_normal": float(p2 @ pos0[ni]),
             "cos_v2_v0": float(p2 @ pos0[i]), "v0_pos_neg": float(pos0[i] @ neg0[i]),
             "v2_pos_neg": float(p2 @ neg0[i]), "v2_nearest": [(n, round(float(sims[classes.index(n)]), 3)) for n in near],
             "within_v2_mean_cos": float((F.normalize(t[maps["pos"][c]], dim=-1) @ F.normalize(t[maps["pos"][c]], dim=-1).T).mean())}
        res[c] = r
        lines.append(f"| {c} | {r['v0_cos_normal']:.3f} | {r['v2_cos_normal']:.3f} | {r['cos_v2_v0']:.3f} | "
                     f"{r['v0_pos_neg']:.3f} | {r['v2_pos_neg']:.3f} | "
                     + ", ".join(f"{n} {s}" for n, s in r["v2_nearest"]) + " |")
    md = "# V2 prompts: text space (label-free, global branch)\n\n" + "\n".join(lines) + "\n"
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, "v2_text_space.md"), "w").write(md)
    json.dump(res, open(os.path.join(out_dir, "v2_text_space.json"), "w"), indent=1)
    print(md)


# ---------------------------------------------------------------- main
def main():
    ap = base_argparser("V2 predict (external-report prompts for unseen classes)")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--lora_scale", type=float, default=None)
    ap.add_argument("--branch", default=None, choices=["both", "global", "fusion"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--v0_parquet", default=None, help="predict.py output of the SAME checkpoint/scale/branch")
    ap.add_argument("--diag_only", action="store_true")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    rank, world, local = dist_init()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    amp_dtype, _ = resolve_precision(cfg.train.precision, device)
    out_dir = args.out_dir or os.path.join(run_dir(cfg), "predictions")
    os.makedirs(out_dir, exist_ok=True)
    log = get_logger(log_file=os.path.join(out_dir, "predict_v2.log"), rank=rank)
    ckpt = resolve_ckpt(cfg, args.ckpt)
    s = cfg.eval.lora_scale if args.lora_scale is None else args.lora_scale
    br = args.branch or cfg.eval.branch
    prompts, manifest = load_frozen_prompts(args.prompts, log)
    model, bank, sd = load_model(cfg, ckpt, device, log)
    log.info(f"checkpoint {ckpt} | split {args.split} | lora_scale {s} | branch {br} | scoring {model.scoring}")
    if args.diag_only:
        if rank == 0:
            diag(model, bank, prompts, device, log, args.out_dir or os.path.join(run_dir(cfg), "v2_diag"))
        return
    assert args.split == "test" or not args.v0_parquet

    classes = list(bank.classes)
    v0_classes = [c for c in classes if c in UNSEEN_CLASSES] if args.v0_parquet else classes
    pairs = list(cfg.eval.templates)
    tb, maps = build_bank(bank, v0_classes, pairs, prompts, device, log)
    tb = {k: v.to(device) for k, v in tb.items()}

    idx_csv, h5 = h5_paths(cfg, args.split)
    ds = H5Dataset(idx_csv, h5, None, EvalTransform(model_input_size(cfg), cfg.image_encoder.minmax_rescale),
                   max_samples=cfg.eval.val_max_samples if args.split == "val" else None, seed=12345)
    shard = contiguous_shard_indices(len(ds), rank, world)
    loader = DataLoader(Subset(ds, shard), batch_size=cfg.eval.batch_size, shuffle=False,
                        num_workers=cfg.eval.num_workers, pin_memory=device.type == "cuda")
    model.eval()
    acc = {"ids": [], "g0": [], "f0": [], "g2": [], "f2": []}
    with torch.no_grad(), lora_scale_ctx(model.image_encoder.vit, s):
        with autocast_ctx(device, amp_dtype):
            txt = model.encode_text(tb)
        for bi, (x, _, i) in enumerate(loader):
            with autocast_ctx(device, amp_dtype):
                img = model.encode_image(x.to(device, non_blocking=True))
                g, f = model.raw_scores(img, txt, tb)
            for key, sc in (("g", g), ("f", f)):
                if sc is None:
                    continue
                v0, v2 = reduce_scores(model, sc.float(), maps)
                acc[key + "0"].append(v0.cpu().numpy())
                acc[key + "2"].append(np.stack([v2[c].cpu().numpy() for c in maps["v2_classes"]], 1)
                                      if maps["v2_classes"] else np.zeros((len(i), 0), np.float32))
            acc["ids"].append(i.numpy())
            if rank == 0 and (bi + 1) % 200 == 0:
                log.info(f"  [v2 {args.split}] {(bi + 1) * cfg.eval.batch_size:,}/{len(shard):,}")
    local_ = {k: (np.concatenate(v) if v else None) for k, v in acc.items()}
    parts = all_gather_objects(local_)
    if rank != 0:
        return
    ids = np.concatenate([p["ids"] for p in parts])
    order = np.argsort(ids)
    assert (ids[order] == np.arange(len(ds))).all(), "inference lost/duplicated samples"
    cat = {k: (None if parts[0][k] is None else np.concatenate([p[k] for p in parts])[order]) for k in acc if k != "ids"}
    logit0 = model.combine(cat["g0"], cat["f0"], br)                     # [N, C0]
    logit2 = model.combine(cat["g2"], cat["f2"], br)                     # [N, n_v2]
    meta = ds.df[["dicom_id", "subject_id", "study_id"]].reset_index(drop=True)
    p0 = pd.DataFrame(sigmoid(logit0).astype(np.float64), columns=v0_classes)

    if args.v0_parquet:
        ref = pd.read_parquet(args.v0_parquet)
        ref["dicom_id"] = ref["dicom_id"].astype(str)
        ref = ref.set_index("dicom_id").loc[meta["dicom_id"].astype(str)].reset_index()
        diff = float(np.abs(ref[v0_classes].to_numpy() - p0.to_numpy()).max())
        log.info(f"V0 unseen columns vs {os.path.basename(args.v0_parquet)}: max |diff| {diff:.2e}")
        assert diff < 5e-4, "V0 scores differ from the given predict.py output: wrong checkpoint/scale/branch?"
        base = ref[["dicom_id", "subject_id", "study_id"] + [c for c in classes]].copy()
    else:
        base = pd.concat([meta, p0], axis=1)[["dicom_id", "subject_id", "study_id"] + classes]
    v2 = base.copy()
    for j, c in enumerate(maps["v2_classes"]):
        v2[c] = sigmoid(logit2[:, j]).astype(np.float64)
    ep = os.path.basename(ckpt).split("_")[0]
    name = f"{args.split}_{ep}_s{s}_{br}_v2{('_' + args.tag) if args.tag else ''}"
    pq = os.path.join(out_dir, name + ".parquet")
    v2.to_parquet(pq, index=False)
    if not args.v0_parquet:
        base.to_parquet(os.path.join(out_dir, name.replace("_v2", "_v0check") + ".parquet"), index=False)
    save_json({"ckpt": ckpt, "split": args.split, "lora_scale": s, "branch": br, "n": len(v2),
               "prompts": args.prompts, "prompts_sha256": manifest["prompts_sha256"],
               "rules_sha256": manifest["rules_sha256"], "frozen_at": manifest["frozen_at"],
               "v2_classes": maps["v2_classes"], "v0_fallback": [c for c in UNSEEN_CLASSES if c not in maps["v2_classes"]],
               "v0_parquet": args.v0_parquet}, os.path.join(out_dir, name + ".json"))
    log.info(f"wrote {pq} ({len(v2):,} rows) | V2 classes {maps['v2_classes']}")


if __name__ == "__main__":
    main()
