"""Shared inference: image encoder once per batch, all prompts scored, template ensembling."""
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from common.utils import all_gather_objects, autocast_ctx, contiguous_shard_indices
from models.lora import lora_scale_ctx


@torch.no_grad()
def run_inference(model, dataset, bank, classes, pairs, device, amp_dtype, batch_size=32, num_workers=4,
                  lora_scale=None, rank=0, world=1, log=None, desc="infer", pn=False):
    """Returns dict with dg, df ([N, C] float32 or None), in dataset order, plus model scalars.
    pn=True (v6) also returns gp, gn, fp, fn: per-class template-mean positive / negative prompt scores."""
    model.eval()
    idx = bank.index(classes, pairs)
    C, K = len(classes), len(pairs)
    tb = bank.gather(idx, device)
    ctx = lora_scale_ctx(model.image_encoder.vit, lora_scale) if lora_scale is not None else nullcontext()
    shard = contiguous_shard_indices(len(dataset), rank, world)
    loader = DataLoader(Subset(dataset, shard), batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda", drop_last=False)
    dgs, dfs, ids = [], [], []
    PN = {k: [] for k in ("gp", "gn", "fp", "fn")}
    t0 = time.time()
    with ctx:
        with autocast_ctx(device, amp_dtype):
            txt = model.encode_text(tb)
        for bi, (x, _, i) in enumerate(loader):
            with autocast_ctx(device, amp_dtype):
                if pn:
                    c = model.components_pn(x.to(device, non_blocking=True), txt, tb, C, K)
                    for k in PN:
                        if c[k] is not None:
                            PN[k].append(c[k].float().cpu().numpy())
                    dg = c["gp"] - c["gn"] if c["gp"] is not None else None
                    df = c["fp"] - c["fn"] if c["fp"] is not None else None
                    if model.scoring != "diff":
                        dg = c["gp"] if c["gp"] is not None else None
                        df = c["fp"] if c["fp"] is not None else None
                else:
                    dg, df = model.components(x.to(device, non_blocking=True), txt, tb, C, K)
            if dg is not None:
                dgs.append(dg.float().cpu().numpy())
            if df is not None:
                dfs.append(df.float().cpu().numpy())
            ids.append(i.numpy())
            if log and rank == 0 and (bi + 1) % 200 == 0:
                done = (bi + 1) * batch_size
                log.info(f"  [{desc}] {done:,}/{len(shard):,} ({done / (time.time() - t0):.1f} img/s)")
    local = {"ids": np.concatenate(ids) if ids else np.zeros(0, int),
             "dg": np.concatenate(dgs) if dgs else None, "df": np.concatenate(dfs) if dfs else None}
    for k, v in PN.items():
        local[k] = np.concatenate(v) if v else None
    parts = all_gather_objects(local)
    ids = np.concatenate([p["ids"] for p in parts])
    order = np.argsort(ids)
    assert (ids[order] == np.arange(len(dataset))).all(), "inference lost/duplicated samples"
    out = {}
    for k in ("dg", "df") + (("gp", "gn", "fp", "fn") if pn else ()):
        out[k] = None if parts[0][k] is None else np.concatenate([p[k] for p in parts])[order].astype(np.float32)
    out.update({"tau": model.tau().item(), "lam": model.lam.item(), "bias": model.bias.item(),
                "classes": list(classes), "pairs": list(pairs)})
    return out


def logits_for(model, comp, branch):
    return model.combine(comp["dg"], comp["df"], branch)


def available_branches(model):
    br = []
    if model.use_global and model.use_fusion:
        br.append("both")
    if model.use_global:
        br.append("global")
    if model.use_fusion:
        br.append("fusion")
    return br
