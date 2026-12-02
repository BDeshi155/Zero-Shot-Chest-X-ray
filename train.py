"""Training (Section 6): Stage 1 head warm-up (frozen backbone) -> Stage 2 joint (LoRA), EMA,
per-epoch val-seen evaluation (R3), resumable across Kaggle sessions, optional DDP (torchrun).

  python train.py --config configs/base.yaml
  torchrun --nproc_per_node=2 train.py --config configs/kaggle_t4x2.yaml
  python train.py --config configs/proxy_P1.yaml --opts loss.gamma_neg=2
  python train.py --config ... --opts sanity.overfit_n=512          # sanity 8
  python train.py --config ... --opts train.benchmark_steps=20      # speed / memory estimate
"""
import gc
import glob
import json
import math
import os
import shutil
import time
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from common.config import base_argparser, dump_config, load_config
from common.inference import available_branches, run_inference
from common.metrics import point_summary
from common.setup import class_setup, h5_paths, load_stats, model_input_size, run_dir
from common.utils import (Timer, autocast_ctx, barrier, broadcast_object, dist_init, get_logger, is_dist,
                          make_grad_scaler, resolve_precision, save_json, seed_everything, torch_load)
from data.dataset import EvalTransform, H5Dataset, ResumableSampler, TrainAugment, worker_init_fn
from data.prompts import TextBank, training_prompt_index
from data.report_captions import FrozenSentenceEncoder, ReportCaptions, id_num, siglip_loss
from common.protocol import ProtocolViolation, read_csv_guarded
from losses.asl import build_cls_loss, positive_weights
from losses.distill import feature_distill
from models.zs_model import ZeroShotModel


# =============================================================================================== resume guard
_FP_SECTIONS = ("model", "image_encoder", "text", "loss", "proxy", "augment", "report")
_FP_IGNORE_REPORT = ("report.captions_path",)      # same file may be mounted at different paths
_FP_IGNORE = ("image_encoder.grad_checkpointing", "model.fusion.grad_checkpointing",
              "model.fusion.prompt_chunk", "model.fusion.prompt_chunk_eval") + _FP_IGNORE_REPORT


def _flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def config_fingerprint(cfg):
    """Settings that define WHAT is being trained. A resume with different values would silently
    mix two experiments, so try_resume refuses it (batch size, epochs, paths may change freely)."""
    fp = {k: v for sec in _FP_SECTIONS for k, v in _flatten(cfg.get(sec), sec + ".").items()
          if not any(k.startswith(ig) for ig in _FP_IGNORE)}
    fp["train.templates_train"] = list(cfg.train.templates_train)
    # v1.5 keys only count when switched on, so runs made before v1.5 keep their fingerprint
    if not (cfg.get("report") or {}).get("enabled", False):
        fp = {k: v for k, v in fp.items() if not k.startswith("report.")}
    if not cfg.image_encoder.get("lora_in_stage1", False):
        fp.pop("image_encoder.lora_in_stage1", None)
    init = cfg.train.get("init_from")
    if init:                                     # basename only: the same file moves between working/input
        fp["train.init_from"] = os.path.basename(str(init))
        fp["train.stage1"] = dict(cfg.train.stage1)
        fp["train.stage2.epochs"] = cfg.train.stage2.epochs
    fp["experiment.seed"] = cfg.experiment.seed
    views = (cfg.get("data") or {}).get("views", "frontal")
    if views != "frontal":                       # only added when non-default -> old frontal fingerprints unchanged
        fp["data.views"] = views
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in fp.items()}


# =============================================================================================== EMA
class EMA:
    def __init__(self, model, decay, warmup=True):
        self.decay, self.warmup = decay, warmup
        self.names = model.trainable_names()
        params = dict(model.named_parameters())
        self.shadow = {n: params[n].detach().float().clone() for n in self.names}
        self.n_updates = 0

    @torch.no_grad()
    def update(self, model):
        self.n_updates += 1
        d = self.decay
        if self.warmup:
            d = min(d, (1 + self.n_updates) / (10 + self.n_updates))
        params = dict(model.named_parameters())
        for n in self.names:
            self.shadow[n].mul_(d).add_(params[n].detach().float(), alpha=1 - d)

    @contextmanager
    def swapped(self, model):
        params = dict(model.named_parameters())
        backup = {n: params[n].detach().clone() for n in self.names}
        with torch.no_grad():
            for n in self.names:
                params[n].copy_(self.shadow[n].to(params[n].dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for n in self.names:
                    params[n].copy_(backup[n])

    def state_dict(self):
        return {"shadow": {k: v.cpu() for k, v in self.shadow.items()}, "n_updates": self.n_updates}

    def load_state_dict(self, sd, device):
        self.shadow = {k: v.to(device) for k, v in sd["shadow"].items()}
        self.n_updates = sd["n_updates"]


# =============================================================================================== optim
def make_optimizer(model, stage, cfg):
    tc = cfg.train
    roles = model.param_groups_by_role()
    no_wd_names = ("query",)

    def split(named, lr, wd=tc.weight_decay):
        dec = [p for n, p in named if p.ndim >= 2 and not any(k in n for k in no_wd_names)]
        nod = [p for n, p in named if not (p.ndim >= 2 and not any(k in n for k in no_wd_names))]
        g = []
        if dec:
            g.append({"params": dec, "lr": lr, "base_lr": lr, "weight_decay": wd})
        if nod:
            g.append({"params": nod, "lr": lr, "base_lr": lr, "weight_decay": 0.0})
        return g

    for n, p in roles["head"] + roles["scalar"]:
        p.requires_grad_(True)
    for n, p in roles["text_ft"]:
        p.requires_grad_(stage >= 2)
    if stage == 1:
        groups = split(roles["head"], tc.stage1.lr) + split(roles["scalar"], tc.stage1.lr, 0.0)
    else:
        s2 = tc.stage2
        groups = (split(roles["lora"] + (roles["norm"] if cfg.image_encoder.train_final_norm else []), s2.lr_lora)
                  + split(roles["head"], s2.lr_head) + split(roles["scalar"], s2.lr_scalar, 0.0)
                  + split(roles["text_ft"], cfg.text.finetune_lr))
    for g in groups:
        for p in g["params"]:
            assert p.requires_grad, "optimizer received a frozen parameter"
    return torch.optim.AdamW(groups, betas=tuple(tc.betas))


def lr_factor(step, warmup, total, min_ratio):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


def set_lr(opt, f):
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * f


# =============================================================================================== trainer
class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.rank, self.world, self.local_rank = dist_init()
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        self.out = run_dir(cfg)
        os.makedirs(self.out, exist_ok=True)
        self.log = get_logger(log_file=os.path.join(self.out, "train.log"), rank=self.rank)
        seed_everything(cfg.experiment.seed + self.rank)
        self.timer = Timer()
        self.amp_dtype, use_scaler = resolve_precision(cfg.train.precision, self.device)
        self.scaler = make_grad_scaler(use_scaler)
        log = self.log
        log.info(f"run dir {self.out} | world={self.world} device={self.device} amp={self.amp_dtype}")
        if self.rank == 0:
            dump_config(cfg, os.path.join(self.out, "config.yaml"))

        # ------------------------------------------------ classes / protocol
        self.stats = load_stats(cfg)
        cs = class_setup(cfg, self.stats)
        self.train_classes, self.hidden = cs["train_classes"], cs["hidden"]
        self.val_classes, self.val_groups = cs["val_classes"], cs["val_groups"]
        self.h_pairs = (("seen", "unseen"),) if cfg.proxy.enabled else ()
        log.info(f"mode={'PROXY ' + cfg.proxy.fold if cfg.proxy.enabled else 'MAIN'} | train classes={len(self.train_classes)}"
                 f" | hidden={self.hidden} | val classes={len(self.val_classes)}")

        # ------------------------------------------------ text
        online = int(cfg.text.finetune_last_n or 0) > 0
        self.bank = TextBank(cfg.paths.text_cache, keep_hidden=not online)
        assert set(self.val_classes) <= set(self.bank.classes)
        self.pairs_train = list(cfg.train.templates_train)
        self.train_idx = training_prompt_index(self.bank, self.train_classes, self.pairs_train, self.hidden)  # R1
        self.tb_pairs = {p: self.bank.gather(self.train_idx[:, [k], :], self.device)
                         for k, p in enumerate(self.pairs_train)}
        ex = self.bank.texts(self.train_idx[:2, :2, :])
        log.info(f"R1 ok: {self.train_idx.numel()} training prompts, blacklist-free. e.g. {ex}")

        # ------------------------------------------------ model
        self.model = ZeroShotModel(cfg, self.bank.hidden_dim, self.bank.n_layers, log).to(self.device)
        self.model.check_r2([len(self.train_classes), len(self.val_classes)])
        log.info("R2 ok: no parameter/buffer has a class-count dimension")
        n_tr = sum(p.numel() for _, p in sum(self.model.param_groups_by_role().values(), []))
        log.info(f"params: total={sum(p.numel() for p in self.model.parameters()) / 1e6:.1f}M "
                 f"potentially-trainable={n_tr / 1e6:.2f}M")
        init = cfg.train.get("init_from")
        if init:
            sd0 = torch_load(init)
            assert sd0.get("train_classes", self.train_classes) == self.train_classes, \
                "init checkpoint was trained on different classes"
            new = self.model.init_from_state_dict(sd0["state"] if "state" in sd0 else sd0)
            log.info(f"warm start from {init} (epoch {sd0.get('global_epoch')}); new parameters: {new}")
        self.ema = EMA(self.model, cfg.train.ema.decay, cfg.train.ema.warmup)

        # ------------------------------------------------ loss
        pw = None
        if cfg.loss.pos_weight.enabled:
            n_pos = [self.stats["n_pos"][c] for c in self.train_classes]
            pw = positive_weights(n_pos, self.stats["n_train_frontal"], cfg.loss.pos_weight.min,
                                  cfg.loss.pos_weight.max)
            log.info("positive weights: " + ", ".join(f"{c}={w:.2f}" for c, w in zip(self.train_classes, pw)))
        self.crit = build_cls_loss(cfg.loss, pw).to(self.device)

        # ------------------------------------------------ data
        size = model_input_size(cfg)
        self.input_size = size
        idx_csv, h5 = h5_paths(cfg, "train")
        self.train_ds = H5Dataset(idx_csv, h5, self.train_classes, TrainAugment(size, cfg.augment,
                                  cfg.image_encoder.minmax_rescale), subsample_frac=cfg.train.subsample_frac,
                                  seed=cfg.experiment.seed)
        vidx, vh5 = h5_paths(cfg, "val")
        self.val_ds = H5Dataset(vidx, vh5, self.val_classes, EvalTransform(size, cfg.image_encoder.minmax_rescale),
                                max_samples=cfg.eval.val_max_samples, seed=12345)
        log.info(f"train images={len(self.train_ds):,} (failed decode {self.train_ds.n_failed}) | "
                 f"val images={len(self.val_ds):,} | input {size}px")
        self.sampler = ResumableSampler(len(self.train_ds), True, cfg.experiment.seed, self.rank, self.world)

        # ------------------------------------------------ v1.5 report sentences
        self.captions = self.sent_enc = None
        rc = cfg.get("report") or {}
        if rc.get("enabled", False):
            extra_rx = None
            if cfg.proxy.enabled:
                # v6: allowed only with a caption file built for THIS fold (proxy-hidden words scrubbed),
                # re-checked here sentence by sentence with the same regex.
                from common.constants import proxy_hidden_regex
                man_p = os.path.join(os.path.dirname(rc["captions_path"]), "manifest.json")
                man = json.load(open(man_p)) if os.path.exists(man_p) else {}
                if man.get("proxy_fold") != cfg.proxy.fold:
                    raise ProtocolViolation(
                        f"[ZERO-SHOT PROTOCOL VIOLATION] proxy fold {cfg.proxy.fold} with report captions that were not "
                        f"scrubbed for it ({man_p}: proxy_fold={man.get('proxy_fold')!r})")
                extra_rx = proxy_hidden_regex(cfg.proxy.fold)
            forbidden = set()
            for sp in ("val", "test"):
                f = os.path.join(cfg.paths.splits_dir, f"{sp}_frontal.csv")
                forbidden |= set(read_csv_guarded(f, usecols=["study_id"])["study_id"].map(id_num))
            self.captions = ReportCaptions(rc["captions_path"], forbidden, log,
                                           max_drop_frac=float(rc.get("max_r1_drop_frac", 0.01)),
                                           dump_dir=self.out if self.rank == 0 else None, extra_rx=extra_rx)
            cov = self.captions.coverage(self.train_ds.df["study_id"].to_numpy())
            log.info(f"report captions cover {cov:.1%} of train images (the rest: classification loss only)")
            assert cov > 0.5, f"only {cov:.1%} of train images have a caption: study ids do not match?"
            self.sent_enc = FrozenSentenceEncoder(cfg.text.model_name, self.bank.n_layers, rc.get("max_length", 48),
                                                  self.device, log)
            assert self.sent_enc.model.config.hidden_size == self.bank.hidden_dim

        # ------------------------------------------------ state
        self.state = {"stage": 1, "epoch_in_stage": 0, "step_in_epoch": 0, "global_step": 0,
                      "global_epoch": 0, "history": [], "best": None, "stale_epochs": 0,
                      "early_stopped": False}
        self.n_nonfinite = 0          # micro-batches with a non-finite loss (this rank)
        self.n_bad_steps = 0          # optimizer steps skipped because the grad norm was non-finite
        self.opt = None
        self.opt_state_to_load = None

    # ------------------------------------------------------------------------------------ utils
    def micro_per_epoch(self):
        return len(self.sampler._indices()) // self.cfg.train.batch_size

    def steps_per_epoch(self):
        return self.micro_per_epoch() // self.cfg.train.grad_accum

    def stage_cfg(self, stage):
        return self.cfg.train.stage1 if stage == 1 else self.cfg.train.stage2

    def warmup_steps(self, stage):
        if stage == 1:
            return int(round(self.cfg.train.stage1.warmup_frac_epoch * self.steps_per_epoch()))
        return int(self.cfg.train.stage2.warmup_steps)

    def ckpt_path(self, name):
        return os.path.join(self.out, name)

    def save_last(self):
        if self.rank != 0:
            return
        sd = {"model": self.model.trainable_state_dict(), "ema": self.ema.state_dict(),
              "opt": self.opt.state_dict() if self.opt is not None else None,
              "scaler": self.scaler.state_dict(), "state": self.state,
              "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state()},
              "train_classes": self.train_classes, "fingerprint": config_fingerprint(self.cfg)}
        tmp = self.ckpt_path("last.pt.tmp")
        torch.save(sd, tmp)
        os.replace(tmp, self.ckpt_path("last.pt"))

    def try_resume(self):
        r = self.cfg.train.resume_from
        if not r:
            return False
        path = self.ckpt_path("last.pt") if r == "auto" else r
        if not os.path.exists(path):
            if r != "auto":
                raise FileNotFoundError(path)
            return False
        src_dir = os.path.dirname(os.path.abspath(path))
        if self.rank == 0 and src_dir != os.path.abspath(self.out):   # e.g. /kaggle/input/... -> working
            for f in (glob.glob(os.path.join(src_dir, "ep*_ema.pt")) + glob.glob(os.path.join(src_dir, "best_ema.pt"))
                      + glob.glob(os.path.join(src_dir, "*.json"))):
                dst = os.path.join(self.out, os.path.basename(f))
                if not os.path.exists(dst):
                    shutil.copy2(f, dst)
        barrier()
        sd = torch_load(path)
        assert sd["train_classes"] == self.train_classes, "resume checkpoint has different training classes"
        fp_old, fp_new = sd.get("fingerprint"), config_fingerprint(self.cfg)
        if fp_old is not None and fp_old != fp_new:
            diff = sorted(k for k in set(fp_old) | set(fp_new) if fp_old.get(k) != fp_new.get(k))
            raise RuntimeError(
                f"{path} was trained with a different configuration ({', '.join(diff[:8])}). "
                f"Refusing to resume. Use a new experiment.name, or delete {self.out} to start over.")
        self.model.load_trainable_state_dict(sd["model"])
        self.ema.load_state_dict(sd["ema"], self.device)
        self.scaler.load_state_dict(sd["scaler"])
        self.state = sd["state"]
        self.state.setdefault("stale_epochs", 0)
        self.state.setdefault("early_stopped", False)
        self.opt_state_to_load = sd["opt"]
        self.log.info(f"RESUMED from {path}: stage={self.state['stage']} epoch_in_stage={self.state['epoch_in_stage']} "
                      f"step_in_epoch={self.state['step_in_epoch']} global_step={self.state['global_step']}")
        return True

    # ------------------------------------------------------------------------------------ eval
    def evaluate(self, tag, max_samples=None, lora_scale=None):
        m = self.model
        ds = self.val_ds
        if max_samples:
            idx_csv, h5 = h5_paths(self.cfg, "val")
            ds = H5Dataset(idx_csv, h5, self.val_classes, EvalTransform(self.input_size, self.cfg.image_encoder.minmax_rescale),
                           max_samples=max_samples, seed=12345)
        comp = run_inference(m, ds, self.bank, self.val_classes, list(self.cfg.eval.templates), self.device,
                             self.amp_dtype, self.cfg.eval.batch_size, self.cfg.eval.num_workers,
                             lora_scale=lora_scale, rank=self.rank, world=self.world, log=self.log, desc=tag)
        Y = ds.labels.numpy()
        res = {}
        for br in available_branches(m):
            S = m.combine(comp["dg"], comp["df"], br)
            _, sm = point_summary(Y, S, self.val_classes, self.val_groups, self.h_pairs)
            res[br] = sm
        res["prevalence_seen"] = float(Y[:, [self.val_classes.index(c) for c in self.val_groups["seen"]]].mean(0).mean())
        return res

    # ------------------------------------------------------------------------------------ step
    def forward_loss(self, net, x, y, stage, studies=None):
        cfg = self.cfg
        pair = self.pairs_train[int(torch.randint(len(self.pairs_train), (1,)))]
        tb = self.tb_pairs[pair]
        beta = float(cfg.loss.distill_beta) if stage >= 2 else 0.0
        rtb = None
        if self.captions is not None and studies is not None:
            rng = np.random.default_rng([int(cfg.experiment.seed), self.rank, self.state["global_step"],
                                         int(torch.randint(1 << 30, (1,)))])
            rtexts, M, valid = self.captions.sample(studies, rng)
            rtb = self.sent_enc(rtexts)
        with autocast_ctx(self.device, self.amp_dtype):
            out = net(x, tb, len(self.train_classes), 1, with_teacher=beta > 0, rtb=rtb)
        loss = self.crit(out["z"], y)
        parts = {"cls": float(loss.detach())}
        if rtb is not None:
            rc = cfg.report
            for key, w in (("rep_g", float(rc.get("w_global", 0.5))), ("rep_f", float(rc.get("w_fusion", 0.5)))):
                if key in out and w > 0:
                    lr_ = siglip_loss(out[key], M, valid)
                    loss = loss + w * lr_
                    parts[key] = float(lr_.detach())
        ds = float(cfg.loss.deep_supervision)
        if ds > 0 and out["zg"] is not None and out["zf"] is not None:
            lg = self.crit(out["zg"] + out["b"], y)
            lf = self.crit(out["zf"] + out["b"], y)
            loss = loss + ds * (lg + lf)
            parts.update({"g": float(lg.detach()), "f": float(lf.detach())})
        if beta > 0:
            kd = feature_distill(out["s_cls"], out["s_P"], out["t_cls"], out["t_P"])
            loss = loss + beta * kd
            parts["kd"] = float(kd.detach())
        return loss, parts

    # ------------------------------------------------------------------------------------ main loop
    def train(self):
        cfg, log = self.cfg, self.log
        # benchmark / sanity 8 start from the pretrained backbone + fresh heads: never resume them
        if cfg.train.benchmark_steps:
            return self.benchmark(int(cfg.train.benchmark_steps))
        if cfg.sanity.overfit_n:
            return self.overfit_test()
        resumed = self.try_resume()
        if not resumed and cfg.sanity.random_eval and self.state["global_step"] == 0:
            self.model.set_stage(1)
            r = self.evaluate("sanity9", max_samples=cfg.sanity.random_eval_samples)
            if cfg.train.get("init_from"):
                log.info(f"[warm start] init checkpoint on {cfg.sanity.random_eval_samples} val images: mAP_seen="
                         f"{r[available_branches(self.model)[0]]['mAP_seen']:.4f} (reference for the epochs below)")
            else:
                log.info(f"[sanity 9] untrained heads: val mAP_seen={r[available_branches(self.model)[0]]['mAP_seen']:.4f} "
                         f"vs mean prevalence={r['prevalence_seen']:.4f} (should be close)")
        stop = early = False
        for stage in (1, 2):
            if stage < self.state["stage"]:
                continue
            n_ep = int(self.stage_cfg(stage).epochs)
            if n_ep == 0:
                self.state.update({"stage": stage + 1, "epoch_in_stage": 0, "step_in_epoch": 0})
                continue
            self.model.set_stage(stage)
            self.opt = make_optimizer(self.model, stage, cfg)
            if self.opt_state_to_load is not None and self.state["stage"] == stage:
                self.opt.load_state_dict(self.opt_state_to_load)
                self.opt_state_to_load = None
            net = DDP(self.model, device_ids=[self.local_rank] if self.device.type == "cuda" else None) \
                if is_dist() else self.model
            spe = self.steps_per_epoch()
            total = n_ep * spe
            warm = self.warmup_steps(stage)
            log.info(f"=== STAGE {stage}: {n_ep} epochs x {spe} steps (batch {cfg.train.batch_size} x accum "
                     f"{cfg.train.grad_accum} x world {self.world}), warmup {warm} ===")
            for ep in range(self.state["epoch_in_stage"], n_ep):
                stop = self.train_epoch(net, stage, ep, spe, total, warm)
                if stop:
                    break
                early = self.end_of_epoch(stage, ep)
                if early:
                    break
            if stop or early:
                break
            self.state.update({"stage": stage + 1, "epoch_in_stage": 0, "step_in_epoch": 0})
            self.opt = None                     # next stage builds its own optimizer (different groups)
            self.save_last()
            del net                             # drop this stage's DDP wrapper (and its grad hooks)
            gc.collect()
        if early:
            # mark the run finished so that re-launching the same command does NOT resume past the stop
            self.state.update({"stage": 3, "epoch_in_stage": 0, "step_in_epoch": 0})
            self.opt = None
            self.save_last()
        if stop and not early:
            log.info("time budget reached -> saved last.pt. Re-run the same command (resume_from=auto, or point "
                     "train.resume_from at last.pt inside a Kaggle dataset) to continue.")
            if self.rank == 0:
                save_json({"status": "incomplete", "state": self.state}, self.ckpt_path("status.json"))
            return "incomplete"
        self.finalize()
        return "complete"

    def train_epoch(self, net, stage, ep, spe, total, warm):
        cfg, log = self.cfg, self.log
        accum, bs = cfg.train.grad_accum, cfg.train.batch_size
        start_step = self.state["step_in_epoch"]
        self.sampler.set_epoch(stage * 1000 + ep, start=start_step * accum * bs)
        loader = DataLoader(self.train_ds, batch_size=bs, sampler=self.sampler, drop_last=True,
                            num_workers=cfg.train.num_workers, pin_memory=self.device.type == "cuda",
                            worker_init_fn=worker_init_fn, persistent_workers=False)
        self.model.train()
        n_micro_needed = (spe - start_step) * accum
        run = {"loss": 0.0, "n": 0}
        t0 = time.time()
        step = start_step
        st_all = self.train_ds.df["study_id"].to_numpy()
        for mi, (x, y, bi) in enumerate(loader):
            if mi >= n_micro_needed:
                break
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            last_micro = (mi + 1) % accum == 0
            sync = nullcontext() if (last_micro or not is_dist()) else net.no_sync()
            with sync:
                loss, parts = self.forward_loss(net, x, y, stage, studies=st_all[bi.numpy()])
                bad = not torch.isfinite(loss)
                if bad:
                    # fp16 overflow: do NOT kill the session. The backward still runs (all ranks must
                    # execute the same collectives), the step is skipped below.
                    self.n_nonfinite += 1
                    if self.n_nonfinite <= 20 or self.n_nonfinite % 100 == 0:
                        log.warning(f"non-finite loss #{self.n_nonfinite} at step {self.state['global_step']}"
                                    f" {parts} -> micro-batch skipped")
                    loss = loss * 0.0
                self.scaler.scale(loss / accum).backward()
            if not bad:
                run["loss"] += float(loss.detach())
                run["n"] += 1
            if not last_micro:
                continue
            set_lr(self.opt, lr_factor(ep * spe + step, warm, total, cfg.train.min_lr_ratio))
            self.scaler.unscale_(self.opt)
            params = [p for g in self.opt.param_groups for p in g["params"]]
            gn = torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
            good = bool(torch.isfinite(gn))
            if good or self.scaler.is_enabled():   # GradScaler skips the step itself when it saw inf
                self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)
            if good:
                self.ema.update(self.model)
            else:
                # grads are all-reduced, so every rank sees the same non-finite norm -> same decision
                self.n_bad_steps += 1
                if self.n_bad_steps > int(cfg.train.get("max_nonfinite", 200)):
                    raise FloatingPointError(f"{self.n_bad_steps} skipped optimizer steps (non-finite grads); "
                                             f"precision/lr is wrong")
            step += 1
            self.state["step_in_epoch"] = step
            self.state["global_step"] += 1
            gs = self.state["global_step"]
            if gs % cfg.train.log_every == 0:
                el = time.time() - t0
                ips = max(run["n"], 1) * bs * self.world / max(el, 1e-6)
                log.info(f"s{stage} ep{ep + 1} step {step}/{spe} | loss {run['loss'] / max(run['n'], 1):.4f} "
                         f"{ {k: round(v, 4) for k, v in parts.items()} } | gnorm {float(gn):.2f} | "
                         f"lr {self.opt.param_groups[0]['lr']:.2e} | tau {self.model.tau().item():.2f} "
                         f"lam {self.model.lam.item():.3f} b {self.model.bias.item():.3f} | {ips:.1f} img/s | "
                         f"eta epoch {(spe - step) * accum * bs * self.world / max(ips, 1e-6) / 60:.1f} min")
                run = {"loss": 0.0, "n": 0}
                t0 = time.time()
            if gs % cfg.train.save_every_steps == 0:
                self.save_last()
            over = self.timer.elapsed_h() > float(cfg.train.max_runtime_hours)
            if broadcast_object(over):
                self.save_last()
                return True
        return False

    def end_of_epoch(self, stage, ep):
        cfg, log = self.cfg, self.log
        self.state["global_epoch"] += 1
        ge = self.state["global_epoch"]
        self.state["epoch_in_stage"] = ep + 1
        self.state["step_in_epoch"] = 0
        extra = {}
        with self.ema.swapped(self.model):
            res = self.evaluate(f"val ep{ge}", lora_scale=float(cfg.eval.lora_scale))
            if stage >= 2:      # post-hoc WiSE-FT scales, evaluated now so no per-epoch checkpoint is needed
                for s_ in cfg.eval.get("extra_lora_scales") or []:
                    extra[str(float(s_))] = self.evaluate(f"val ep{ge} s={s_}", lora_scale=float(s_))
            ema_state = {n: v.detach().cpu().clone() for n, v in self.ema.shadow.items()}
        sel_branch = cfg.eval.branch if cfg.eval.branch in res else available_branches(self.model)[0]
        es = cfg.train.get("early_stop") or {}
        # R3: in a MAIN run the only legal selection signal is val-seen mAP. In a PROXY run the
        # "unseen" group is the proxy-hidden set (5 seen classes), so H is legal there too.
        metric_key = str(es.get("metric", "val_seen_map"))
        if metric_key == "proxy_H":
            assert cfg.proxy.enabled, "early_stop.metric=proxy_H is only allowed in proxy runs (R3)"
            metric = res[sel_branch]["H_mAP_seen_unseen"]
        else:
            metric = res[sel_branch]["mAP_seen"]
        rec = {"global_epoch": ge, "stage": stage, "epoch_in_stage": ep + 1, "global_step": self.state["global_step"],
               "val": res, "val_lora_scale": float(cfg.eval.lora_scale), "val_extra_scales": extra,
               "select_metric": metric, "select_metric_name": metric_key, "tau": self.model.tau().item(), "lam": self.model.lam.item(),
               "bias": self.model.bias.item(), "hours": self.timer.elapsed_h()}
        self.state["history"].append(rec)
        msg = " | ".join(f"{br}: mAP_seen {res[br]['mAP_seen']:.4f} mAUROC_seen {res[br]['mAUROC_seen']:.4f}"
                         + (f" mAP_unseen {res[br]['mAP_unseen']:.4f} H {res[br]['H_mAP_seen_unseen']:.4f}"
                            if "mAP_unseen" in res[br] else "") for br in available_branches(self.model))
        log.info(f"[EPOCH {ge} | stage {stage}] {msg}")
        if self.rank == 0:
            payload = {"state": ema_state, "global_epoch": ge, "stage": stage, "val": res,
                       "train_classes": self.train_classes}
            keep_all = cfg.train.get("keep_epoch_ckpts", "all") == "all"
            if keep_all:
                torch.save(payload, self.ckpt_path(f"ep{ge:02d}_ema.pt"))
            best = self.state["best"]
            delta = float(es.get("min_delta", 0.0))
            if best is None or metric > best["metric"] + delta:
                self.state["best"] = {"metric": metric, "global_epoch": ge, "branch": sel_branch,
                                      "metric_name": metric_key}
                self.state["stale_epochs"] = 0
                torch.save(payload, self.ckpt_path("best_ema.pt"))
                log.info(f"  new best val {metric_key} ({sel_branch}) = {metric:.4f} @ epoch {ge}")
            else:
                if stage >= 2:            # stage 1 is a fixed warm-up: it never consumes patience
                    self.state["stale_epochs"] += 1
                log.info(f"  no improvement ({metric:.4f} vs best {best['metric']:.4f} @ epoch "
                         f"{best['global_epoch']}), stale={self.state['stale_epochs']}")
            save_json(self.state["history"], self.ckpt_path("history.json"))
        self.state["best"] = broadcast_object(self.state["best"])
        self.state["stale_epochs"] = broadcast_object(self.state["stale_epochs"])
        self.save_last()
        barrier()
        # ---- early stopping (stage 2 only: stage 1 is a fixed warm-up) ----
        if not es.get("enabled", False) or stage < 2:
            return False
        sel = cfg.selection.get("select_epoch")
        if ge < max(int(es.get("min_epochs", 0)), int(sel) if sel else 0):   # never stop before a fixed epoch
            return False
        if self.state["stale_epochs"] >= int(es.get("patience", 3)):
            self.state["early_stopped"] = True
            log.info(f"EARLY STOP: no improvement in {self.state['stale_epochs']} epochs "
                     f"(patience {int(es.get('patience', 3))}); best {metric_key} = "
                     f"{self.state['best']['metric']:.4f} @ epoch {self.state['best']['global_epoch']}")
            return True
        return False

    def finalize(self):
        if self.rank != 0:
            return
        sel = self.cfg.selection.select_epoch
        best = self.state["best"]
        chosen = int(sel) if sel else best["global_epoch"]
        ck = self.ckpt_path(f"ep{chosen:02d}_ema.pt")
        if not os.path.exists(ck):
            assert chosen == best["global_epoch"], (f"epoch {chosen} checkpoint was not kept "
                                                    f"(train.keep_epoch_ckpts=all is needed for selection.select_epoch)")
            ck = self.ckpt_path("best_ema.pt")
        info = {"status": "complete", "best_by_val_seen": best, "selected_epoch": chosen,
                "selection_rule": "fixed epoch from proxy" if sel else "best val-seen mAP (R3)",
                "early_stopped": bool(self.state.get("early_stopped")),
                "epochs_run": self.state["global_epoch"],
                "epochs_planned": int(self.cfg.train.stage1.epochs) + int(self.cfg.train.stage2.epochs),
                "n_nonfinite_losses": self.n_nonfinite, "n_skipped_steps": self.n_bad_steps, "checkpoint": ck}
        save_json(info, self.ckpt_path("status.json"))
        if self.cfg.train.get("delete_last_on_complete", False) and os.path.exists(self.ckpt_path("last.pt")):
            os.remove(self.ckpt_path("last.pt"))          # proxy runs: save ~4x model size of disk
        self.log.info(f"DONE. selected epoch {chosen} ({info['selection_rule']}) -> {info['checkpoint']}")

    # ------------------------------------------------------------------------------------ sanity 8
    def overfit_test(self):
        cfg, log = self.cfg, self.log
        n, steps, stage = int(cfg.sanity.overfit_n), int(cfg.sanity.overfit_steps), int(cfg.sanity.overfit_stage)
        idx_csv, h5 = h5_paths(cfg, "train")
        ds = H5Dataset(idx_csv, h5, self.train_classes, EvalTransform(self.input_size, cfg.image_encoder.minmax_rescale),
                       rows=list(range(min(n, len(self.train_ds)))))
        self.model.set_stage(stage)
        if self.model.use_fusion:
            self.model.fusion.token_dropout, self.model.fusion.noise_std = 0.0, 0.0
        opt = make_optimizer(self.model, stage, cfg)
        for g in opt.param_groups:
            g["base_lr"] = g["lr"] = float(cfg.sanity.get("overfit_lr", 5e-4))
        cuda = self.device.type == "cuda"
        net = DDP(self.model, device_ids=[self.local_rank] if cuda else None) if is_dist() else self.model
        loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True, drop_last=False,
                            num_workers=cfg.train.num_workers)
        self.model.train()
        it, hist = 0, []
        while it < steps:
            for x, y, bi in loader:
                loss, _ = self.forward_loss(net, x.to(self.device), y.to(self.device), stage,
                                            studies=ds.df["study_id"].to_numpy()[bi.numpy()])
                opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                self.scaler.step(opt)
                self.scaler.update()
                hist.append(float(loss))
                it += 1
                if it % 10 == 0:
                    log.info(f"[sanity 8] step {it}/{steps} loss {np.mean(hist[-10:]):.5f}")
                if it >= steps:
                    break
        del net
        comp = run_inference(self.model, ds, self.bank, self.train_classes, list(cfg.eval.templates), self.device,
                             self.amp_dtype, cfg.eval.batch_size, 0, rank=self.rank, world=self.world)
        S = self.model.combine(comp["dg"], comp["df"], "both")
        _, sm = point_summary(ds.labels.numpy(), S, self.train_classes, {"seen": self.train_classes})
        log.info(f"[sanity 8] loss {np.mean(hist[:10]):.4f} -> {np.mean(hist[-10:]):.5f} | "
                 f"train-subset mAP {sm['mAP_seen']:.4f} (should approach 1.0)")
        if self.rank == 0:
            save_json({"loss_curve": hist, "train_subset": sm, "n_images": len(ds), "steps": steps,
                       "world": self.world}, self.ckpt_path("sanity8_overfit.json"))
        barrier()
        return "sanity8"

    # ------------------------------------------------------------------------------------ benchmark
    def benchmark(self, n):
        """Times n optimizer steps per stage WITH the DDP wrapper (so the gradient all-reduce is
        included) and a sharded val pass. Also reports wall time incl. data loading -> shows whether
        the run is input-bound (HDF5 read / JPEG decode / augmentation)."""
        cfg, log = self.cfg, self.log
        res = {}
        bs = cfg.train.batch_size
        cuda = self.device.type == "cuda"
        for stage in (1, 2):
            self.model.set_stage(stage)
            opt = make_optimizer(self.model, stage, cfg)
            net = DDP(self.model, device_ids=[self.local_rank] if cuda else None) if is_dist() else self.model
            loader = DataLoader(self.train_ds, batch_size=bs, shuffle=True, drop_last=True,
                                num_workers=cfg.train.num_workers, pin_memory=cuda, worker_init_fn=worker_init_fn)
            self.model.train()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            comp, wall = [], []
            t_prev = time.time()
            for i, (x, y, bi) in enumerate(loader):
                if i >= n + 2:
                    break
                if cuda:
                    torch.cuda.synchronize()
                t = time.time()
                loss, _ = self.forward_loss(net, x.to(self.device), y.to(self.device), stage,
                                            studies=self.train_ds.df["study_id"].to_numpy()[bi.numpy()])
                self.scaler.scale(loss).backward()
                self.scaler.step(opt)
                self.scaler.update()
                opt.zero_grad(set_to_none=True)
                if cuda:
                    torch.cuda.synchronize()
                t_end = time.time()
                if i >= 2:
                    comp.append(t_end - t)
                    wall.append(t_end - t_prev)
                t_prev = t_end
            ips, ips_wall = bs / np.mean(comp), bs / np.mean(wall)
            mem = torch.cuda.max_memory_allocated() / 2**30 if cuda else float("nan")
            ep_h = len(self.train_ds) / (ips_wall * self.world) / 3600
            res[f"stage{stage}"] = {"img_per_s_per_gpu_compute": ips, "img_per_s_per_gpu_wall": ips_wall,
                                    "input_bound": bool(ips_wall < 0.8 * ips), "peak_mem_gb": mem,
                                    "epoch_hours": ep_h}
            log.info(f"[benchmark] stage {stage}: {ips_wall:.1f} img/s/GPU (compute-only {ips:.1f}"
                     f"{', INPUT-BOUND' if ips_wall < 0.8 * ips else ''}), peak {mem:.1f} GB, "
                     f"≈{ep_h:.2f} h per epoch on {self.world} GPU(s)")
            del net
            gc.collect()
        self.model.eval()
        barrier()
        t = time.time()
        k = min(len(self.val_ds), max(n * cfg.eval.batch_size * self.world, 64))
        sub = H5Dataset(*h5_paths(cfg, "val"), self.val_classes,
                        EvalTransform(self.input_size, cfg.image_encoder.minmax_rescale), rows=list(range(k)))
        run_inference(self.model, sub, self.bank, self.val_classes, list(cfg.eval.templates), self.device,
                      self.amp_dtype, cfg.eval.batch_size, cfg.eval.num_workers, rank=self.rank, world=self.world)
        vips = k / (time.time() - t)
        res["val_inference"] = {"img_per_s": vips, "val_pass_hours": len(self.val_ds) / vips / 3600}
        log.info(f"[benchmark] val inference {vips:.1f} img/s on {self.world} GPU(s) -> full val pass ≈ "
                 f"{len(self.val_ds) / vips / 60:.1f} min")
        s1, s2 = cfg.train.stage1.epochs, cfg.train.stage2.epochs
        tot = s1 * res["stage1"]["epoch_hours"] + s2 * res["stage2"]["epoch_hours"] + (s1 + s2) * res["val_inference"]["val_pass_hours"]
        log.info(f"[benchmark] projected full run ≈ {tot:.1f} h ({s1}+{s2} epochs + per-epoch val; "
                 f"early stopping usually ends it sooner)")
        res["projected_full_run_hours"] = tot
        if self.rank == 0:
            save_json(res, self.ckpt_path("benchmark.json"))
        barrier()
        return "benchmark"


def main():
    ap = base_argparser("train zero-shot CXR model")
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    status = Trainer(cfg).train()
    if is_dist():
        torch.distributed.destroy_process_group()
    print(f"TRAIN STATUS: {status}")


if __name__ == "__main__":
    main()
