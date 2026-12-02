import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist


def get_logger(name="zsxr", log_file=None, rank=0):
    logger = logging.getLogger(name)
    if getattr(logger, "_zsxr_configured", False):
        if log_file and rank == 0 and not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
            fh = logging.FileHandler(log_file)
            fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            logger.addHandler(fh)
        return logger
    logger.setLevel(logging.INFO if rank == 0 else logging.WARNING)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file and rank == 0:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    logger._zsxr_configured = True
    return logger


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ------------------------------------------------------------------------------ distributed
def dist_init():
    """Initialise torch.distributed if launched with torchrun. Returns (rank, world, local_rank)."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        rank, world = dist.get_rank(), dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, world, local_rank
    return 0, 1, 0


def is_dist():
    return dist.is_available() and dist.is_initialized()


def barrier():
    if is_dist():
        dist.barrier()


def all_gather_objects(obj):
    if not is_dist():
        return [obj]
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def broadcast_object(obj, src=0):
    if not is_dist():
        return obj
    lst = [obj]
    dist.broadcast_object_list(lst, src=src)
    return lst[0]


# ------------------------------------------------------------------------------ precision
def resolve_precision(pref, device):
    """Returns (autocast_dtype or None, use_grad_scaler)."""
    if device.type != "cuda" or pref == "fp32":
        return None, False
    major, _ = torch.cuda.get_device_capability(device)
    if pref == "bf16" or (pref == "auto" and major >= 8):
        if major < 8:
            raise RuntimeError("bf16 requested but GPU has compute capability < 8.0 (e.g. T4/P100). "
                               "Use train.precision=fp16")
        return torch.bfloat16, False
    return torch.float16, True


def autocast_ctx(device, dtype):
    if dtype is None:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def contiguous_shard_indices(n, rank, world):
    per = -(-n // world)
    return list(range(rank * per, min(n, (rank + 1) * per)))


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed_h(self):
        return (time.time() - self.t0) / 3600.0


def torch_load(path, map_location="cpu"):
    """torch.load that works across torch versions (weights_only default changed in 2.6)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        return torch.load(path, map_location=map_location, weights_only=False)
